"""Run a 4-bit LoRA pilot or full dual-format SFT on Hy-MT3 (7B / 1.8B)."""

import argparse
import json
from pathlib import Path
import random
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import HunYuanDenseV1ForCausalLM

from manga_data import (
    BASE_MODEL,
    BASE_REVISION,
    Page,
    ROOT,
    json_object,
    lilyzono_keys,
    prompt_for,
    read_corpus,
    remap_keys,
    training_corpus,
    validate_translation,
)


def evaluate(scenes, generate, *, style="koharu"):
    """Evaluate held-out scenes with the given generation function."""
    results = []
    exact = 0
    covered = 0
    for scene in scenes:
        history = []
        prev_src = None
        prev_tr = None
        for index, page in enumerate(scene.pages, start=1):
            if style == "lilyzono":
                keys = lilyzono_keys(len(page.ja))
                source = remap_keys(page.ja, keys)
                reference = remap_keys(page.vi, keys)
            else:
                source = page.ja
                reference = page.vi

            raw = generate(
                prompt_for(
                    page.ja,
                    history,
                    style=style,
                    guide=scene.guide,
                    glossary=scene.glossary,
                    sfx_keys=page.sfx_keys,
                    panels=page.panels,
                )
            )
            check = validate_translation(
                raw,
                source,
                previous_source=prev_src,
                previous_translation=prev_tr,
                glossary=scene.glossary,
            )
            predicted = check["parsed"]
            if predicted is not None:
                history.append(Page(page.ja, remap_keys(predicted, list(page.ja.keys()))))
                prev_src = source
                prev_tr = predicted
                covered += len(predicted)
                exact += sum(predicted[k].strip() == ref for k, ref in reference.items())
            results.append({
                "scene": scene.id,
                "page": index,
                "reference": reference,
                "prediction": predicted,
                "errors": check["errors"],
                "raw_if_invalid": raw if predicted is None else None,
            })
            print(f"[{style}] {scene.id}/{index}: {'valid' if check['ok'] else 'invalid'}", flush=True)
    return {
        "valid_pages": sum(r["prediction"] is not None for r in results),
        "pages": len(results),
        "balloons": sum(len(r["reference"]) for r in results),
        "covered_balloons": covered,
        "exact_reference_matches": exact,
        "results": results,
    }


def write_report(path, report):
    with Path(path).open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _model_cls_for(base_model):
    if base_model == BASE_MODEL or "hy-mt3" in base_model.lower():
        return HunYuanDenseV1ForCausalLM
    return AutoModelForCausalLM


def load_base(model_dir, base_model=BASE_MODEL, base_revision=BASE_REVISION):
    source = str(model_dir.resolve()) if model_dir else base_model
    options = {"local_files_only": True} if model_dir else {"revision": base_revision}
    weights = {}
    if sys.platform == "win32":
        from huggingface_hub import snapshot_download
        from windows_checkpoint import windows_state_dict

        if model_dir is None:
            source = snapshot_download(
                base_model, revision=base_revision, allow_patterns=["*.json", "*.jinja", "*.safetensors"]
            )
        # Transformers 5.6 reserves all mapped shards at once on Windows.
        # Read only one tensor at a time to keep commit usage bounded.
        if (Path(source) / "model.safetensors.index.json").exists():
            weights = {
                "config": AutoConfig.from_pretrained(source, local_files_only=True),
                "generation_config": GenerationConfig.from_pretrained(source, local_files_only=True),
                "state_dict": windows_state_dict(Path(source)),
            }
        options = {"local_files_only": True}

    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model_cls = _model_cls_for(base_model)
    model = model_cls.from_pretrained(
        None if weights else source,
        dtype=torch.bfloat16,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        **weights,
        **options,
    )
    return model, tokenizer


def chat_ids(tokenizer, messages):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=messages[-1]["role"] == "user",
        return_dict=False,
    )


def training_examples(tokenizer, scenes, max_length, *, style="koharu"):
    styles = ("koharu", "lilyzono") if style == "mixed" else (style,)
    samples = []
    for scene in scenes:
        for index, page in enumerate(scene.pages):
            for current_style in styles:
                prompt = prompt_for(
                    page.ja,
                    scene.pages[:index],
                    style=current_style,
                    guide=scene.guide,
                    glossary=scene.glossary,
                    sfx_keys=page.sfx_keys,
                    panels=page.panels,
                )
                target_vi = (
                    remap_keys(page.vi, lilyzono_keys(len(page.vi)))
                    if current_style == "lilyzono"
                    else page.vi
                )
                source = chat_ids(tokenizer, prompt)
                full = chat_ids(tokenizer, prompt + [
                    {"role": "assistant", "content": json_object(target_vi)}
                ])
                if len(full) > max_length:
                    raise ValueError(
                        f"{scene.id}/{index + 1} [{current_style}] has {len(full)} tokens, over {max_length}"
                    )
                if full[:len(source)] != source or len(full) <= len(source):
                    raise ValueError(
                        f"Tokenizer did not preserve the assistant boundary for {scene.id}/{index + 1}"
                    )
                samples.append((full, len(source)))
    return samples


def train_adapter(
    base,
    samples,
    steps,
    seed,
    learning_rate,
    *,
    lora_r=8,
    lora_alpha=16,
    target_modules=None,
    grad_accum=1,
    save_every=0,
    output_dir=None,
    resume_adapter=None,
):
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if resume_adapter is not None:
        model = PeftModel.from_pretrained(base, resume_adapter, is_trainable=True)
    else:
        # PEFT freezes the base weights. Retain their original dtypes to fit the tied
        # embedding and output weights on an 8 GB GPU.
        model = get_peft_model(
            base,
            LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules or ["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No LoRA weights were attached")
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    order = list(range(len(samples)))
    randomizer = random.Random(seed)
    losses = []
    model.train()

    optimizer.zero_grad(set_to_none=True)
    for step in range(steps):
        step_loss = 0.0
        for accum_idx in range(grad_accum):
            position = (step * grad_accum + accum_idx) % len(samples)
            if position == 0:
                randomizer.shuffle(order)
            tokens, prompt_length = samples[order[position]]
            inputs = torch.tensor([tokens], device="cuda")
            labels = inputs.clone()
            labels[:, :prompt_length] = -100
            loss = model(input_ids=inputs, labels=labels, use_cache=False).loss / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss on step {step + 1}")
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss)
        print(f"step {step + 1}/{steps}: loss {losses[-1]:.4f}", flush=True)
        if save_every > 0 and output_dir is not None and (step + 1) % save_every == 0 and (step + 1) < steps:
            ckpt_dir = Path(output_dir) / f"checkpoint-{step + 1}"
            model.save_pretrained(ckpt_dir, safe_serialization=True)

    model.gradient_checkpointing_disable()
    return model, losses


def generator(model, tokenizer, max_new_tokens=192):
    model.eval()

    @torch.inference_mode()
    def translate(messages):
        tokens = chat_ids(tokenizer, messages)
        inputs = torch.tensor([tokens], device="cuda")
        generated = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
        return tokenizer.decode(generated[0, len(tokens):], skip_special_tokens=True)

    return translate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned Hugging Face checkpoint")
    parser.add_argument("--base-model", default=BASE_MODEL, help="Hugging Face model ID (e.g. tencent/Hy-MT3-7B or tencent/Hy-MT3-1.8B)")
    parser.add_argument("--base-revision", default=BASE_REVISION, help="Model git revision or branch")
    parser.add_argument("--train-file", action="append", type=Path, help="Training scene JSONL (repeatable)")
    parser.add_argument("--eval-file", action="append", type=Path, help="Evaluation scene JSONL (repeatable)")
    parser.add_argument("--style", choices=("koharu", "lilyzono", "mixed"), default="koharu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--skip-base-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=4126)
    parser.add_argument("--adapter", type=Path, help="Evaluate a saved adapter; skip training")
    args = parser.parse_args()
    if args.steps < 1 or args.max_length < 1 or args.learning_rate <= 0 or args.grad_accum < 1:
        parser.error("Steps, max length, grad_accum, and learning rate must be positive")
    if not torch.cuda.is_available():
        parser.error("This pilot requires a CUDA GPU")

    if args.train_file or args.eval_file:
        train_files = args.train_file or [ROOT / "data/train.jsonl"]
        eval_files = args.eval_file or [ROOT / "data/eval.jsonl"]
        train, heldout = read_corpus(train_files, eval_files)
    else:
        train, heldout = training_corpus()

    eval_style = "lilyzono" if args.style == "lilyzono" else "koharu"
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    base, tokenizer = load_base(args.model_dir, base_model=args.base_model, base_revision=args.base_revision)
    provenance = {
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "quantization": "NF4",
        "style": args.style,
    }
    if args.adapter is not None:
        model = PeftModel.from_pretrained(base, args.adapter)
        write_report(args.output / "adapter-eval.json", {
            **provenance,
            **evaluate(heldout, generator(model, tokenizer, max_new_tokens=args.max_new_tokens), style=eval_style),
        })
        return

    samples = training_examples(tokenizer, train, args.max_length, style=args.style)
    if not args.skip_base_eval:
        write_report(args.output / "base-eval.json", {
            **provenance,
            **evaluate(heldout, generator(base, tokenizer, max_new_tokens=args.max_new_tokens), style=eval_style),
        })
    model, losses = train_adapter(
        base,
        samples,
        args.steps,
        args.seed,
        args.learning_rate,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        grad_accum=args.grad_accum,
        save_every=args.save_every,
        output_dir=args.output,
        resume_adapter=args.resume_adapter,
    )
    config = model.peft_config["default"]
    config.base_model_name_or_path = args.base_model
    config.revision = args.base_revision
    model.save_pretrained(args.output / "adapter", safe_serialization=True)
    write_report(args.output / "training.json", {
        **provenance,
        "samples": len(samples),
        "steps": args.steps,
        "seed": args.seed,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_modules": target_modules,
        "grad_accum": args.grad_accum,
        "loss_per_step": losses,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    })
    write_report(args.output / "adapter-eval.json", {
        **provenance,
        **evaluate(heldout, generator(model, tokenizer, max_new_tokens=args.max_new_tokens), style=eval_style),
    })


if __name__ == "__main__":
    main()
