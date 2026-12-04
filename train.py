"""Run a 4-bit LoRA pilot on Hy-MT3 7B and compare the adapter to the base."""

import argparse
from pathlib import Path
import random
import sys

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig, GenerationConfig
from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import HunYuanDenseV1ForCausalLM

from evaluate import evaluate, write_report
from manga_data import BASE_MODEL, BASE_REVISION, json_object, prompt_for, training_corpus


def load_base(model_dir):
    source = str(model_dir.resolve()) if model_dir else BASE_MODEL
    options = {"local_files_only": True} if model_dir else {"revision": BASE_REVISION}
    weights = {}
    if sys.platform == "win32":
        from huggingface_hub import snapshot_download
        from windows_checkpoint import windows_state_dict

        if model_dir is None:
            source = snapshot_download(
                BASE_MODEL, revision=BASE_REVISION, allow_patterns=["*.json", "*.jinja", "*.safetensors"]
            )
        # Transformers 5.6 reserves all mapped shards at once on Windows.
        # Read only one tensor at a time to keep commit usage bounded.
        weights = {
            "config": AutoConfig.from_pretrained(source, local_files_only=True),
            "generation_config": GenerationConfig.from_pretrained(source, local_files_only=True),
            "state_dict": windows_state_dict(Path(source)),
        }
        options = {"local_files_only": True}

    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = HunYuanDenseV1ForCausalLM.from_pretrained(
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


def training_examples(tokenizer, scenes, max_length):
    samples = []
    for scene in scenes:
        for index, page in enumerate(scene.pages):
            prompt = prompt_for(page.ja, scene.pages[:index])
            source = chat_ids(tokenizer, prompt)
            full = chat_ids(tokenizer, prompt + [
                {"role": "assistant", "content": json_object(page.vi)}
            ])
            if len(full) > max_length:
                raise ValueError(f"{scene.id}/{index + 1} has {len(full)} tokens, over {max_length}")
            if full[:len(source)] != source or len(full) <= len(source):
                raise ValueError(f"Tokenizer did not preserve the assistant boundary for {scene.id}/{index + 1}")
            samples.append((full, len(source)))
    return samples


def train_adapter(base, samples, steps, seed, learning_rate):
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # PEFT freezes the base weights. Retain their original dtypes to fit the tied
    # embedding and output weights on an 8 GB GPU.
    model = get_peft_model(
        base,
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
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

    for step in range(steps):
        position = step % len(order)
        if position == 0:
            randomizer.shuffle(order)
        tokens, prompt_length = samples[order[position]]
        inputs = torch.tensor([tokens], device="cuda")
        labels = inputs.clone()
        labels[:, :prompt_length] = -100
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=inputs, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss on step {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        print(f"step {step + 1}/{steps}: loss {losses[-1]:.4f}", flush=True)

    model.gradient_checkpointing_disable()
    return model, losses


def generator(model, tokenizer):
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
            max_new_tokens=192,
            use_cache=True,
        )
        return tokenizer.decode(generated[0, len(tokens):], skip_special_tokens=True)

    return translate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned Hugging Face checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=4126)
    parser.add_argument("--adapter", type=Path, help="Evaluate a saved adapter; skip training")
    args = parser.parse_args()
    if args.steps < 1 or args.max_length < 1 or args.learning_rate <= 0:
        parser.error("Steps, max length, and learning rate must be positive")
    if not torch.cuda.is_available():
        parser.error("This pilot requires a CUDA GPU")

    train, heldout = training_corpus()
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    base, tokenizer = load_base(args.model_dir)
    provenance = {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "quantization": "NF4"}
    if args.adapter is not None:
        model = PeftModel.from_pretrained(base, args.adapter)
        write_report(args.output / "adapter-eval.json", {
            **provenance, **evaluate(heldout, generator(model, tokenizer))
        })
        return

    samples = training_examples(tokenizer, train, args.max_length)
    write_report(args.output / "base-eval.json", {
        **provenance, **evaluate(heldout, generator(base, tokenizer))
    })
    model, losses = train_adapter(base, samples, args.steps, args.seed, args.learning_rate)
    config = model.peft_config["default"]
    config.base_model_name_or_path = BASE_MODEL
    config.revision = BASE_REVISION
    model.save_pretrained(args.output / "adapter", safe_serialization=True)
    write_report(args.output / "training.json", {
        **provenance,
        "samples": len(samples),
        "steps": args.steps,
        "seed": args.seed,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "loss_per_step": losses,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    })
    write_report(args.output / "adapter-eval.json", {
        **provenance, **evaluate(heldout, generator(model, tokenizer))
    })


if __name__ == "__main__":
    main()
