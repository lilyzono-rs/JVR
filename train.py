"""Run native bf16 or 4-bit LoRA SFT & held-out evaluation on Qwen3-4B (JVR) / Hy-MT3."""

import argparse
import json
import math
from pathlib import Path
import random
import sys

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

from mini_checkpoint import ADAPTER_FILES, WEIGHTS, sha256_file, snapshot
from manga_data import (
    BASE_MODEL,
    BASE_MODEL_1_8B,
    BASE_MODEL_3B,
    BASE_MODEL_4B,
    BASE_REVISION,
    Page,
    ROOT,
    all_bilingual_corpus,
    all_curated_corpus,
    check_corpus,
    format_ja_pronoun_cues,
    json_object,
    lilyzono_keys,
    prompt_for,
    read_corpus,
    read_scenes,
    remap_keys,
    summarize_pronoun_lock,
    training_corpus,
    validate_translation,
)


def resolve_precision(requested="auto"):
    """Select native bfloat16 LoRA on >=22 GiB GPUs (L4/A100) or NF4 QLoRA on smaller GPUs."""
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    bf16_ok = torch.cuda.is_bf16_supported()
    if requested == "bf16" or (requested == "auto" and vram_gib >= 22.0 and bf16_ok):
        return "bf16", torch.bfloat16
    return "nf4", (torch.bfloat16 if bf16_ok else torch.float16)


def _dtype_kwarg(dtype):
    ver = tuple(int(part) for part in transformers.__version__.split(".")[:2] if part.isdigit())
    return {"dtype": dtype} if ver >= (4, 56) else {"torch_dtype": dtype}


def evaluate(scenes, generate, *, style="koharu", lock_pronouns=False):
    """Evaluate held-out scenes with the given generation function."""
    results = []
    exact = 0
    covered = 0
    kana_free_pages = 0
    cjk_free_pages = 0
    repetition_free_pages = 0
    english_free_pages = 0
    romaji_free_pages = 0
    glossary_hits = 0
    glossary_total = 0
    cue_hits = 0
    cue_total = 0
    by_lang = {}
    use_b_keys = style in ("lilyzono", "jvr-v3")

    for scene in scenes:
        lang_bucket = by_lang.setdefault(
            scene.lang,
            {
                "valid_pages": 0,
                "clean_pages": 0,
                "cjk_leak_pages": 0,
                "balloons": 0,
                "covered_balloons": 0,
                "pages": 0,
                "cue_hits": 0,
                "cue_total": 0,
                "glossary_hits": 0,
                "glossary_total": 0,
                "english_free_pages": 0,
                "repetition_free_pages": 0,
            },
        )
        history = []
        prev_vi_pages = []
        prev_src = None
        prev_tr = None
        for index, page in enumerate(scene.pages, start=1):
            if use_b_keys:
                keys = lilyzono_keys(len(page.ja))
                source = remap_keys(page.ja, keys)
                reference = remap_keys(page.vi, keys)
            else:
                source = page.ja
                reference = page.vi

            msgs = prompt_for(
                page.ja,
                history,
                style=style,
                lang=scene.lang,
                guide=scene.guide,
                glossary=scene.glossary,
                sfx_keys=page.sfx_keys,
                panels=page.panels,
                lock_pronouns=lock_pronouns,
            )
            if lock_pronouns and style != "jvr-v3":
                if prev_vi_pages:
                    lock_hint = summarize_pronoun_lock(prev_vi_pages)
                    if lock_hint:
                        msgs[0]["content"] += "\n\n" + lock_hint
                if scene.lang == "ja":
                    cues = format_ja_pronoun_cues(list(page.ja.values()))
                    if cues:
                        msgs[0]["content"] += "\n\n" + cues

            raw = generate(msgs)
            check = validate_translation(
                raw,
                source,
                previous_source=prev_src,
                previous_translation=prev_tr,
                glossary=scene.glossary,
                checks=page.checks,
            )
            predicted = check["parsed"]
            lang_bucket["pages"] += 1
            lang_bucket["balloons"] += len(reference)
            lang_bucket["covered_balloons"] += len(predicted or {})
            lang_bucket["clean_pages"] += int(check["ok"])
            lang_bucket["cjk_leak_pages"] += int(predicted is not None and not check["cjk_free"])
            if predicted is not None:
                lang_bucket["valid_pages"] += 1
            if check["kana_free"] and predicted is not None:
                kana_free_pages += 1
            if check["cjk_free"] and predicted is not None:
                cjk_free_pages += 1
            if check["repetition_free"] and predicted is not None:
                repetition_free_pages += 1
                lang_bucket["repetition_free_pages"] += 1
            if check["english_free"] and predicted is not None:
                english_free_pages += 1
                lang_bucket["english_free_pages"] += 1
            if check["romaji_free"] and predicted is not None:
                romaji_free_pages += 1
            glossary_hits += check["glossary_hits"]
            glossary_total += check["glossary_total"]
            cue_hits += check["cue_hits"]
            cue_total += check["cue_total"]
            lang_bucket["glossary_hits"] += check["glossary_hits"]
            lang_bucket["glossary_total"] += check["glossary_total"]
            lang_bucket["cue_hits"] += check["cue_hits"]
            lang_bucket["cue_total"] += check["cue_total"]

            if predicted is not None:
                history.append(Page(page.ja, remap_keys(predicted, list(page.ja.keys()))))
                prev_vi_pages.append(list(predicted.values()))
                prev_src = source
                prev_tr = predicted
                covered += len(predicted)
                exact += sum(predicted[k].strip() == ref for k, ref in reference.items())
            results.append({
                "scene": scene.id,
                "lang": scene.lang,
                "page": index,
                "reference": reference,
                "prediction": predicted,
                "errors": check["errors"],
                "cue_hits": check["cue_hits"],
                "cue_total": check["cue_total"],
                "raw_if_invalid": raw if predicted is None else None,
            })
            print(f"[{style}:{scene.lang}] {scene.id}/{index}: {'valid' if check['ok'] else 'invalid'}", flush=True)

    for bucket in by_lang.values():
        bucket["cue_rate"] = round(100.0 * bucket["cue_hits"] / bucket["cue_total"], 1) if bucket["cue_total"] else 100.0
    cue_rate = round(100.0 * cue_hits / cue_total, 1) if cue_total else 100.0
    valid_pages = sum(r["prediction"] is not None for r in results)
    summary = {
        "valid_pages": valid_pages,
        "clean_pages": sum(b["clean_pages"] for b in by_lang.values()),
        "cjk_leak_pages": valid_pages - cjk_free_pages,
        "pages": len(results),
        "balloons": sum(len(r["reference"]) for r in results),
        "covered_balloons": covered,
        "exact_reference_matches": exact,
        "kana_free_pages": kana_free_pages,
        "cjk_free_pages": cjk_free_pages,
        "repetition_free_pages": repetition_free_pages,
        "english_free_pages": english_free_pages,
        "romaji_free_pages": romaji_free_pages,
        "glossary_hits": glossary_hits,
        "glossary_total": glossary_total,
        "cue_hits": cue_hits,
        "cue_total": cue_total,
        "cue_rate": cue_rate,
        "by_lang": by_lang,
        "results": results,
    }
    print(
        f"[{style}] summary: valid={valid_pages}/{len(results)}, "
        f"cues={cue_hits}/{cue_total} ({cue_rate}%), "
        f"glossary={glossary_hits}/{glossary_total}, "
        f"rep_free={repetition_free_pages}/{len(results)}, "
        f"en_free={english_free_pages}/{len(results)}, romaji_free={romaji_free_pages}/{len(results)}",
        flush=True,
    )
    return summary


def write_report(path, report, overwrite=False):
    mode = "w" if overwrite else "x"
    with Path(path).open(mode, encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _model_cls_for(base_model):
    if base_model == BASE_MODEL or "hy-mt3" in base_model.lower():
        from transformers.models.hunyuan_v1_dense.modeling_hunyuan_v1_dense import HunYuanDenseV1ForCausalLM

        return HunYuanDenseV1ForCausalLM
    return AutoModelForCausalLM


def load_base(model_dir, base_model=BASE_MODEL, base_revision=BASE_REVISION, precision="auto"):
    props = torch.cuda.get_device_properties(0)
    if props.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    resolved_precision, compute_dtype = resolve_precision(precision)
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
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_cls = _model_cls_for(base_model)
    load_kwargs = {
        **_dtype_kwarg(compute_dtype),
        "device_map": {"": 0},
        **weights,
        **options,
    }
    if resolved_precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    if model_cls is AutoModelForCausalLM and not weights:
        load_kwargs["attn_implementation"] = "sdpa"

    model = model_cls.from_pretrained(None if weights else source, **load_kwargs)
    return model, tokenizer, resolved_precision, compute_dtype


def chat_ids(tokenizer, messages):
    raw = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=messages[-1]["role"] == "user",
        return_dict=False,
    )
    if isinstance(raw, dict) or hasattr(raw, "keys"):
        raw = raw["input_ids"]
    if raw and isinstance(raw[0], list):
        raw = raw[0]
    return list(raw)


def _trim_history_to_fit(tokenizer, messages, max_length):
    """Drop oldest (user, assistant) history pair while keeping system + current turn."""
    trimmed = list(messages)
    while len(trimmed) > 3:
        full = chat_ids(tokenizer, trimmed)
        if len(full) <= max_length:
            return trimmed
        # Index 0 is system, indices 1..2 are the oldest history exchange.
        del trimmed[1:3]
    return trimmed


class TurnTooLongError(ValueError):
    """The current turn does not fit, even after dropping history."""


def _encode_turn(tokenizer, messages, max_length, label, auto_truncate=False):
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError(f"{label}: expected final message to be assistant")
    chosen = _trim_history_to_fit(tokenizer, messages, max_length) if auto_truncate else messages
    source = chat_ids(tokenizer, chosen[:-1])
    full = chat_ids(tokenizer, chosen)
    if len(full) > max_length:
        raise TurnTooLongError(f"{label} has {len(full)} tokens, over {max_length}")
    if full[:len(source)] != source or len(full) <= len(source):
        raise ValueError(f"Tokenizer did not preserve the assistant boundary for {label}")
    return full, len(source)


def sft_examples_from_jsonl(tokenizer, path, max_length, auto_truncate=False):
    """Load pre-rendered ChatML SFT turns exported by `manga-ja-vi export-sft`."""
    samples = []
    skipped = 0
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_num, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            label = record.get("id", f"{path}:{line_num}")
            try:
                samples.append(_encode_turn(tokenizer, record["messages"], max_length, label, auto_truncate=auto_truncate))
            except TurnTooLongError:
                if not auto_truncate:
                    raise
                skipped += 1
    if skipped:
        print(f"[warn] Skipped {skipped} turns exceeding max_length={max_length}", flush=True)
    if not samples:
        raise ValueError(f"No SFT turns in {path}")
    return samples


def training_examples(tokenizer, scenes, max_length, *, style="koharu", auto_truncate=False, lock_pronouns=False):
    if style == "all":
        styles = ("koharu", "lilyzono", "jvr-v3")
    elif style == "mixed":
        styles = ("koharu", "lilyzono")
    else:
        styles = (style,)
    samples = []
    skipped = 0
    for scene in scenes:
        for index, page in enumerate(scene.pages):
            prev_vi = [list(p.vi.values()) for p in scene.pages[:index]]
            ja_lines = list(page.ja.values())
            for current_style in styles:
                prompt = prompt_for(
                    page.ja,
                    scene.pages[:index],
                    style=current_style,
                    lang=scene.lang,
                    guide=scene.guide,
                    glossary=scene.glossary,
                    sfx_keys=page.sfx_keys,
                    panels=page.panels,
                    lock_pronouns=lock_pronouns,
                )
                if lock_pronouns and current_style != "jvr-v3":
                    if prev_vi:
                        lock_hint = summarize_pronoun_lock(prev_vi)
                        if lock_hint:
                            prompt[0]["content"] += "\n\n" + lock_hint
                    if scene.lang == "ja":
                        cues = format_ja_pronoun_cues(ja_lines)
                        if cues:
                            prompt[0]["content"] += "\n\n" + cues
                target_vi = (
                    remap_keys(page.vi, lilyzono_keys(len(page.vi)))
                    if current_style in ("lilyzono", "jvr-v3")
                    else page.vi
                )
                messages = prompt + [{"role": "assistant", "content": json_object(target_vi)}]
                try:
                    samples.append(_encode_turn(
                        tokenizer, messages, max_length,
                        f"{scene.id}/{index + 1} [{current_style}]",
                        auto_truncate=auto_truncate,
                    ))
                except TurnTooLongError:
                    if not auto_truncate:
                        raise
                    skipped += 1
    if skipped:
        print(f"[warn] Skipped {skipped} turns exceeding max_length={max_length}", flush=True)
    if not samples:
        raise ValueError("No training turns fit the requested configuration")
    return samples


def _lr_multiplier(step, total_steps, schedule, warmup_ratio):
    if schedule == "constant" or total_steps <= 1:
        return 1.0
    warmup_steps = min(total_steps - 1, int(total_steps * warmup_ratio))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))


def _build_optimizer(trainable, learning_rate, weight_decay, optimizer_kind):
    if optimizer_kind == "paged_adamw_8bit":
        try:
            from bitsandbytes.optim import PagedAdamW8bit

            return PagedAdamW8bit(trainable, lr=learning_rate, weight_decay=weight_decay)
        except Exception as err:
            print(f"[warn] PagedAdamW8bit unavailable ({err}); falling back to torch.optim.AdamW", flush=True)
    return torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)


@torch.inference_mode()
def compute_eval_loss(model, eval_samples):
    if not eval_samples:
        return None
    was_training = model.training
    model.eval()
    losses = []
    for tokens, prompt_length in eval_samples:
        inputs = torch.tensor([tokens], device="cuda")
        labels = inputs.clone()
        labels[:, :prompt_length] = -100
        loss = model(input_ids=inputs, labels=labels, use_cache=False).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite validation loss")
        losses.append(loss.item())
    if was_training:
        model.train()
    return (sum(losses) / len(losses)) if losses else None


def train_adapter(
    base,
    samples,
    steps,
    seed,
    learning_rate,
    *,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=None,
    grad_accum=1,
    save_every=0,
    eval_every=0,
    eval_samples=None,
    output_dir=None,
    snapshot_dir=None,
    resume_adapter=None,
    lr_schedule="cosine",
    warmup_ratio=0.1,
    weight_decay=0.01,
    optimizer_kind="paged_adamw_8bit",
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
                lora_dropout=lora_dropout,
                target_modules=target_modules or ["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("No LoRA weights were attached")
    model.print_trainable_parameters()
    optimizer = _build_optimizer(trainable, learning_rate, weight_decay, optimizer_kind)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_multiplier(step, steps, lr_schedule, warmup_ratio),
    )
    order = list(range(len(samples)))
    randomizer = random.Random(seed)
    losses = []
    eval_history = []
    best_eval_loss = float("inf")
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
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(step_loss)
        current_lr = scheduler.get_last_lr()[0]
        print(f"step {step + 1}/{steps}: loss {losses[-1]:.4f} lr {current_lr:.2e}", flush=True)
        ckpt_dir = None
        if save_every > 0 and output_dir is not None and (step + 1) % save_every == 0 and (step + 1) < steps:
            ckpt_dir = Path(output_dir) / f"checkpoint-{step + 1}"
            model.save_pretrained(ckpt_dir, safe_serialization=True)
        if eval_every > 0 and eval_samples and ((step + 1) % eval_every == 0 or step + 1 == steps):
            ev_loss = compute_eval_loss(model, eval_samples)
            if ev_loss is not None:
                eval_history.append({"step": step + 1, "eval_loss": ev_loss})
                print(f"eval @ step {step + 1}: loss {ev_loss:.4f}", flush=True)
                if output_dir is not None and ev_loss < best_eval_loss:
                    best_eval_loss = ev_loss
                    ckpt_dir = Path(output_dir) / "adapter-best"
                    model.save_pretrained(ckpt_dir, safe_serialization=True)
        if snapshot_dir is not None and ckpt_dir is not None:
            progress = {"step": step + 1, "name": ckpt_dir.name, "eval_loss_history": eval_history}
            (ckpt_dir / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
            snapshot(snapshot_dir / f"step-{step + 1}", snapshot_dir.name, ckpt_dir,
                     (*ADAPTER_FILES, "progress.json"))

    model.gradient_checkpointing_disable()
    return model, losses, eval_history


def generator(model, tokenizer, max_new_tokens=192, repetition_penalty=1.15):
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
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
        return tokenizer.decode(generated[0, len(tokens):], skip_special_tokens=True)

    return translate


def _default_target_modules(base_model):
    lower = base_model.lower()
    if "qwen" in lower or "1.8b" in lower:
        return "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
    return "q_proj,v_proj"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("hymt3-7b", "hymt3-1.8b", "qwen2.5-3b", "jvr-mini", "qwen3-4b", "jvr-4b"), default=None, help="Shortcut preset for base model & revision")
    parser.add_argument("--model-dir", type=Path, help="Local copy of the pinned Hugging Face checkpoint")
    parser.add_argument("--base-model", default=BASE_MODEL, help="Hugging Face model ID (e.g. Qwen/Qwen2.5-3B-Instruct, Qwen/Qwen3-4B-Instruct-2507, or tencent/Hy-MT3-7B)")
    parser.add_argument("--base-revision", default=BASE_REVISION, help="Model git revision or branch")
    parser.add_argument("--precision", choices=("auto", "bf16", "nf4"), default="auto", help="Model precision: native bf16 on >=22 GiB GPUs or 4-bit NF4")
    parser.add_argument("--sft-train", type=Path, default=None, help="Pre-rendered ChatML SFT JSONL from `manga-ja-vi export-sft`")
    parser.add_argument("--use-all-curated", action="store_true", help="Load all 110 curated JA train scenes & 25 held-out JA eval scenes")
    parser.add_argument("--bilingual", action="store_true", help="Load all curated JA->VI and EN->VI train & held-out eval scenes")
    parser.add_argument("--curated-repeat", type=int, default=1, help="Upsample factor for curated train scenes")
    parser.add_argument("--train-file", action="append", type=Path, help="Training scene JSONL (repeatable)")
    parser.add_argument("--eval-file", action="append", type=Path, help="Evaluation scene JSONL (repeatable)")
    parser.add_argument("--style", choices=("koharu", "lilyzono", "jvr-v3", "mixed", "all"), default="koharu")
    parser.add_argument("--eval-style", choices=("auto", "koharu", "lilyzono", "jvr-v3"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true", help="Allow reusing an existing --output directory and overwriting reports")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--epochs", type=float, default=None, help="Optional epoch count (overrides --steps)")
    parser.add_argument("--max-length", type=int, default=768)
    parser.add_argument("--auto-truncate-history", action="store_true", help="Drop oldest history pages if a turn exceeds --max-length")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repetition-penalty", type=float, default=1.15, help="Repetition penalty during eval generation (prevents loops)")
    parser.add_argument("--lock-pronouns", action="store_true", help="Inject [Active Pronoun Lock] & [Japanese Pronoun & Address Cues]")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lr-schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=("auto", "paged_adamw_8bit", "adamw"), default="auto")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", default="auto")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--snapshot-dir", type=Path, help="Mirror best and periodic adapters (not optimizer state)")
    parser.add_argument("--train-only", action="store_true", help="Save training results; evaluate a selected adapter separately")
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--skip-base-eval", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate the loaded --model-dir/--base-model without training")
    parser.add_argument("--seed", type=int, default=4126)
    parser.add_argument("--adapter", type=Path, help="Evaluate a saved adapter; skip training")
    args = parser.parse_args()
    if sum((args.eval_only, args.train_only, args.adapter is not None)) > 1:
        parser.error("Choose only one of --eval-only, --train-only, or --adapter")

    if args.preset == "hymt3-1.8b":
        args.base_model = BASE_MODEL_1_8B
        args.base_revision = "main"
    elif args.preset in ("qwen2.5-3b", "jvr-mini"):
        args.base_model = BASE_MODEL_3B
        args.base_revision = "main"
    elif args.preset in ("qwen3-4b", "jvr-4b"):
        args.base_model = BASE_MODEL_4B
        args.base_revision = "main"
    elif args.preset == "hymt3-7b":
        args.base_model = BASE_MODEL
        args.base_revision = BASE_REVISION

    if args.target_modules == "auto":
        args.target_modules = _default_target_modules(args.base_model)

    if args.steps < 1 or args.max_length < 1 or args.learning_rate <= 0 or args.grad_accum < 1 or args.curated_repeat < 1:
        parser.error("Steps, max length, grad_accum, curated_repeat, and learning rate must be positive")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("Epochs must be positive")
    if not torch.cuda.is_available():
        parser.error("This pilot requires a CUDA GPU")

    if args.bilingual:
        curated_train, curated_eval = all_bilingual_corpus()
        extra_train = [scene for path in (args.train_file or []) for scene in read_scenes(path)]
        heldout = [scene for path in args.eval_file for scene in read_scenes(path)] if args.eval_file else curated_eval
        check_corpus(curated_train + extra_train, heldout)
        train = curated_train * args.curated_repeat + extra_train
    elif args.use_all_curated:
        curated_train, curated_eval = all_curated_corpus()
        extra_train = [scene for path in (args.train_file or []) for scene in read_scenes(path)]
        heldout = [scene for path in args.eval_file for scene in read_scenes(path)] if args.eval_file else curated_eval
        check_corpus(curated_train + extra_train, heldout)
        train = curated_train * args.curated_repeat + extra_train
    elif args.train_file or args.eval_file:
        train_files = args.train_file or [ROOT / "data/train.jsonl"]
        eval_files = args.eval_file or [ROOT / "data/eval.jsonl"]
        train_base, heldout = read_corpus(train_files, eval_files)
        train = train_base * args.curated_repeat
    else:
        train_base, heldout = training_corpus()
        train = train_base * args.curated_repeat

    if args.eval_style == "auto":
        if args.style in ("jvr-v3", "all"):
            eval_style = "jvr-v3"
        elif args.style == "lilyzono":
            eval_style = "lilyzono"
        else:
            eval_style = "koharu"
    else:
        eval_style = args.eval_style

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]

    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=args.overwrite)
    base, tokenizer, resolved_precision, _ = load_base(
        args.model_dir,
        base_model=args.base_model,
        base_revision=args.base_revision,
        precision=args.precision,
    )
    resolved_optimizer = (
        ("adamw" if resolved_precision == "bf16" else "paged_adamw_8bit")
        if args.optimizer == "auto"
        else args.optimizer
    )
    provenance = {
        "base_model": args.base_model,
        "base_revision": args.base_revision,
        "quantization": resolved_precision.upper(),
        "style": args.style,
        "eval_style": eval_style,
        "sft_train": str(args.sft_train) if args.sft_train else None,
        "optimizer": resolved_optimizer,
        "repetition_penalty": args.repetition_penalty,
        "max_new_tokens": args.max_new_tokens,
        "lock_pronouns": args.lock_pronouns,
    }
    if args.eval_only:
        write_report(
            args.output / "eval-only.json",
            {
                **provenance,
                **evaluate(
                    heldout,
                    generator(
                        base,
                        tokenizer,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                    ),
                    style=eval_style,
                    lock_pronouns=args.lock_pronouns,
                ),
            },
            overwrite=args.overwrite,
        )
        return
    if args.adapter is not None:
        model = PeftModel.from_pretrained(base, args.adapter)
        if (args.adapter / WEIGHTS).is_file():
            provenance["adapter_sha256"] = sha256_file(args.adapter / WEIGHTS)
        write_report(
            args.output / "adapter-eval.json",
            {
                **provenance,
                **evaluate(
                    heldout,
                    generator(
                        model,
                        tokenizer,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                    ),
                    style=eval_style,
                    lock_pronouns=args.lock_pronouns,
                ),
            },
            overwrite=args.overwrite,
        )
        return

    if args.sft_train is not None:
        samples = sft_examples_from_jsonl(
            tokenizer, args.sft_train, args.max_length, auto_truncate=args.auto_truncate_history
        )
    else:
        samples = training_examples(
            tokenizer,
            train,
            args.max_length,
            style=args.style,
            auto_truncate=args.auto_truncate_history,
            lock_pronouns=args.lock_pronouns,
        )

    total_steps = (
        max(1, math.ceil(args.epochs * len(samples) / args.grad_accum))
        if args.epochs is not None
        else args.steps
    )
    eval_samples = (
        training_examples(
            tokenizer,
            heldout,
            args.max_length,
            style=eval_style,
            auto_truncate=True,
            lock_pronouns=args.lock_pronouns,
        )
        if args.eval_every > 0
        else None
    )

    if not args.skip_base_eval:
        write_report(
            args.output / "base-eval.json",
            {
                **provenance,
                **evaluate(
                    heldout,
                    generator(
                        base,
                        tokenizer,
                        max_new_tokens=args.max_new_tokens,
                        repetition_penalty=args.repetition_penalty,
                    ),
                    style=eval_style,
                    lock_pronouns=args.lock_pronouns,
                ),
            },
            overwrite=args.overwrite,
        )
    model, losses, eval_history = train_adapter(
        base,
        samples,
        total_steps,
        args.seed,
        args.learning_rate,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        grad_accum=args.grad_accum,
        save_every=args.save_every,
        eval_every=args.eval_every,
        eval_samples=eval_samples,
        output_dir=args.output,
        snapshot_dir=args.snapshot_dir,
        resume_adapter=args.resume_adapter,
        lr_schedule=args.lr_schedule,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        optimizer_kind=resolved_optimizer,
    )
    config = model.peft_config["default"]
    config.base_model_name_or_path = args.base_model
    config.revision = args.base_revision
    model.save_pretrained(args.output / "adapter", safe_serialization=True)
    write_report(
        args.output / "training.json",
        {
            **provenance,
            "samples": len(samples),
            "steps": total_steps,
            "seed": args.seed,
            "max_length": args.max_length,
            "learning_rate": args.learning_rate,
            "lr_schedule": args.lr_schedule,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": target_modules,
            "grad_accum": args.grad_accum,
            "loss_per_step": losses,
            "eval_loss_history": eval_history,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        },
        overwrite=args.overwrite,
    )
    if args.train_only:
        return
    write_report(
        args.output / "adapter-eval.json",
        {
            **provenance,
            **evaluate(
                heldout,
                generator(
                    model,
                    tokenizer,
                    max_new_tokens=args.max_new_tokens,
                    repetition_penalty=args.repetition_penalty,
                ),
                style=eval_style,
                lock_pronouns=args.lock_pronouns,
            ),
        },
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
