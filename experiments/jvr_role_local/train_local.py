"""Continue Role V2 on the original training split using local QLoRA."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from evaluate_local import PROFILE, ROLES, ROLE_EXAMPLES, add_experiment_paths, dump, nearby_dialogue, parse, words

ROLE_REQUEST = "Xác định người nói, người nghe và loại lời trong từng bóng. Trong JSON kết quả, speaker là người nói hoặc suy nghĩ, listener là người nghe (null cho độc thoại), mode là 'lời nói', 'độc thoại' hoặc loại lời thích hợp. Gọi đúng tên Souta và Nagi. Trả đủ đúng các khóa, không dịch."
TRANSLATE_REQUEST = PROFILE + "\n" + ROLE_EXAMPLES


def messages_for(page, *, mode, surrounding=None, roles=None):
    system = PROFILE + "\n" + ROLE_REQUEST if mode == "role" else TRANSLATE_REQUEST
    if roles:
        labels = [f"{key}: {r.get('speaker')}, nói với {r.get('listener')}, {r.get('mode')}" for key, r in roles.items() if isinstance(r, dict)]
        system += "\nGợi ý về người nói và người nghe. Dùng ngữ cảnh để xác định người thực hiện hành động.\n" + "\n".join(labels)
    user = dump(page["ja"])
    if surrounding:
        context = nearby_dialogue(page["id"], surrounding)
        if context:
            user = "Thoại tiếng Nhật ở các trang liền kề:\n" + context + "\n\nTrang cần xử lý:\n" + user
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def clean_roles(row):
    return {key: {"speaker": label.get("speaker"), "listener": label.get("addressee"), "mode": label.get("mode")}
            for key, label in row["roles"].items()}


def build_samples(bundle, surrounding):
    examples = []
    train_pages = {row["id"] for row in bundle["train"]}
    train_surrounding = {key: page for key, page in surrounding.items() if key in train_pages}
    for row in bundle["train"]:
        roles = clean_roles(row)
        examples.append((messages_for(row, mode="cold"), row["vi"], True))
        examples.append((messages_for(row, mode="story", surrounding=train_surrounding), row["vi"], True))
        examples.append((messages_for(row, mode="guided", roles=roles), row["vi"], True))
        if set(roles) == set(row["ja"]):
            examples.append((messages_for(row, mode="role"), roles, False))
    synthetic = [row for scene in bundle["general_train"] for row in scene["pages"]]
    for row in random.Random(5147).sample(synthetic, 32):
        messages = [{"role": "system", "content": bundle["system_prompt"]},
                    {"role": "user", "content": dump(row["ja"])}]
        examples.append((messages, row["vi"], True))
    return examples


def as_text(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tokenizer, example):
    messages, target, translation = example
    prefix = as_text(tokenizer, messages)
    suffix = dump(target) + tokenizer.eos_token
    encoded = tokenizer(prefix + suffix, add_special_tokens=False, return_offsets_mapping=True)
    emphasis = [(len(prefix) + m.start(), len(prefix) + m.end()) for m in ROLES.finditer(suffix)] if translation else []
    selected = [(n, 3.5 if any(left < end and start < right for left, right in emphasis) else 1.0)
                for n, (start, end) in enumerate(encoded["offset_mapping"]) if end > len(prefix) and n]
    positions, weights = zip(*selected)
    return encoded["input_ids"], positions, weights


def open_model(base, adapter, training):
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(base, device_map={"": 0}, dtype=torch.bfloat16,
                                                 quantization_config=quant, local_files_only=True)
    if training:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    return PeftModel.from_pretrained(model, adapter, is_trainable=training, local_files_only=True)


def train(model, tokenizer, examples, epochs, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01)
    prepared = [encode(tokenizer, example) for example in examples]
    for epoch in range(1, epochs + 1):
        order = list(range(len(prepared)))
        random.Random(5147 + epoch).shuffle(order)
        step = 4
        running = 0.0
        for start in range(0, len(order), step):
            batch = order[start:start + step]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                ids, positions, weights = prepared[i]
                x = torch.tensor([ids], device="cuda")
                indices = torch.tensor(positions, device="cuda", dtype=torch.long)
                w = torch.tensor(weights, device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=x, logits_to_keep=indices - 1, use_cache=False).logits[0]
                    loss = (F.cross_entropy(out.float(), x[0, indices], reduction="none") * w).sum() / w.sum()
                (loss / len(batch)).backward()
                running += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if start == 0 or (start // step + 1) % 5 == 0:
                done = min(start + step, len(order))
                print(f"Epoch {epoch} · {done}/{len(order)} examples · mean loss {running / done:.4f}", flush=True)
        ckpt = output_dir / f"epoch-{epoch}"
        model.save_pretrained(ckpt, safe_serialization=True)
        print(f"Saved local adapter {ckpt}", flush=True)


@torch.inference_mode()
def predict(model, tokenizer, messages, keys, *, labels=False):
    tokens = tokenizer(as_text(tokenizer, messages), return_tensors="pt", add_special_tokens=False).to("cuda")
    output = model.generate(**tokens, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id,
                            max_new_tokens=min(950, max(160, len(keys) * (75 if labels else 39) + 40)))
    raw = tokenizer.decode(output[0, tokens.input_ids.shape[1]:], skip_special_tokens=True)
    return parse(raw, keys), raw


def evaluate(model, tokenizer, bundle, surrounding, split, modes, name, output_dir):
    model.eval()
    path = output_dir / f"{name}-{split}.json"
    all_results = {}
    for mode in modes:
        out = []
        stats = {"pages": len(bundle[split]), "valid": 0, "pronoun_total": 0, "pronoun_exact": 0,
                 "reference_no_pronoun": 0, "added_pronoun": 0}
        for row in bundle[split]:
            page = {"id": row["id"], "ja": row["ja"]}
            context = surrounding if mode in {"story", "guided-story"} else None
            roles = None
            if mode.startswith("guided"):
                roles, _ = predict(model, tokenizer, messages_for(page, mode="role", surrounding=context), page["ja"], labels=True)
            translations, raw = predict(model, tokenizer, messages_for(page, mode=mode, surrounding=context, roles=roles), page["ja"])
            if translations is not None and any(not isinstance(val, str) or not val.strip() for val in translations.values()):
                translations = None
            stats["valid"] += translations is not None
            for key, vi in row["vi"].items():
                expected = words(vi)
                actual = words((translations or {}).get(key))
                if expected:
                    stats["pronoun_total"] += 1
                    stats["pronoun_exact"] += expected == actual
                else:
                    stats["reference_no_pronoun"] += 1
                    stats["added_pronoun"] += bool(actual)
            out.append({"id": page["id"], "ja": page["ja"], "reference": row["vi"], "prediction": translations,
                        "raw_if_invalid": raw if translations is None else None, "plan": roles})
            all_results[mode] = {"metrics": stats, "outputs": out}
            path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
            print(mode, row["id"], "JSON OK" if translations else "JSON INVALID",
                  f"{stats['pronoun_exact']}/{stats['pronoun_total']}", flush=True)
        print(mode, stats, flush=True)


def main():
    cli = argparse.ArgumentParser()
    add_experiment_paths(cli)
    cli.add_argument("--base", type=Path, required=True, help="Local Qwen3-4B-Instruct-2507 model and tokenizer")
    cli.add_argument("--adapter", type=Path, required=True, help="Local PEFT adapter to resume or evaluate")
    cli.add_argument("--epochs", type=int, default=0)
    cli.add_argument("--eval", choices=("valid", "test", "extra_test"))
    cli.add_argument("--modes", nargs="+", choices=("cold", "story", "guided", "guided-story"), default=("cold", "story"))
    cli.add_argument("--name", default="role-v3-local")
    args = cli.parse_args()
    if args.epochs < 0 or not (args.epochs or args.eval):
        cli.error("supply a positive --epochs count, --eval, or both")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(5147)
    data = json.loads((args.data_dir / "corpus-v2-bundle.json").read_text(encoding="utf-8"))
    surrounding = json.loads((args.data_dir / "ja-pages.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = open_model(args.base, args.adapter, training=args.epochs > 0)
    print(f"Ready on {torch.cuda.get_device_name()}", flush=True)
    if args.epochs:
        train(model, tokenizer, build_samples(data, surrounding), args.epochs, args.output_dir / "role-v3-local")
        model.gradient_checkpointing_disable()
    if args.eval:
        evaluate(model, tokenizer, data, surrounding, args.eval, args.modes, args.name, args.output_dir)


if __name__ == "__main__":
    main()
