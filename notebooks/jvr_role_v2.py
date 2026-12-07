"""Controlled diagnostics, realistic-context ablation, Role-SFT + DPO, and Q4_K_M verification for JVR v3."""

from datetime import datetime, timezone
import gc
import hashlib
import importlib
import os
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.import_utils import is_torchao_available
from sacrebleu.metrics import CHRF
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


BASE_REPO = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REV = "cdbee75f17c01a7cc42f958dc650907174af0554"
ORIGINAL_SHA = "d2a6cf745cfa721a29bd0e0dc3b8e9a32015dc2a4575dddf0749a7d8b35198f6"
ORIGINAL_NAME = "JVR-v3-Qwen3-4B-Manga-Ja-Vi-Q4_K_M.gguf"
DRIVE_ROOT = Path("/content/drive/MyDrive/JVR-v3-Colab")
WORK_ROOT = Path("/content/jvr-ice-princess")

PRONOUN_RE = re.compile(r"(?<!\w)(anh|em|chị|tớ|cậu|mình|tôi|bạn)(?!\w)", re.I)
STRICT_DRIFT_RE = re.compile(r"(?<!\w)(cháu|tao|mày|ngươi|ông|bà|thầy|cô|con)(?!\w)", re.I)
TRAIN_ROLE_WORDS = re.compile(
    r"(?<!\w)(anh|em|chị|tớ|cậu|mình|tôi|bạn|tao|mày|cháu|ông|bà|thầy|cô|con|ta|ngươi|thần)(?!\w)",
    re.I,
)
KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u31f0-\u31ff\uff66-\uff9f]")
CJK_HAN_RE = re.compile(r"[\u4e00-\u9fff]")

REALISTIC_ROLE_RULES = "\n".join([
    "Quy tắc phân vai hội thoại & độc thoại (rất quan trọng):",
    "- Nếu hội thoại gồm hai người có vai vế lệch nhau — một bên nói lịch sự (です/ます/でしょうか/ください) và bên kia nói suồng sã nam tính (俺/だ/な/くれ/か?) — phải GIỮ CỐ ĐỊNH hai vai ngược chiều qua từng bóng (người lịch sự xưng 'em' gọi 'anh'; người suồng sã xưng 'anh' gọi 'em'), tuyệt đối không đảo chiều giữa chừng.",
    "- Với người yêu / vợ chồng / cặp đôi quen thân không phải bạn học đồng trang lứa, KHÔNG tự ý đổi sang 'cháu', 'chị', hay 'tớ – cậu'.",
    "- Nếu bóng thoại là ĐỘC THOẠI NỘI TÂM hoặc suy nghĩ thầm về người khác ở ngôi thứ ba (彼女/彼, câu tự vấn 〜のか?/〜な/〜ようだ/〜気がする/〜てしまう), dịch là suy nghĩ bên trong (xưng 'mình' hoặc lược chủ ngữ tự nhiên), KHÔNG biến lời tự nhủ thành lời nói trực tiếp hướng vào 'anh/em/cậu'.",
    "- Khi các trang trước đang tiếp nối cùng một cảnh, giữ nguyên tên riêng và cặp đại từ đã thiết lập ở trang trước.",
])

ORACLE_NOTE = "Dùng đúng nhãn người nói, người nghe và độc thoại dưới đây (giữ cặp anh/em với cặp đôi Souta–Nagi, 'mình' cho độc thoại):"

POLITE_JA_RE = re.compile(r"です|ます|でしょうか|ください|ません|ありがとう|すみません|ごめん")
MASC_CASUAL_JA_RE = re.compile(r"俺|頼む|くれ(?:\b|!|\?|$)|[^で]だ(?:\b|!|$)|だろう|のかな|なのか|かな\?|か\?|じゃねえ|ぞ(?:\b|!|$)")
MONO_JA_RE = re.compile(r"彼女|彼氏|のだろうか|わけない|気がする|てしまう|のか\.\.|なんだろう|ようだな|みたいだ|はずだ|だよな$")

chrf_metric = CHRF(word_order=2)
tokenizer = None
CORPUS = None
SYSTEM_PROMPT = None


def load_bundle():
    global CORPUS, SYSTEM_PROMPT
    bundle = Path(os.environ.get("JVR_ROLE_V2_BUNDLE", DRIVE_ROOT / "corpus-v2-bundle.json"))
    CORPUS = json.loads(bundle.read_text(encoding="utf-8-sig"))
    SYSTEM_PROMPT = CORPUS["system_prompt"]
    # Verify zero overlap across splits
    train_ids = {r["id"] for r in CORPUS["train"]}
    valid_ids = {r["id"] for r in CORPUS["valid"]}
    test_ids = {r["id"] for r in CORPUS["test"]}
    extra_ids = {r["id"] for r in CORPUS["extra_test"]}
    assert not (train_ids & valid_ids)
    assert not (train_ids & test_ids)
    assert not (train_ids & extra_ids)
    assert not (valid_ids & test_ids)
    assert not (test_ids & extra_ids)
    return CORPUS


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def free_cuda(*objs):
    for obj in objs:
        try:
            del obj
        except Exception:
            pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        alloc = torch.cuda.memory_allocated() / (1024**3)
        print(f"[VRAM] allocated={alloc:.2f} GiB", flush=True)


def role_words(text):
    return tuple(m[0].casefold() for m in PRONOUN_RE.finditer(text or ""))


def extra_drift_words(text):
    return tuple(m[0].casefold() for m in STRICT_DRIFT_RE.finditer(text or ""))


def parse_page(text, keys):
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", stripped, flags=re.S | re.I).strip()
    try:
        value = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or set(value) != set(keys):
        return None
    if any(not isinstance(v, str) or not v.strip() for v in value.values()):
        return None
    return value


def oracle_role_hint(row, roles_map):
    lines = []
    for k, label in roles_map.items():
        sp = label["speaker"]
        rel = f"{sp} tự nhủ (độc thoại)" if label["mode"] == "độc thoại" else f"{sp} nói với {label['addressee']}"
        forms = []
        if label.get("self_form"):
            forms.append(f"xưng {label['self_form']}")
        if label.get("address_form"):
            forms.append(f"gọi {label['address_form']}")
        if forms:
            rel += " (" + ", ".join(forms) + ")"
        lines.append(f"{k}: {rel}")
    return ORACLE_NOTE + "\n" + "\n".join(lines)


def realistic_ja_cues(ja_dict):
    """Automatic speech-level / monologue hints inferred strictly from Japanese text (0 oracle labels)."""
    cues = []
    for k, ja in ja_dict.items():
        tags = []
        if POLITE_JA_RE.search(ja):
            tags.append("lịch sự (thường xưng 'em')")
        if MASC_CASUAL_JA_RE.search(ja):
            tags.append("suồng sã nam tính (thường xưng 'anh' hoặc tự nhủ)")
        if MONO_JA_RE.search(ja) or ("彼女" in ja and "。" not in ja):
            tags.append("có dấu hiệu độc thoại / ngôi 3")
        if tags:
            cues.append(f"- {k}: {', '.join(tags)}")
    return "\n".join(cues)


def source_messages(row, *, mode="cold", history=None, oracle_roles=None, guide=""):
    system = SYSTEM_PROMPT
    if mode == "oracle" and oracle_roles:
        system = SYSTEM_PROMPT + "\n\n[Vai hội thoại của từng bóng]\n" + oracle_role_hint(row, oracle_roles)
    elif mode == "realistic":
        system = SYSTEM_PROMPT + "\n\n" + REALISTIC_ROLE_RULES
        ja_notes = realistic_ja_cues(row["ja"])
        if ja_notes:
            system += "\n\n[Dấu hiệu ngữ khí tiếng Nhật]\n" + ja_notes
    if guide.strip():
        system += "\n\n[Ràng buộc xưng hô & thuật ngữ]:\n" + guide.strip()

    messages = [{"role": "system", "content": system}]
    for earlier in (history or []):
        messages.extend([
            {"role": "user", "content": json.dumps(earlier["ja"], ensure_ascii=False, separators=(",", ":"))},
            {"role": "assistant", "content": json.dumps(earlier["vi"], ensure_ascii=False, separators=(",", ":"))},
        ])
    messages.append({"role": "user", "content": json.dumps(row["ja"], ensure_ascii=False, separators=(",", ":"))})
    return messages


def prompt_text(row, **kwargs):
    return tokenizer.apply_chat_template(
        source_messages(row, **kwargs),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def prepare_runtime():
    assert torch.cuda.is_available(), "Phiên Colab cần GPU."
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory >= 14 * (1024**3), f"GPU cần >= 14 GiB: {props.name}"
    bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    if props.major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"GPU {props.name} ({props.total_memory / (1024**3):.1f} GiB) · dtype={dtype}", flush=True)
    try:
        is_torchao_available()
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=True)
        importlib.invalidate_caches()
        is_torchao_available.cache_clear()
    return dtype


def load_gguf_model(gguf_path, dtype):
    config = AutoConfig.from_pretrained(BASE_REPO, revision=BASE_REV)
    return AutoModelForCausalLM.from_pretrained(
        BASE_REPO, config=config, revision=BASE_REV, gguf_file=str(gguf_path),
        dtype=dtype, device_map={"": "cuda:0"},
    )


def load_clean_hf_model(dtype):
    return AutoModelForCausalLM.from_pretrained(
        BASE_REPO, revision=BASE_REV, dtype=dtype, device_map={"": "cuda:0"},
    )


@torch.inference_mode()
def evaluate_pages(
    model_to_eval,
    rows,
    label,
    *,
    mode="cold",
    sequential_history=False,
    oracle_roles_by_id=None,
    max_history=3,
):
    model_to_eval.eval()
    model_to_eval.config.use_cache = True
    metrics = {
        "pages": len(rows),
        "valid": 0,
        "pronoun_total": 0,
        "pronoun_exact": 0,
        "strict_role_clean": 0,
        "chau_drift_lines": 0,
        "kana_leak_pages": 0,
    }
    hypotheses, references, outputs = [], [], []
    seq_buf = []
    last_ch = None

    for i, row in enumerate(rows, 1):
        ch, raw_p = row["id"].rsplit("-p", 1)
        pnum = int(raw_p)
        if sequential_history:
            if last_ch != ch or (seq_buf and pnum - seq_buf[-1][0] > 1):
                seq_buf = []
            hist = [item[1] for item in seq_buf[-max_history:]]
        else:
            hist = []

        o_roles = (oracle_roles_by_id or {}).get(row["id"]) if mode == "oracle" else None
        text_prompt = prompt_text(row, mode=mode, history=hist, oracle_roles=o_roles)
        inp = tokenizer(text_prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        max_tokens = min(420, max(90, 28 * len(row["ja"]) + 48))
        result = model_to_eval.generate(
            **inp,
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.10,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
        raw = tokenizer.decode(result[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        prediction = parse_page(raw, row["vi"])
        metrics["valid"] += prediction is not None
        if prediction is not None:
            if any(KANA_RE.search(v) or CJK_HAN_RE.search(v) for v in prediction.values()):
                metrics["kana_leak_pages"] += 1
            seq_buf.append((pnum, {"ja": row["ja"], "vi": prediction}))
        last_ch = ch

        for key, reference in row["vi"].items():
            hypothesis = prediction.get(key, "") if prediction is not None else ""
            refs = role_words(reference)
            if refs:
                metrics["pronoun_total"] += 1
                matched = role_words(hypothesis) == refs
                metrics["pronoun_exact"] += int(matched)
                drift_toks = extra_drift_words(hypothesis)
                if "cháu" in drift_toks:
                    metrics["chau_drift_lines"] += 1
                metrics["strict_role_clean"] += int(matched and not drift_toks)
            hypotheses.append(hypothesis)
            references.append(reference)

        outputs.append({
            "id": row["id"],
            "ja": row["ja"],
            "reference": row["vi"],
            "prediction": prediction,
            "raw_if_invalid": raw if prediction is None else None,
        })
        print(f"  [{label}] {i}/{len(rows)} {row['id']} -> {'OK' if prediction is not None else 'INVALID'}", flush=True)

    metrics["chrf++"] = round(chrf_metric.corpus_score(hypotheses, [references]).score, 2)
    metrics["score"] = round(
        0.50 * metrics["pronoun_exact"] / metrics["pronoun_total"]
        + 0.35 * metrics["chrf++"] / 100.0
        + 0.15 * metrics["valid"] / metrics["pages"],
        4,
    )
    print(f"=> {label}: {metrics}", flush=True)
    return {"metrics": metrics, "outputs": outputs}


@torch.inference_mode()
def evaluate_general_manga(model_to_eval, scenes, label):
    model_to_eval.eval()
    model_to_eval.config.use_cache = True
    valid_pages = total_pages = kana_free = cjk_free = cue_hits = cue_total = 0
    pronoun_total = pronoun_exact = strict_clean = chau_drift = 0
    hypotheses, references = [], []

    for scene_index, scene in enumerate(scenes, 1):
        hist = []
        for page in scene["pages"]:
            total_pages += 1
            row = {"ja": page["ja"], "vi": page["vi"]}
            tp = prompt_text(row, mode="cold", history=hist[-3:], guide=scene.get("guide", ""))
            inp = tokenizer(tp, return_tensors="pt", add_special_tokens=False).to("cuda")
            result = model_to_eval.generate(
                **inp,
                max_new_tokens=min(360, max(80, 30 * len(page["ja"]) + 48)),
                do_sample=False,
                repetition_penalty=1.10,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            raw = tokenizer.decode(result[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
            pred = parse_page(raw, page["vi"])
            if pred is not None:
                valid_pages += 1
                joined = "\n".join(pred.values())
                kana_free += not bool(KANA_RE.search(joined))
                cjk_free += not bool(CJK_HAN_RE.search(joined))
                hist.append({"ja": page["ja"], "vi": pred})
            else:
                joined = ""
            checks = page.get("checks") or {}
            joined_cf = joined.casefold()
            for group in checks.get("must_contain_any", ()):
                if group:
                    cue_total += 1
                    cue_hits += pred is not None and any(token.casefold() in joined_cf for token in group)
            for banned in checks.get("must_not_contain", ()):
                cue_total += 1
                cue_hits += pred is not None and banned.casefold() not in joined_cf
            for key, reference in page["vi"].items():
                hypothesis = pred.get(key, "") if pred is not None else ""
                references.append(reference)
                hypotheses.append(hypothesis)
                expected_roles = role_words(reference)
                expected_extra = extra_drift_words(reference)
                observed_extra = extra_drift_words(hypothesis)
                if expected_roles:
                    pronoun_total += 1
                    same_roles = role_words(hypothesis) == expected_roles
                    pronoun_exact += same_roles
                    strict_clean += same_roles and expected_extra == observed_extra
                    chau_drift += observed_extra.count("cháu") > expected_extra.count("cháu")
        if scene_index in (5, 10, 15, 20, len(scenes)):
            print(f"  [{label}] {scene_index}/{len(scenes)} cảnh", flush=True)
    res = {
        "scenes": len(scenes),
        "pages": total_pages,
        "valid": valid_pages,
        "valid_pages": valid_pages,
        "pronoun_total": pronoun_total,
        "pronoun_exact": pronoun_exact,
        "strict_role_clean": strict_clean,
        "chau_drift_lines": chau_drift,
        "chrf++": round(chrf_metric.corpus_score(hypotheses, [references]).score, 2),
        "kana_free_pages": kana_free,
        "cjk_free_pages": cjk_free,
        "cue_hits": cue_hits,
        "cue_total": cue_total,
        "cue_rate": round(100.0 * cue_hits / cue_total, 1) if cue_total else 100.0,
    }
    print(f"=> [{label}] General Eval: {res}", flush=True)
    return res


def make_sft_examples():
    """Build multi-view role-aware SFT + general manga regularization examples (max_len <= 1536)."""
    ice_train = CORPUS["train"]
    examples = []

    def add_ex(tag, row, *, mode="cold", history=None, oracle_roles=None, guide="", repeat=1):
        pref = tokenizer(
            prompt_text(row, mode=mode, history=history, oracle_roles=oracle_roles, guide=guide),
            add_special_tokens=False,
        ).input_ids
        target_text = json.dumps(row["vi"], ensure_ascii=False, separators=(",", ":")) + tokenizer.eos_token
        enc = tokenizer(target_text, add_special_tokens=False, return_offsets_mapping=True)
        targ = enc.input_ids
        roles = [m.span() for m in TRAIN_ROLE_WORDS.finditer(target_text)]
        w = [
            2.5 if any(s < r and e > l for l, r in roles) else 1.0
            for s, e in enc.offset_mapping
        ]
        while len(pref) + len(targ) > 1536 and history:
            history = history[1:]
            pref = tokenizer(
                prompt_text(row, mode=mode, history=history, oracle_roles=oracle_roles, guide=guide),
                add_special_tokens=False,
            ).input_ids
        if len(pref) + len(targ) <= 1536:
            for _ in range(repeat):
                examples.append((tag, pref + targ, targ, w))

    # Build consecutive sequence chains within train split only (never touching valid/test!)
    for idx, row in enumerate(ice_train):
        ch, raw_p = row["id"].rsplit("-p", 1)
        pnum = int(raw_p)
        seq_hist = []
        for back in range(idx - 1, -1, -1):
            prev = ice_train[back]
            pch, praw_p = prev["id"].rsplit("-p", 1)
            if pch != ch:
                break
            seq_hist.insert(0, {"ja": prev["ja"], "vi": prev["vi"]})
            if len(seq_hist) >= 3:
                break

        # 1. Cold exact SYSTEM_PROMPT (2x weight so cold no-label inference excels)
        add_ex(f"{row['id']}:cold", row, mode="cold", history=[], repeat=2)
        # 2. Sequential history + exact SYSTEM_PROMPT
        if seq_hist:
            add_ex(f"{row['id']}:seq", row, mode="cold", history=seq_hist, repeat=1)
        # 3. Realistic Lilyzono role rules + JA speech-level cues + history
        add_ex(f"{row['id']}:real", row, mode="realistic", history=seq_hist[-2:], repeat=1)
        # 4. Auxiliary oracle view (optional guidance responsiveness)
        add_ex(f"{row['id']}:oracle", row, mode="oracle", history=seq_hist[-1:], oracle_roles=row.get("roles"), repeat=1)

    # Regularize with curated general manga pages covering all 15 registers
    rng = random.Random(4126)
    gen_pages = []
    for scene in CORPUS["general_train"]:
        for pidx, page in enumerate(scene["pages"]):
            hist = [{"ja": p["ja"], "vi": p["vi"]} for p in scene["pages"][max(0, pidx - 2):pidx]]
            gen_pages.append((scene["id"], pidx, page, hist, scene.get("guide", "")))
    rng.shuffle(gen_pages)
    for sid, pidx, page, hist, guide in gen_pages[:120]:
        row = {"ja": page["ja"], "vi": page["vi"]}
        add_ex(f"{sid}-p{pidx+1}", row, mode="cold", history=hist, guide=guide, repeat=1)

    return examples


def _replace_word_ci(text, old, new):
    pat = re.compile(rf"(?<!\w){re.escape(old)}(?!\w)", re.I)

    def _sub(m):
        tok = m.group(0)
        return new.capitalize() if tok and tok[0].isupper() else new

    return pat.sub(_sub, text)


def make_role_dpo_pairs():
    """Synthesize anti-role-reversal, anti-monologue-confusion & anti-drift DPO pairs strictly from train split."""
    pairs = []
    for row in CORPUS["train"]:
        roles = row.get("roles", {})
        vi_items = list(row["vi"].items())

        # Pair 1: Swap anh <-> em on dialogue lines (exact fix for B009 & B004 reversals)
        swap_dict = dict(vi_items)
        swapped = False
        for k, val in vi_items:
            r = roles.get(k)
            if r and r["mode"] == "lời nói" and r.get("self_form") in ("anh", "em"):
                tmp = _replace_word_ci(val, "anh", "__EMP__")
                tmp = _replace_word_ci(tmp, "em", "anh")
                tmp = tmp.replace("__EMP__", "em").replace("__emp__", "em")
                if tmp != val:
                    swap_dict[k] = tmp
                    swapped = True
        if swapped:
            pairs.append((row, [], row["vi"], swap_dict))

        # Pair 2: Turn monologue ("mình") into spoken address ("em"/"anh") OR corrupt register to "cháu"/"tớ-cậu"
        mono_dict = dict(vi_items)
        mono_changed = False
        for k, val in vi_items:
            r = roles.get(k)
            if r and r["mode"] == "độc thoại":
                nxt = _replace_word_ci(val, "mình", "em")
                if nxt == val and "anh" not in val.lower():
                    nxt = f"Anh nghĩ {val[0].lower()}{val[1:]}" if len(val) > 1 else val
                if nxt != val:
                    mono_dict[k] = nxt
                    mono_changed = True
        if mono_changed:
            pairs.append((row, [], row["vi"], mono_dict))

        # Pair 3: Corrupt anh/em into cháu/chị/tớ-cậu register drift or wrong name
        drift_dict = dict(vi_items)
        drift_changed = False
        for k, val in vi_items:
            nxt = _replace_word_ci(val, "em", "cháu")
            nxt = _replace_word_ci(nxt, "anh", "tớ")
            nxt = nxt.replace("Souta", "Tsubasa").replace("Nagi", "Nami")
            if nxt != val:
                drift_dict[k] = nxt
                drift_changed = True
        if drift_changed:
            pairs.append((row, [], row["vi"], drift_dict))

    encoded = []
    for row, hist, chosen_obj, rej_obj in pairs:
        pt = prompt_text(row, mode="cold", history=hist)
        pref_ids = tokenizer(pt, add_special_tokens=False).input_ids
        ch_ids = tokenizer(json.dumps(chosen_obj, ensure_ascii=False, separators=(",", ":")) + tokenizer.eos_token, add_special_tokens=False).input_ids
        rj_ids = tokenizer(json.dumps(rej_obj, ensure_ascii=False, separators=(",", ":")) + tokenizer.eos_token, add_special_tokens=False).input_ids
        if len(pref_ids) + max(len(ch_ids), len(rj_ids)) <= 1280:
            encoded.append((pref_ids, ch_ids, rj_ids))
    return encoded


def _seq_logps(model, pref_ids, resp_ids, dtype):
    full = torch.tensor([pref_ids + resp_ids], dtype=torch.long, device="cuda")
    targ = torch.tensor(resp_ids, dtype=torch.long, device="cuda")
    with torch.autocast("cuda", dtype=dtype):
        logits = model(input_ids=full, use_cache=False, logits_to_keep=len(resp_ids) + 1).logits[0, :-1]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_lp = log_probs.gather(1, targ.unsqueeze(1)).squeeze(1)
    return tok_lp.sum()


def run_zero_vram_dpo(adapter, dpo_items, dtype, valid_rows, output_dir, epochs=1, lr=8e-6, beta=0.1, grad_accum=4):
    if not dpo_items:
        return None
    weights = [p for p in adapter.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    # Precompute frozen base ref_logps using disable_adapter() (0 extra VRAM!)
    adapter.eval()
    cached = []
    with torch.inference_mode():
        with adapter.disable_adapter():
            for pref_ids, ch_ids, rj_ids in dpo_items:
                rc = float(_seq_logps(adapter, pref_ids, ch_ids, dtype))
                rr = float(_seq_logps(adapter, pref_ids, rj_ids, dtype))
                cached.append((pref_ids, ch_ids, rj_ids, rc, rr))

    for ep in range(1, epochs + 1):
        adapter.train()
        adapter.config.use_cache = False
        order = list(range(len(cached)))
        random.Random(9000 + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        losses = []
        for start in range(0, len(order), grad_accum):
            grp = order[start : start + grad_accum]
            for idx in grp:
                pref_ids, ch_ids, rj_ids, ref_c, ref_r = cached[idx]
                with torch.no_grad():
                    pc_val = float(_seq_logps(adapter, pref_ids, ch_ids, dtype))
                    pr_val = float(_seq_logps(adapter, pref_ids, rj_ids, dtype))
                margin = (pc_val - ref_c) - (pr_val - ref_r)
                loss_t = -F.logsigmoid(torch.tensor(beta * margin))
                loss_val = float(loss_t)
                assert torch.isfinite(loss_t).item(), f"Non-finite DPO loss ep={ep} idx={idx}"
                losses.append(loss_val)
                # Analytic chain rule: keep only 1 graph in VRAM at a time
                g = float(-beta * torch.sigmoid(torch.tensor(-beta * margin))) / len(grp)
                pol_c = _seq_logps(adapter, pref_ids, ch_ids, dtype)
                scaler.scale(g * pol_c).backward()
                del pol_c
                pol_r = _seq_logps(adapter, pref_ids, rj_ids, dtype)
                scaler.scale((-g) * pol_r).backward()
                del pol_r
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        print(f"DPO Epoch {ep} · mean loss {sum(losses)/len(losses):.4f} ({len(cached)} pairs)", flush=True)

    dpo_valid = evaluate_pages(adapter, valid_rows, "DPO / validation cold", mode="cold")
    adapter.save_pretrained(output_dir / "adapter-dpo", safe_serialization=True)
    del opt, scaler, weights
    free_cuda()
    return dpo_valid


def quantize_model_to_gguf(merged, out_gguf_path, dtype):
    merged_dir = out_gguf_path.parent / "hf-merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    del merged
    free_cuda()

    cpp = WORK_ROOT / "llama.cpp-b13026"
    if not cpp.is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", "b13026", "https://github.com/ggml-org/llama.cpp.git", str(cpp)],
            check=True,
        )
    quantizer = cpp / "build/bin/llama-quantize"
    if not quantizer.is_file():
        subprocess.run(
            ["cmake", "-S", str(cpp), "-B", str(cpp / "build"),
             "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DLLAMA_BUILD_EXAMPLES=OFF", "-DCMAKE_BUILD_TYPE=Release"],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(cpp / "build"), "--target", "llama-quantize", "-j", "4"], check=True)

    f16_path = out_gguf_path.parent / "temporary-f16.gguf"
    subprocess.run([sys.executable, str(cpp / "convert_hf_to_gguf.py"), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_path)], check=True)
    subprocess.run([str(quantizer), str(f16_path), str(out_gguf_path), "Q4_K_M"], check=True)
    with out_gguf_path.open("rb") as chk:
        assert chk.read(4) == b"GGUF"
    f16_path.unlink(missing_ok=True)
    shutil.rmtree(merged_dir, ignore_errors=True)
    return out_gguf_path


def write_json(path, val):
    path.write_text(json.dumps(val, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    global tokenizer
    load_bundle()
    dtype = prepare_runtime()
    torch.manual_seed(4126)
    torch.cuda.manual_seed_all(4126)
    random.seed(4126)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    output_dir = DRIVE_ROOT / "Ice-Princess-Vai-Hoi-Thoai" / f"v2-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"THƯ MỤC KẾT QUẢ: {output_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_REPO, revision=BASE_REV)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Verify original GGUF on Drive
    orig_gguf = WORK_ROOT / ORIGINAL_NAME
    if not orig_gguf.exists():
        shutil.copyfile(DRIVE_ROOT / "JVR-v3-Qwen3-4B-Manga-Ja-Vi" / ORIGINAL_NAME, orig_gguf)
    assert digest(orig_gguf) == ORIGINAL_SHA, "Checksum GGUF gốc không khớp!"

    # === PHASE A: 6-WAY CONTROLLED DIAGNOSTICS ===
    ablations = {}
    base_model = load_gguf_model(orig_gguf, dtype)
    ablations["jvr_v3_base_cold"] = evaluate_pages(
        base_model, CORPUS["test"], "A1_jvr_v3_base_cold", mode="cold", sequential_history=False
    )
    write_json(output_dir / "ablation-diagnostics.json", ablations)
    ablations["jvr_v3_base_oracle_roles"] = evaluate_pages(
        base_model, CORPUS["test"], "A2_jvr_v3_base_oracle_roles", mode="oracle",
        sequential_history=False, oracle_roles_by_id=CORPUS["test_oracle_roles"]
    )
    write_json(output_dir / "ablation-diagnostics.json", ablations)
    ablations["jvr_v3_base_realistic_ctx"] = evaluate_pages(
        base_model, CORPUS["test"], "A3_jvr_v3_base_realistic_ctx", mode="realistic", sequential_history=True
    )
    write_json(output_dir / "ablation-diagnostics.json", ablations)
    del base_model
    free_cuda()

    clean_model = load_clean_hf_model(dtype)
    ablations["qwen3_clean_cold"] = evaluate_pages(
        clean_model, CORPUS["test"], "A4_qwen3_clean_cold", mode="cold", sequential_history=False
    )
    write_json(output_dir / "ablation-diagnostics.json", ablations)
    ablations["qwen3_clean_oracle_roles"] = evaluate_pages(
        clean_model, CORPUS["test"], "A5_qwen3_clean_oracle_roles", mode="oracle",
        sequential_history=False, oracle_roles_by_id=CORPUS["test_oracle_roles"]
    )
    write_json(output_dir / "ablation-diagnostics.json", ablations)
    ablations["qwen3_clean_realistic_ctx"] = evaluate_pages(
        clean_model, CORPUS["test"], "A6_qwen3_clean_realistic_ctx", mode="realistic", sequential_history=True
    )
    write_json(output_dir / "ablation-diagnostics.json", {
        k: {"metrics": v["metrics"], "outputs": v["outputs"]} for k, v in ablations.items()
    })

    # === PHASE B: ROLE-AWARE MULTI-TURN SFT + ANTI-REVERSAL DPO ON CLEAN QWEN3-4B ===
    adapter = get_peft_model(
        clean_model,
        LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    adapter.print_trainable_parameters()
    adapter.enable_input_require_grads()
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    sft_examples = make_sft_examples()
    print(f"SFT samples: {len(sft_examples)} (role+history Ice Princess + general manga regularizer)", flush=True)
    weights = [p for p in adapter.parameters() if p.requires_grad]
    epochs = 3
    grad_accum = 4
    total_opt_steps = max(1, (len(sft_examples) * epochs + grad_accum - 1) // grad_accum)
    optimizer = torch.optim.AdamW(weights, lr=6e-5, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=6e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    best_sft = None
    best_sft_rank = None
    for ep in range(1, epochs + 1):
        adapter.train()
        adapter.config.use_cache = False
        order = list(range(len(sft_examples)))
        random.Random(4126 + ep).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for start in range(0, len(order), grad_accum):
            grp = order[start : start + grad_accum]
            for idx in grp:
                _, ids, targ, tok_w = sft_examples[idx]
                x = torch.tensor([ids], dtype=torch.long, device="cuda")
                y = torch.tensor(targ, dtype=torch.long, device="cuda")
                imp = torch.tensor(tok_w, dtype=torch.float32, device="cuda")
                with torch.autocast("cuda", dtype=dtype):
                    logits = adapter(input_ids=x, use_cache=False, logits_to_keep=len(targ) + 1).logits[0, :-1]
                    each = F.cross_entropy(logits.float(), y, reduction="none")
                    loss = (imp * each).sum() / imp.sum()
                assert torch.isfinite(loss).item(), f"Non-finite SFT loss ep={ep} idx={idx}"
                losses.append(float(loss.detach()))
                scaler.scale(loss / len(grp)).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if start % 80 == 0:
                print(f"  SFT {ep}/{epochs} · {start + len(grp)}/{len(order)} mẫu", flush=True)
        print(f"SFT Epoch {ep}/{epochs} · mean loss={sum(losses)/len(losses):.4f}", flush=True)

        val_res = evaluate_pages(adapter, CORPUS["valid"], f"SFT ep{ep} / valid cold", mode="cold")
        m = val_res["metrics"]
        rank = (m["pronoun_exact"], m["valid"], m["chrf++"])
        if best_sft_rank is None or rank > best_sft_rank:
            best_sft_rank = rank
            best_sft = {"epoch": ep, "valid": val_res}
            adapter.save_pretrained(output_dir / "adapter-sft-best", safe_serialization=True)
            write_json(output_dir / "validation-sft-selected.json", best_sft)

    del optimizer, scheduler, scaler, weights
    free_cuda()
    set_peft_model_state_dict(adapter, load_file(str(output_dir / "adapter-sft-best" / "adapter_model.safetensors")))

    dpo_items = make_role_dpo_pairs()
    dpo_valid = run_zero_vram_dpo(adapter, dpo_items, dtype, CORPUS["valid"], output_dir, epochs=1, lr=8e-6, beta=0.1, grad_accum=4)
    chosen_stage = f"sft-ep{best_sft['epoch']}"
    if dpo_valid is not None:
        dm = dpo_valid["metrics"]
        sm = best_sft["valid"]["metrics"]
        if (dm["pronoun_exact"], dm["valid"]) > (sm["pronoun_exact"], sm["valid"]) or (
            dm["pronoun_exact"] == sm["pronoun_exact"] and dm["valid"] >= sm["valid"] and dm["chrf++"] >= sm["chrf++"] - 0.5
        ):
            chosen_stage = f"sft-ep{best_sft['epoch']}+dpo"
            adapter.save_pretrained(output_dir / "adapter", safe_serialization=True)
        else:
            print("[DPO] Restoring SFT-best weights (DPO did not improve validation)", flush=True)
            set_peft_model_state_dict(adapter, load_file(str(output_dir / "adapter-sft-best" / "adapter_model.safetensors")))
            adapter.save_pretrained(output_dir / "adapter", safe_serialization=True)
    else:
        adapter.save_pretrained(output_dir / "adapter", safe_serialization=True)

    # === PHASE C: EVALUATE WINNING ADAPTER ===
    adapter_eval = {
        "stage": chosen_stage,
        "test_cold": evaluate_pages(adapter, CORPUS["test"], f"{chosen_stage} / test cold", mode="cold", sequential_history=False),
        "test_realistic_ctx": evaluate_pages(adapter, CORPUS["test"], f"{chosen_stage} / test realistic_ctx", mode="realistic", sequential_history=True),
        "extra_unseen_cold": evaluate_pages(adapter, CORPUS["extra_test"], f"{chosen_stage} / extra8 cold", mode="cold", sequential_history=False),
        "extra_unseen_realistic_ctx": evaluate_pages(adapter, CORPUS["extra_test"], f"{chosen_stage} / extra8 realistic_ctx", mode="realistic", sequential_history=True),
        "general_eval_25scenes": evaluate_general_manga(adapter, CORPUS["general_eval"], f"{chosen_stage} / general25"),
    }

    write_json(output_dir / "adapter-eval-v2.json", adapter_eval)
    print(f"Đã lưu chỉ số adapter · {output_dir}", flush=True)

    # === PHASE D: STRICT QUANTIZATION & RELEASE GATE ===
    base_exact = ablations["jvr_v3_base_cold"]["metrics"]["pronoun_exact"]
    release_floor = max(7, base_exact)
    ad_exact = adapter_eval["test_cold"]["metrics"]["pronoun_exact"]
    quantized_eval = None
    exported_gguf = None

    if ad_exact > release_floor:
        tmp_gguf = WORK_ROOT / f"rolev2-{stamp}" / "JVR-v3-Ice-Princess-RoleV2-Q4_K_M.gguf"
        tmp_gguf.parent.mkdir(parents=True, exist_ok=True)
        merged = adapter.merge_and_unload().to("cpu", dtype=dtype)
        del adapter, clean_model
        free_cuda()
        quantize_model_to_gguf(merged, tmp_gguf, dtype)

        q_model = load_gguf_model(tmp_gguf, dtype)
        quantized_eval = {
            "test_cold": evaluate_pages(q_model, CORPUS["test"], "Q4_K_M / test cold", mode="cold", sequential_history=False),
            "test_realistic_ctx": evaluate_pages(q_model, CORPUS["test"], "Q4_K_M / test realistic_ctx", mode="realistic", sequential_history=True),
            "extra_unseen_cold": evaluate_pages(q_model, CORPUS["extra_test"], "Q4_K_M / extra8 cold", mode="cold", sequential_history=False),
            "extra_unseen_realistic_ctx": evaluate_pages(q_model, CORPUS["extra_test"], "Q4_K_M / extra8 realistic_ctx", mode="realistic", sequential_history=True),
            "general_eval_25scenes": evaluate_general_manga(q_model, CORPUS["general_eval"], "Q4_K_M / general25"),
        }
        qm = quantized_eval["test_cold"]["metrics"]
        if qm["pronoun_exact"] > release_floor and qm["valid"] == 14:
            dest = output_dir / tmp_gguf.name
            shutil.copyfile(tmp_gguf, dest)
            q_sha = digest(tmp_gguf)
            assert digest(dest) == q_sha
            exported_gguf = {"path": str(dest), "bytes": dest.stat().st_size, "sha256": q_sha}
            print(f"GGUF ĐẠT NGƯỠNG & ĐÃ LƯU: {dest} | {dest.stat().st_size} bytes | sha256={q_sha}", flush=True)
        else:
            print(f"GIỮ ADAPTER: Q4_K_M cold đạt {qm['pronoun_exact']}/37 (chưa vượt {release_floor}/37 hoặc lỗi JSON).", flush=True)
        del q_model
        free_cuda()
    else:
        print(f"GIỮ ADAPTER: Adapter cold đạt {ad_exact}/37 (chưa vượt {release_floor}/37), không xuất GGUF.", flush=True)
        del adapter, clean_model
        free_cuda()

    final_report = {
        "chosen_stage": chosen_stage,
        "ablations_summary": {k: v["metrics"] for k, v in ablations.items()},
        "validation_sft_best": best_sft["valid"]["metrics"],
        "validation_dpo": dpo_valid["metrics"] if dpo_valid else None,
        "adapter_summary": {
            k: (v["metrics"] if isinstance(v, dict) and "metrics" in v else v)
            for k, v in adapter_eval.items()
        },
        "quantized_summary": {
            k: (v["metrics"] if isinstance(v, dict) and "metrics" in v else v)
            for k, v in quantized_eval.items()
        } if quantized_eval else None,
        "exported_gguf": exported_gguf,
        "ablations": ablations,
        "adapter_eval": adapter_eval,
        "quantized_eval": quantized_eval,
    }
    write_json(output_dir / "test-compare-v2.json", final_report)
    print("\n=== FINAL SUMMARY (COLD BENCHMARK GATE = >7/37) ===", flush=True)
    for k, m in final_report["ablations_summary"].items():
        print(f"  {k:<28}: {m}", flush=True)
    for k, m in final_report["adapter_summary"].items():
        print(f"  adapter/{k:<20}: {m}", flush=True)
    if final_report["quantized_summary"]:
        for k, m in final_report["quantized_summary"].items():
            print(f"  Q4_K_M/{k:<21}: {m}", flush=True)
    print(f"DONE · {output_dir}", flush=True)


if __name__ == "__main__":
    main()
