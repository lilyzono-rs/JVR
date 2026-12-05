"""Page-level dialogue data, dual Koharu/Lilyzono prompts, and strict validators."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
BASE_MODEL = "tencent/Hy-MT3-7B"
BASE_REVISION = "769b1a2c00af445807aa1b623a43f21549b9feae"
BASE_MODEL_1_8B = "tencent/Hy-MT3-1.8B"
BASE_MODEL_4B = "Qwen/Qwen3-4B-Instruct-2507"
BASE_MODEL_4B_GGUF = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
SYSTEM = (
    "Translate the manga text in each message into Vietnamese. Each message is a page's "
    "texts as a JSON object, numbered in reading order: translate only the values, and "
    "never alter the structure or the keys. Output only the translated JSON, without any "
    "explanation. Use earlier pages for names, terms, tone, and forms of address. "
    "Keep the dialogue concise, preserve uncertainty, and never repeat words, syllables, or phrases in a loop."
)
HISTORY_PAGES = 2
HISTORY_PAGES_LILYZONO = 4
HISTORY_CHARS_LILYZONO = 4500

KANA_RE = re.compile(r"[\u3041-\u3096\u30a1-\u30fa\u31f0-\u31ff\uff66-\uff9f]")
CJK_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
CHAR_REPEAT_RE = re.compile(r"([^\W\d_])\1{5,}", re.UNICODE)
NOSPACE_SYLLABLE_REPEAT_RE = re.compile(r"([^\W\d_]{2,4})\1{3,}", re.IGNORECASE | re.UNICODE)
PHRASE_REPEAT_RE = re.compile(r"(\b\w+(?:\s+\w+){1,5}\b)(?:\s+\1){2,}", re.IGNORECASE)


@dataclass(frozen=True)
class Page:
    ja: dict[str, str]
    vi: dict[str, str]
    sfx_keys: tuple[str, ...] = ()
    panels: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Scene:
    id: str
    pages: list[Page]
    guide: str = ""
    glossary: dict[str, str] = field(default_factory=dict)


def koharu_keys(count: int) -> list[str]:
    width = len(str(count))
    return [str(number).zfill(width) for number in range(1, count + 1)]


def lilyzono_keys(count: int) -> list[str]:
    return [f"B{number:03d}" for number in range(1, count + 1)]


def remap_keys(values: dict[str, str], target_keys: list[str]) -> dict[str, str]:
    if len(values) != len(target_keys):
        raise ValueError(f"Expected {len(target_keys)} values, got {len(values)}")
    return dict(zip(target_keys, values.values(), strict=True))


def json_object(values):
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def koharu_json(values):
    return json.dumps(values, ensure_ascii=False, indent=2)


def unique_keys(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON key")
    return result


def aligned_page(ja, vi, *, sfx=None, panels=None):
    if not isinstance(ja, list) or not isinstance(vi, list) or not ja or len(ja) != len(vi):
        raise ValueError("Expected equal, nonempty Japanese and Vietnamese line arrays")
    if any(not isinstance(line, str) or not line.strip() for line in ja + vi):
        raise ValueError("Every line must contain text")
    keys = koharu_keys(len(ja))

    sfx_keys: tuple[str, ...] = ()
    if sfx is not None:
        if not isinstance(sfx, list) or any(not isinstance(i, int) or not 0 <= i < len(ja) for i in sfx):
            raise ValueError("Invalid sfx index list")
        sfx_keys = tuple(keys[i] for i in sfx)

    panel_groups: tuple[tuple[str, ...], ...] = ()
    if panels is not None:
        if not isinstance(panels, list):
            raise ValueError("Invalid panels grouping")
        groups = []
        for group in panels:
            if not isinstance(group, list) or not group:
                raise ValueError("Each panel group must be a non-empty list of indices")
            if any(not isinstance(i, int) or not 0 <= i < len(ja) for i in group):
                raise ValueError("Panel index out of range")
            groups.append(tuple(keys[i] for i in group))
        panel_groups = tuple(groups)

    return Page(
        dict(zip(keys, ja, strict=True)),
        dict(zip(keys, vi, strict=True)),
        sfx_keys=sfx_keys,
        panels=panel_groups,
    )


def read_scenes(path):
    scenes = []
    with Path(path).open(encoding="utf-8") as data:
        for line_number, line in enumerate(data, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line, object_pairs_hook=unique_keys)
                scene_id = record["id"]
                if not isinstance(scene_id, str) or not scene_id.strip():
                    raise ValueError("Expected a scene ID")
                guide = record.get("guide", "")
                if not isinstance(guide, str):
                    raise ValueError("guide must be a string")
                glossary = record.get("glossary", {})
                if not isinstance(glossary, dict) or any(
                    not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip()
                    for k, v in glossary.items()
                ):
                    raise ValueError("glossary must be a dict of non-empty strings")
                pages = [
                    aligned_page(
                        item["ja"],
                        item["vi"],
                        sfx=item.get("sfx"),
                        panels=item.get("panels"),
                    )
                    for item in record["pages"]
                ]
                if not pages:
                    raise ValueError("Expected at least one page")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            scenes.append(Scene(scene_id, pages, guide=guide, glossary=glossary))
    if not scenes:
        raise ValueError(f"No scenes in {path}")
    return scenes


def check_corpus(train, heldout):
    ids = [scene.id for scene in train + heldout]
    if len(ids) != len(set(ids)):
        raise ValueError("Scene IDs must be unique across training and evaluation")
    train_pages = {tuple(page.ja.values()) for scene in train for page in scene.pages}
    heldout_pages = {tuple(page.ja.values()) for scene in heldout for page in scene.pages}
    if train_pages & heldout_pages:
        raise ValueError("A source page occurs in both training and evaluation")


def read_corpus(train_paths, eval_paths):
    train = [scene for path in train_paths for scene in read_scenes(path)]
    heldout = [scene for path in eval_paths for scene in read_scenes(path)]
    check_corpus(train, heldout)
    return train, heldout


def training_corpus():
    return read_corpus([ROOT / "data/train.jsonl"], [ROOT / "data/eval.jsonl"])


def _map_key_refs(source_keys, target_keys, refs):
    mapping = dict(zip(source_keys, target_keys, strict=True))
    return tuple(mapping[key] for key in refs if key in mapping)


def system_for(style="koharu", *, guide="", glossary=None, sfx_keys=(), panels=()):
    glossary = glossary or {}
    if style == "koharu":
        parts = [SYSTEM]
        extra = []
        if glossary:
            extra.append("Glossary:\n" + "\n".join(f"- {k} -> {v}" for k, v in glossary.items()))
        if guide.strip():
            extra.append(guide.strip())
        if extra:
            parts.append("\n\n".join(extra))
        return "\n\n".join(parts)

    if style == "lilyzono":
        lines = [
            "Translate Japanese manga dialogue, narration and sound effects into natural Vietnamese.",
            "Preserve meaning, tone, uncertainty and the numbered JSON keys. Use the reading order and earlier pages as context.",
            "Keep each balloon concise. Use the provided forms of address and names exactly.",
            "When the relationship is unclear, use neutral wording or omit the subject naturally. Never invent a speaker, gender or relationship.",
            'Keep Vietnamese pronouns and honorifics consistent within each panel and across connected pages; NEVER use stiff "bạn" for close peers/siblings, and resolve そっち/こっち by pronoun instead of literal "bên đó/bên này".',
            "NEVER repeat the same word, syllable, or phrase in a loop; NEVER output identical translations for unrelated lines.",
        ]
        if len(panels) >= 2:
            panel_desc = "; ".join(
                f"Panel {idx}: {', '.join(group)}" for idx, group in enumerate(panels, start=1)
            )
            lines.append(f"Panel grouping (reading order): {panel_desc}")
        if sfx_keys:
            lines.append(
                f"Off-bubble sound effects or scene text keys: {', '.join(sfx_keys)}. "
                "Translate them as concise natural manga sound effects/captions."
            )
        lines.append("Return exactly one string per input key, with no remarks or markdown.")
        if glossary:
            lines.append(
                "[Chapter recurring terms]\n"
                + "\n".join(f"{ja_term} → {vi_term}" for ja_term, vi_term in glossary.items())
            )
        if guide.strip():
            lines.append("[Hard Constraint] Names, terms and forms of address:\n" + guide.strip())
        return "\n".join(lines)

    raise ValueError(f"Unsupported prompt style: {style}")


def prompt_for(
    source,
    history,
    *,
    style="koharu",
    guide="",
    glossary=None,
    sfx_keys=(),
    panels=(),
    history_pages=None,
    history_chars=HISTORY_CHARS_LILYZONO,
):
    if style == "koharu":
        limit = HISTORY_PAGES if history_pages is None else history_pages
        system = system_for("koharu", guide=guide, glossary=glossary)
        messages = [{"role": "system", "content": system}]
        for previous in history[-limit:] if limit > 0 else []:
            messages.extend([
                {"role": "user", "content": json_object(previous.ja)},
                {"role": "assistant", "content": json_object(previous.vi)},
            ])
        messages.append({"role": "user", "content": json_object(source)})
        return messages

    if style == "lilyzono":
        limit = HISTORY_PAGES_LILYZONO if history_pages is None else history_pages
        src_keys = list(source.keys())
        b_keys = lilyzono_keys(len(src_keys))
        mapped_sfx = _map_key_refs(src_keys, b_keys, sfx_keys)
        mapped_panels = tuple(_map_key_refs(src_keys, b_keys, grp) for grp in panels)
        mapped_panels = tuple(grp for grp in mapped_panels if grp)
        system = system_for(
            "lilyzono",
            guide=guide,
            glossary=glossary,
            sfx_keys=mapped_sfx,
            panels=mapped_panels,
        )

        turns = []
        total_chars = 0
        candidates = history[-limit:] if limit > 0 else []
        for previous in reversed(candidates):
            prev_keys = lilyzono_keys(len(previous.ja))
            prev_in = json_object(remap_keys(previous.ja, prev_keys))
            prev_out = json_object(remap_keys(previous.vi, prev_keys))
            total_chars += len(prev_in) + len(prev_out)
            if total_chars > history_chars:
                break
            turns.insert(0, (prev_in, prev_out))

        messages = [{"role": "system", "content": system}]
        for prev_in, prev_out in turns:
            messages.append({"role": "user", "content": prev_in})
            messages.append({"role": "assistant", "content": prev_out})
        messages.append({"role": "user", "content": json_object(remap_keys(source, b_keys))})
        return messages

    raise ValueError(f"Unsupported prompt style: {style}")


def extract_json_text(raw):
    if not isinstance(raw, str):
        return ""
    stripped = raw.strip()
    match = FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def has_repetition_loop(text):
    if not isinstance(text, str) or not text.strip():
        return False
    if CHAR_REPEAT_RE.search(text) or NOSPACE_SYLLABLE_REPEAT_RE.search(text) or PHRASE_REPEAT_RE.search(text):
        return True
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", text, re.UNICODE)]
    if not words:
        return False
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 4 or (run >= 3 and words[i] != "ầm"):
                return True
        else:
            run = 1
    for size in range(3, 7):
        if len(words) < size * 2:
            continue
        for i in range(len(words) - size * 2 + 1):
            if words[i : i + size] == words[i + size : i + size * 2]:
                return True
    if len(words) >= 10 and (len(set(words)) / len(words)) < 0.42:
        return True
    return False


def parse_translation(raw, source):
    try:
        result = json.loads(raw, object_pairs_hook=unique_keys)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or result.keys() != source.keys():
        return None
    if any(not isinstance(text, str) or not text.strip() for text in result.values()):
        return None
    return {key: result[key] for key in source}


def validate_translation(
    raw,
    source,
    *,
    previous_source=None,
    previous_translation=None,
    glossary=None,
    allow_fences=True,
):
    errors = []
    warnings = []
    candidate_text = extract_json_text(raw) if allow_fences else (raw if isinstance(raw, str) else "")
    if allow_fences and isinstance(raw, str) and candidate_text != raw.strip():
        warnings.append("wrapped_in_markdown_fence")

    parsed = None
    try:
        loaded = json.loads(candidate_text, object_pairs_hook=unique_keys)
    except (TypeError, ValueError) as error:
        errors.append(f"invalid_json: {error}")
        loaded = None

    keys_exact = False
    if loaded is not None:
        if not isinstance(loaded, dict):
            errors.append("not_a_json_object")
        elif loaded.keys() != source.keys():
            missing = [k for k in source if k not in loaded]
            extra = [k for k in loaded if k not in source]
            errors.append(f"key_mismatch: missing={missing} extra={extra}")
        else:
            bad = [k for k, v in loaded.items() if not isinstance(v, str) or not v.strip()]
            if bad:
                errors.append(f"blank_or_nonstring_values: {bad}")
            else:
                keys_exact = True
                parsed = {key: " ".join(loaded[key].split()) for key in source}

    kana_free = True
    cjk_free = True
    repetition_free = True
    echo_free = True
    glossary_hits = 0
    glossary_total = 0

    if parsed is not None:
        for key, value in parsed.items():
            if KANA_RE.search(value):
                kana_free = False
                errors.append(f"kana_leakage: {key}")
            if CJK_HAN_RE.search(value):
                cjk_free = False
                errors.append(f"cjk_han_leakage: {key}")
            if has_repetition_loop(value):
                repetition_free = False
                errors.append(f"repetition_loop: {key}")

        if previous_source and previous_translation:
            echoed = sum(
                1
                for key in source
                if source[key] != previous_source.get(key)
                and parsed[key] == previous_translation.get(key)
            )
            if echoed >= 2 and 2 * echoed >= len(source):
                echo_free = False
                errors.append(f"echoed_previous_page: {echoed}/{len(source)}")

        if glossary:
            for ja_term, vi_term in glossary.items():
                matched_keys = [key for key, ja_line in source.items() if ja_term in ja_line]
                if not matched_keys:
                    continue
                glossary_total += len(matched_keys)
                target_cf = vi_term.casefold()
                for key in matched_keys:
                    if target_cf in parsed[key].casefold():
                        glossary_hits += 1
                    else:
                        warnings.append(f"glossary_miss: {key} ({ja_term} -> {vi_term})")

    return {
        "ok": parsed is not None and not errors,
        "parsed": parsed,
        "errors": errors,
        "warnings": warnings,
        "json_valid": loaded is not None,
        "keys_exact": keys_exact,
        "kana_free": kana_free,
        "cjk_free": cjk_free,
        "echo_free": echo_free,
        "repetition_free": repetition_free,
        "glossary_hits": glossary_hits,
        "glossary_total": glossary_total,
    }


if __name__ == "__main__":
    for name, split in zip(("train", "eval"), training_corpus(), strict=True):
        print(
            f"{name}: {len(split)} scenes, "
            f"{sum(len(scene.pages) for scene in split)} pages, "
            f"{sum(len(page.ja) for scene in split for page in scene.pages)} balloons"
        )
