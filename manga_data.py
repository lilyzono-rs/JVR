"""Page-level dialogue data, dual Koharu/Lilyzono prompts, and strict validators."""

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path
import random
import re
import zipfile


ROOT = Path(__file__).resolve().parent
BASE_MODEL = "tencent/Hy-MT3-7B"
BASE_REVISION = "769b1a2c00af445807aa1b623a43f21549b9feae"
BASE_MODEL_1_8B = "tencent/Hy-MT3-1.8B"
BASE_MODEL_3B = "Qwen/Qwen2.5-3B-Instruct"
BASE_MODEL_4B = "Qwen/Qwen3-4B-Instruct-2507"
BASE_MODEL_4B_GGUF = "unsloth/Qwen3-4B-Instruct-2507-GGUF"
SYSTEM = (
    "Translate the manga text in each message into Vietnamese. Each message is a page's "
    "texts as a JSON object, numbered in reading order: translate only the values, and "
    "never alter the structure or the keys. Output only the translated JSON, without any "
    "explanation. Use earlier pages for names, terms, tone, and forms of address. "
    "Keep the dialogue concise, preserve uncertainty, and never repeat words, syllables, or phrases in a loop."
)
SYSTEM_EN = (
    "Translate the English manga/comic text in each message into natural Vietnamese. Each message is a page's "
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
NEAR_REPEAT_CONNECTORS = {"của", "và", "là", "ở", "cho", "với", "trong", "đã", "đang"}
ENGLISH_FUNCTION_WORDS = {
    "the", "is", "are", "was", "were", "this", "that", "should", "would", "could",
    "seems", "inside", "active", "strong", "with", "from", "have", "has", "been",
    "will", "your", "they", "them", "their", "there", "here", "what", "where",
    "when", "which", "just", "like", "but", "and", "for", "into", "about",
}
JVR_ROMAJI_STRETCHED_RE = re.compile(
    r"^(?:ko[- ]?o+n|go[- ]?o+n|do[- ]?ki(?:[- ]?do[- ]?ki)?|ga[- ]?ta+n|sh+i+n|"
    r"ba[- ]?ki+|za[- ]?za+|pa[- ]?chi+n|bu[- ]?wa+|fu[- ]?wa+|gi[- ]?ra+|"
    r"zu[- ]?do+n|do[- ]?go+n|ba[- ]?ba+n|ki[- ]?ra+n|pi[- ]?ka+n|su[- ]?ta+n|"
    r"po[- ]?ko+n|go[- ]?go+|gyo+)$",
    re.IGNORECASE,
)
JVR_ROMAJI_DIALOGUE_LEAK_RE = re.compile(
    r"(?<!\w)(?:yaba|kuso|shimatta|chotto|matte)(?!\w)",
    re.IGNORECASE | re.UNICODE,
)
STRIP_SFX_EDGE_RE = re.compile(r"^[!！?？…・〜~。、\s]+|[!！?？…・〜~。、\s]+$")
KANA_ONLY_CHARS_RE = re.compile(r"^[\u3041-\u3096\u30a1-\u30faーッ!！?？…・〜~\s]+$")
VI_DIACRITICS_RE = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Page:
    ja: dict[str, str]
    vi: dict[str, str]
    sfx_keys: tuple[str, ...] = ()
    panels: tuple[tuple[str, ...], ...] = ()
    checks: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Scene:
    id: str
    pages: list[Page]
    guide: str = ""
    glossary: dict[str, str] = field(default_factory=dict)
    lang: str = "ja"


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


def aligned_page(ja, vi, *, sfx=None, panels=None, checks=None):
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

    if checks is not None and not isinstance(checks, dict):
        raise ValueError("checks must be a dict")

    return Page(
        dict(zip(keys, ja, strict=True)),
        dict(zip(keys, vi, strict=True)),
        sfx_keys=sfx_keys,
        panels=panel_groups,
        checks=dict(checks) if checks else {},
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
                lang = record.get("lang", "ja")
                if lang not in ("ja", "en"):
                    raise ValueError(f"Unsupported scene lang: {lang}")
                glossary = record.get("glossary", {})
                if not isinstance(glossary, dict) or any(
                    not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip()
                    for k, v in glossary.items()
                ):
                    raise ValueError("glossary must be a dict of non-empty strings")
                pages = []
                for item in record["pages"]:
                    src_lines = item.get("ja") if "ja" in item else (item.get("en") if "en" in item else item.get("src"))
                    pages.append(
                        aligned_page(
                            src_lines,
                            item["vi"],
                            sfx=item.get("sfx"),
                            panels=item.get("panels"),
                            checks=item.get("checks"),
                        )
                    )
                if not pages:
                    raise ValueError("Expected at least one page")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            scenes.append(Scene(scene_id, pages, guide=guide, glossary=glossary, lang=lang))
    if not scenes:
        raise ValueError(f"No scenes in {path}")
    return scenes


def source_key(lines):
    import unicodedata
    return tuple(' '.join(unicodedata.normalize('NFKC', line).casefold().split()) for line in lines)


def source_pages(scenes):
    return {source_key(page.ja.values()) for scene in scenes for page in scene.pages}


def passes_training_checks(result):
    return (result['ok'] and result['cue_hits'] == result['cue_total']
            and result['glossary_hits'] == result['glossary_total'])


def check_teacher_scenes(scenes, train, validation):
    """Reject duplicate sources and failed constraints before building SFT history."""
    check_corpus(train + scenes, validation)
    seen = source_pages(train + validation)
    for scene in scenes:
        previous = None
        for index, page in enumerate(scene.pages, 1):
            key = source_key(page.ja.values())
            if key in seen:
                raise ValueError(f'{scene.id}/{index}: duplicate source page')
            seen.add(key)
            result = validate_translation(
                json_object(page.vi), page.ja, glossary=scene.glossary, checks=page.checks,
                previous_source=previous.ja if previous else None,
                previous_translation=previous.vi if previous else None,
            )
            if not passes_training_checks(result):
                raise ValueError(f"{scene.id}/{index}: check cue, glossary or output: {result['errors']}")
            previous = page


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


def all_curated_corpus():
    train_candidates = [
        ROOT / "data/train.jsonl",
        ROOT / "data/train_extended.jsonl",
        ROOT / "data/train_vietnamese_mastery.jsonl",
        ROOT / "data/train_pronoun_complex.jsonl",
        ROOT / "data/train_jvr_v2_mastery.jsonl",
    ]
    eval_candidates = [
        ROOT / "data/eval.jsonl",
        ROOT / "data/eval_extended.jsonl",
    ]
    train_paths = [p for p in train_candidates if p.exists()]
    eval_paths = [p for p in eval_candidates if p.exists()]
    return read_corpus(train_paths, eval_paths)


def all_bilingual_corpus():
    """Load all curated JA->VI and EN->VI train and held-out eval scenes."""
    train_candidates = [
        ROOT / "data/train.jsonl",
        ROOT / "data/train_extended.jsonl",
        ROOT / "data/train_vietnamese_mastery.jsonl",
        ROOT / "data/train_pronoun_complex.jsonl",
        ROOT / "data/train_jvr_v2_mastery.jsonl",
        ROOT / "data/train_en_vi.jsonl",
    ]
    eval_candidates = [
        ROOT / "data/eval.jsonl",
        ROOT / "data/eval_extended.jsonl",
        ROOT / "data/eval_en_vi.jsonl",
    ]
    train_paths = [p for p in train_candidates if p.exists()]
    eval_paths = [p for p in eval_candidates if p.exists()]
    return read_corpus(train_paths, eval_paths)


def _map_key_refs(source_keys, target_keys, refs):
    mapping = dict(zip(source_keys, target_keys, strict=True))
    return tuple(mapping[key] for key in refs if key in mapping)


@lru_cache(maxsize=1)
def load_sfx_lexicon():
    path = ROOT / "data/sfx_lexicon.json"
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    exact = {}
    stripped = {}
    for entry in data.get("entries", []):
        ja = entry["ja"]
        exact[ja] = entry
        key = STRIP_SFX_EDGE_RE.sub("", ja).rstrip("ッ")
        if key not in stripped:
            stripped[key] = entry
    blacklist = set(data.get("romaji_blacklist", [])) | {
        "yaba", "kuso", "nani", "chotto", "matte", "shimatta", "uso"
    }
    return {"exact": exact, "stripped": stripped, "romaji_blacklist": blacklist}


def lookup_sfx_hints(source, sfx_keys=()):
    lex = load_sfx_lexicon()
    sfx_key_set = set(sfx_keys)
    hints = []
    seen = set()
    for key, raw_ja in source.items():
        ja = raw_ja.strip()
        if not ja:
            continue
        is_short_kana = len(ja) <= 10 and not CJK_HAN_RE.search(ja) and bool(KANA_ONLY_CHARS_RE.match(ja))
        if key not in sfx_key_set and not is_short_kana:
            continue
        stripped = STRIP_SFX_EDGE_RE.sub("", ja)
        stripped_no_stop = stripped.rstrip("ッ")
        entry = (
            lex["exact"].get(ja)
            or lex["exact"].get(stripped)
            or lex["stripped"].get(stripped_no_stop)
        )
        if not entry:
            continue
        hint_key = (key, entry["ja"])
        if hint_key in seen:
            continue
        seen.add(hint_key)
        hints.append(f"- {key} ({ja}) → {entry['vi']} ({entry['nuance']})")
        if len(hints) >= 12:
            break
    return hints


def system_for(
    style="koharu",
    *,
    lang="ja",
    guide="",
    glossary=None,
    sfx_keys=(),
    panels=(),
    sfx_hints=(),
    pronoun_lock=(),
    ja_cues=(),
):
    glossary = glossary or {}
    if style == "koharu":
        parts = [SYSTEM_EN if lang == "en" else SYSTEM]
        extra = []
        if glossary:
            extra.append("Glossary:\n" + "\n".join(f"- {k} -> {v}" for k, v in glossary.items()))
        if guide.strip():
            extra.append(guide.strip())
        if extra:
            parts.append("\n\n".join(extra))
        return "\n\n".join(parts)

    if style == "lilyzono":
        if lang == "en":
            lines = [
                "Translate English manga/comic dialogue, narration and sound effects into natural Vietnamese.",
                "Preserve meaning, tone, uncertainty and the numbered JSON keys. Use the reading order and earlier pages as context.",
                "Keep each balloon concise. Use the provided forms of address and names exactly.",
                "When the relationship is unclear, use neutral wording or omit the subject naturally. Never invent a speaker, gender or relationship.",
                'Keep Vietnamese pronouns and honorifics consistent within each panel and across connected pages; NEVER default to stiff "bạn/tôi" for family, siblings, lovers, or close friends when the relationship is clear.',
                "NEVER repeat the same word, syllable, or phrase in a loop; NEVER output identical translations for unrelated lines.",
            ]
        else:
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
                + "\n".join(f"{src_term} → {vi_term}" for src_term, vi_term in glossary.items())
            )
        if guide.strip():
            lines.append("[Hard Constraint] Names, terms and forms of address:\n" + guide.strip())
        return "\n".join(lines)

    if style == "jvr-v3":
        if lang == "en":
            lines = [
                "Bạn là dịch giả manga/comic Anh → Việt (Vietnamese). Chỉ dịch đúng phần thoại/từ tượng thanh tiếng Anh trong JSON hiện tại sang tiếng Việt tự nhiên, giữ nguyên khóa JSON.",
                "TUYỆT ĐỐI không để sót câu tiếng Anh, không chép hướng dẫn/tên mục vào lời thoại, không thêm lời giải thích.",
                'Giữ xưng hô nhất quán theo ngữ cảnh và khung truyện (anh/chị/em, tớ/cậu, tao/mày, con/bố/mẹ, cháu/ông/bà, cháu/chú/bác/cô/dì, em/con – thầy/cô/sư phụ, thần – bệ hạ/điện hạ, tại hạ – các hạ, ta – ngươi); KHÔNG dùng "bạn/tôi" gượng gạo với người thân/bạn bè.',
                "Dịch ngắn gọn đúng bóng thoại; KHÔNG lặp từ, lặp âm hoặc lặp câu; dịch từ tượng thanh tiếng Anh (BAM, CRASH, THUMP, SWOOSH, CREAK, BOOM) sang tiếng Việt (RẦM, BỐP, THÌNH THỊCH, VÚT, KÉT, ĐOÀNG).",
            ]
        else:
            lines = [
                "Bạn là dịch giả manga Nhật → Việt (Vietnamese). Chỉ dịch đúng phần thoại/từ tượng thanh tiếng Nhật trong JSON hiện tại sang tiếng Việt tự nhiên, giữ nguyên khóa JSON.",
                'TUYỆT ĐỐI không viết tiếng Anh, không chép hướng dẫn/tên mục vào lời thoại, không gắn đuôi -san/-kun/-chan/-sama vào bản dịch, và không phiên âm romaji như Yaba, Kuso, Doki, Ko-on, Shiin (dịch やばっ thành "Nguy rồi" / "Chết rồi").',
                'Giữ xưng hô nhất quán theo ngữ cảnh và khung truyện (anh/chị/em, tớ/cậu, tao/mày, con/bố/mẹ, cháu/ông/bà, cháu/chú/bác/cô/dì, em/con – thầy/cô/sư phụ, thần – bệ hạ/điện hạ, tại hạ – các hạ, ta – ngươi); KHÔNG dùng "bạn" gượng gạo với người thân/bạn bè, đổi そっち/こっち thành ngôi nhân vật thay cho "bên đó".',
                "Dịch ngắn gọn đúng bóng thoại; KHÔNG lặp từ, lặp âm hoặc lặp câu; dịch từ tượng thanh sang tiếng Việt (ĐOÀNG, RẦM, CẠCH, KÉT, THÌNH THỊCH, RÀO RÀO, XOẸT, VÚT, BỐP, LỘP CỘP, XÀO XẠC).",
            ]
        if len(panels) >= 2:
            panel_desc = "; ".join(
                f"Panel {idx}: {', '.join(group)}" for idx, group in enumerate(panels, start=1)
            )
            lines.append(f"Panel grouping (reading order): {panel_desc}")
        if sfx_keys:
            lines.append(
                f"Khóa hiệu ứng âm thanh / chữ nền (SFX): {', '.join(sfx_keys)}. "
                "Dịch thành tiếng động/chữ nền tiếng Việt ngắn gọn."
            )
        if sfx_hints and lang == "ja":
            lines.append("[JVR SFX Lexicon Hints]\n" + "\n".join(sfx_hints))
        lines.append("Chỉ trả về DUY NHẤT một JSON object hợp lệ khớp đúng tất cả khóa đầu vào, không lời giải thích hay markdown.")
        if pronoun_lock:
            lines.append(
                "[Active Pronoun Lock]\nGiữ đúng cặp xưng hô từ các trang trước:\n"
                + "\n".join(f"- {pair}" for pair in pronoun_lock)
            )
        if ja_cues and lang == "ja":
            lines.append("[Japanese Pronoun & Address Cues]\n" + "\n".join(ja_cues))
        if glossary:
            lines.append(
                "[Chapter recurring terms]\n"
                + "\n".join(f"{src_term} → {vi_term}" for src_term, vi_term in glossary.items())
            )
        if guide.strip():
            lines.append("[Ràng buộc xưng hô & thuật ngữ]:\n" + guide.strip())
        return "\n".join(lines)

    raise ValueError(f"Unsupported prompt style: {style}")


def prompt_for(
    source,
    history,
    *,
    style="koharu",
    lang="ja",
    guide="",
    glossary=None,
    sfx_keys=(),
    panels=(),
    history_pages=None,
    history_chars=HISTORY_CHARS_LILYZONO,
    lock_pronouns=True,
):
    if style == "koharu":
        limit = HISTORY_PAGES if history_pages is None else history_pages
        system = system_for("koharu", lang=lang, guide=guide, glossary=glossary)
        messages = [{"role": "system", "content": system}]
        for previous in history[-limit:] if limit > 0 else []:
            messages.extend([
                {"role": "user", "content": json_object(previous.ja)},
                {"role": "assistant", "content": json_object(previous.vi)},
            ])
        messages.append({"role": "user", "content": json_object(source)})
        return messages

    if style in ("lilyzono", "jvr-v3"):
        limit = HISTORY_PAGES_LILYZONO if history_pages is None else history_pages
        src_keys = list(source.keys())
        b_keys = lilyzono_keys(len(src_keys))
        mapped_source = remap_keys(source, b_keys)
        mapped_sfx = _map_key_refs(src_keys, b_keys, sfx_keys)
        mapped_panels = tuple(_map_key_refs(src_keys, b_keys, grp) for grp in panels)
        mapped_panels = tuple(grp for grp in mapped_panels if grp)
        if style == "jvr-v3":
            sfx_hints = lookup_sfx_hints(mapped_source, mapped_sfx) if lang == "ja" else ()
            pronoun_lock = (
                summarize_jvr_v3_pronoun_lock([list(p.vi.values()) for p in history])
                if lock_pronouns and history
                else ()
            )
            ja_cues = (
                format_jvr_v3_ja_cues(list(mapped_source.values()))
                if lock_pronouns and lang == "ja"
                else ()
            )
            system = system_for(
                "jvr-v3",
                lang=lang,
                guide=guide,
                glossary=glossary,
                sfx_keys=mapped_sfx,
                panels=mapped_panels,
                sfx_hints=sfx_hints,
                pronoun_lock=pronoun_lock,
                ja_cues=ja_cues,
            )
        else:
            system = system_for(
                "lilyzono",
                lang=lang,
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
        messages.append({"role": "user", "content": json_object(mapped_source)})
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
    for i in range(len(words) - 4):
        if (
            words[i + 2] in NEAR_REPEAT_CONNECTORS
            and words[i] == words[i + 3]
            and words[i + 1] == words[i + 4]
        ):
            return True
    for size in range(3, 7):
        if len(words) < size * 2:
            continue
        for i in range(len(words) - size * 2 + 1):
            if words[i : i + size] == words[i + size : i + size * 2]:
                return True
    if len(words) >= 10 and (len(set(words)) / len(words)) < 0.42:
        return True
    return False


def has_english_leak(text):
    if not isinstance(text, str) or not text.strip():
        return False
    cleaned = " ".join(text.split()).strip()
    words = [w.lower() for w in re.findall(r"[^\W\d_]+", cleaned, re.UNICODE)]
    if len(words) < 4:
        return False
    if all(ord(ch) < 128 for ch in cleaned) and cleaned != cleaned.upper():
        return True
    en_hits = sum(1 for w in words if w in ENGLISH_FUNCTION_WORDS)
    return en_hits >= 2


def has_romaji_leak(text):
    if not isinstance(text, str) or not text.strip():
        return False
    if JVR_ROMAJI_DIALOGUE_LEAK_RE.search(text):
        return True
    normalized = text.strip().lower().strip("!?…~. ")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"-+", "-", normalized)
    if not normalized:
        return False
    lex = load_sfx_lexicon()
    return normalized in lex["romaji_blacklist"] or bool(JVR_ROMAJI_STRETCHED_RE.match(normalized))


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
    checks=None,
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
    english_free = True
    romaji_free = True
    echo_free = True
    glossary_hits = 0
    # The source defines the denominator. A missing page fails even negative cues.
    glossary_matches = [
        (key, term, target)
        for term, target in (glossary or {}).items()
        for key, text in source.items() if term in text
    ]
    glossary_total = len(glossary_matches)
    cue_hits = 0
    required = [group for group in (checks or {}).get("must_contain_any", ()) if group]
    forbidden_terms = (checks or {}).get("must_not_contain", ())
    cue_total = len(required) + len(forbidden_terms)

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
            if has_english_leak(value):
                english_free = False
                errors.append(f"english_leakage: {key}")
            if has_romaji_leak(value):
                romaji_free = False
                errors.append(f"romaji_leakage: {key}")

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

        for key, term, target in glossary_matches:
            if target.casefold() in parsed[key].casefold():
                glossary_hits += 1
            else:
                warnings.append(f"glossary_miss: {key} ({term} -> {target})")

        joined = "\n".join(parsed.values()).casefold()
        cue_hits = sum(any(term.casefold() in joined for term in group) for group in required)
        cue_hits += sum(term.casefold() not in joined for term in forbidden_terms)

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
        "english_free": english_free,
        "romaji_free": romaji_free,
        "glossary_hits": glossary_hits,
        "glossary_total": glossary_total,
        "cue_hits": cue_hits,
        "cue_total": cue_total,
    }


_JA_CUE_HINTS = (
    (("お姉ちゃん", "姉さん", "姉貴", "お姉様"), 'Gọi "chị – em" với người chị (お姉ちゃん/姉さん)'),
    (("お兄ちゃん", "兄さん", "兄ちゃん", "兄貴", "お兄様"), 'Gọi "anh – em" với người anh (お兄ちゃん/兄さん)'),
    (("お義兄さん", "お義姉さん"), 'Anh/chị dâu rể (お義兄さん/お義姉さん): xưng "em – anh rể / chị dâu"'),
    (("先輩",), 'Tiền bối (先輩): xưng hô "anh / chị – em"'),
    (("先生", "師匠"), 'Thầy/cô/sư phụ (先生/師匠): xưng "em / trò / con – thầy / cô / sư phụ"'),
    (("お母さん", "母さん", "ママ", "お父さん", "父さん", "パパ"), 'Gia đình: xưng "con – mẹ / bố"'),
    (("おじいちゃん", "おばあちゃん"), 'Ông bà: xưng "cháu – ông / bà"'),
    (("おじさん", "おばさん"), 'Cô chú bác: xưng "cháu – chú / bác / cô"'),
    (("お嬢様", "若様", "旦那様"), 'Chủ – tớ/quý tộc (お嬢様/若様/旦那様): "tiểu thư / thiếu gia / lão gia – tôi / thần"'),
    (("陛下", "殿下", "姫様", "様"), 'Tôn kính/quý tộc (陛下/殿下/様): "thần / tôi – bệ hạ / điện hạ / công chúa / ngài"'),
    (("お前", "てめえ", "貴様"), 'Sắc thái suồng sã/gay gắt (お前/てめえ/貴様): dùng "tao – mày" hoặc "ta – ngươi", tránh "bạn"'),
    (("あいつ", "こいつ", "そいつ"), 'Ngôi 3 thân mật/suồng sã (あいつ/こいつ): dịch theo vai vế người nói ("cậu ấy / hắn / thằng đó / nhỏ đó"), tránh dịch cứng "anh ta / cô ta"'),
    (("俺",), 'Ngôi 1 nam thân mật/suồng sã (俺): "tớ", "tao", "anh" hoặc "tôi" tùy quan hệ'),
    (("僕",), 'Ngôi 1 nam nhẹ nhàng/lịch sự (僕): "tớ", "mình", "em" hoặc "tôi"'),
    (("わし", "拙者", "余", "朕"), 'Ngôi 1 cổ phong/trưởng bối (わし/拙者/朕): "ta", "lão phu", "tại hạ", "trẫm"'),
    (("そっち", "こっち"), 'Từ chỉ hướng そっち/こっち: đổi thành ngôi nhân vật ("cậu / em / anh / tớ"), KHÔNG dịch cứng "bên đó / bên này"'),
)

_REGISTER_LABELS = {
    "to-cau": "tớ/mình – cậu",
    "tao-may": "tao – mày",
    "anh-em": "anh – em",
    "chi-em": "chị – em",
    "con-cha-me": "con – bố/mẹ",
    "chau-ong-ba": "cháu – ông/bà",
    "chau-chu-bac-co": "cháu – chú/bác/cô/dì",
    "toi-cau": "tôi – cậu",
    "toi-anh-chi": "tôi – anh/chị/cô/ông/ngài",
    "ta-nguoi": "ta – ngươi/mi",
    "than-be-ha": "thần/trẫm – bệ hạ/điện hạ",
    "tai-ha-cac-ha": "tại hạ/lão phu – các hạ/tiểu tử",
    "thay-co-tro": "em/trò/con – thầy/cô/sư phụ",
}


def _vi_words(text):
    return [w.lower() for w in re.findall(r"[^\W\d_]+", text, re.UNICODE)]


def _classify_page_registers(lines):
    words = []
    for line in lines:
        words.extend(_vi_words(line))
    word_set = set(words)
    bigrams = set(zip(words, words[1:]))
    found = []
    if bigrams & {("bệ", "hạ"), ("điện", "hạ"), ("hạ", "thần"), ("vi", "thần"), ("thần", "thiếp"), ("hoàng", "thượng")} or word_set & {"trẫm", "khanh", "thần"}:
        found.append("than-be-ha")
    if bigrams & {("tại", "hạ"), ("các", "hạ"), ("lão", "phu"), ("tiền", "bối"), ("tiểu", "tử"), ("tiểu", "thư"), ("thiếu", "gia")} or word_set & {"huynh", "đệ", "muội"}:
        found.append("tai-ha-cac-ha")
    if word_set & {"tao", "mày", "đéo"} or ("bố", "mày") in bigrams:
        found.append("tao-may")
    if word_set & {"ngươi", "mi"} or ("ta" in word_set and ("chúng", "ta") not in bigrams):
        found.append("ta-nguoi")
    if (word_set & {"tớ", "cậu"}) and "tôi" not in word_set and "tao" not in word_set:
        found.append("to-cau")
    elif "mình" in word_set and "cậu" in word_set:
        found.append("to-cau")
    if "tôi" in word_set and "cậu" in word_set:
        found.append("toi-cau")
    if word_set & {"thầy", "trò"} or bigrams & {("sư", "phụ"), ("cô", "giáo"), ("thầy", "giáo")}:
        found.append("thay-co-tro")
    if "cháu" in word_set and (word_set & {"ông", "bà"}):
        found.append("chau-ong-ba")
    elif "cháu" in word_set and (word_set & {"chú", "bác", "cô", "dì"}):
        found.append("chau-chu-bac-co")
    elif (word_set & {"ông", "bà"}) and bigrams & {("bà", "ơi"), ("ông", "ơi")}:
        found.append("chau-ong-ba")
    if "con" in word_set and (word_set & {"mẹ", "bố", "cha", "ba", "má"}):
        found.append("con-cha-me")
    elif bigrams & {("mẹ", "ơi"), ("bố", "ơi"), ("cha", "ơi")}:
        found.append("con-cha-me")
    if "chị" in word_set and ("em" in word_set or ("tôi" not in word_set and "anh" not in word_set)):
        found.append("chi-em")
    if ("anh" in word_set and "em" in word_set) or ((bigrams & {("anh", "ơi"), ("em", "ơi")}) and "tôi" not in word_set):
        found.append("anh-em")
    if "tôi" in word_set and (word_set & {"anh", "chị", "cô", "ông", "ngài", "bạn"}):
        found.append("toi-anh-chi")
    return found


_JVR_V3_JA_CUE_HINTS = (
    (("お姉ちゃん", "姉さん", "姉貴", "お姉様"), 'Chị ruột (お姉ちゃん/姉さん): xưng nhất quán "chị – em" (KHÔNG dùng "tớ" hay "tôi")'),
    (("お兄ちゃん", "兄さん", "兄ちゃん", "兄貴", "お兄様"), 'Anh ruột (お兄ちゃん/兄さん): xưng nhất quán "anh – em" (KHÔNG dùng "tớ" hay "tôi")'),
    (("お義兄さん", "お義姉さん"), 'Anh/chị dâu rể (お義兄さん/お義姉さん): xưng "em – anh rể / chị dâu"'),
    (("先輩",), 'Đàn anh/đàn chị (先輩): gọi tự nhiên "anh / chị" (xưng "em"), KHÔNG dịch cứng "Tiền bối"'),
    (("師匠",), 'Sư phụ (師匠): PHẢI gọi "sư phụ", đệ tử xưng "con / trò – sư phụ", KHÔNG đổi thành "thầy"'),
    (("先生",), 'Thầy/cô giáo (先生): xưng "em / con – thầy / cô"'),
    (("お母さん", "母さん", "ママ", "お父さん", "父さん", "パパ"), 'Gia đình: xưng "con – mẹ / bố", tránh "tôi"'),
    (("おじいちゃん", "おばあちゃん"), 'Ông bà: xưng "cháu – ông / bà", KHÔNG dùng "tôi"'),
    (("おじさん", "おばさん"), 'Cô/dì/chú/bác (おじさん/おばさん): gọi "dì / cô / chú / bác", tự xưng "cháu", KHÔNG dùng "tôi"'),
    (("陛下",), 'Hoàng đế/Quốc vương (陛下): PHẢI gọi "bệ hạ", bề tôi tự xưng "thần", đáp lệnh "Tuân chỉ!"'),
    (("殿下",), 'Hoàng tử/Công chúa (殿下): PHẢI gọi "điện hạ", tự xưng "thần"'),
    (("お嬢様", "若様", "旦那様"), 'Chủ – tớ/quý tộc (お嬢様/若様/旦那様): "tiểu thư / thiếu gia / lão gia – tôi / thần"'),
    (("姫様", "様"), 'Tôn kính/quý tộc (様): "tôi / thần – tiểu thư / ngài / công chúa"'),
    (("お前", "てめえ", "貴様"), 'Giọng cộc cằn/đối đầu (お前/てめえ/貴様): dùng "tao – mày" hoặc "ta – ngươi", tránh "bạn / cậu"'),
    (("あいつ", "こいつ", "そいつ"), 'Ngôi 3 thân mật/suồng sã (あいつ/こいつ): dịch theo vai vế người nói ("cậu ấy / hắn / thằng đó / nhỏ đó"), tránh dịch cứng "anh ta / cô ta"'),
    (("俺",), 'Ngôi 1 nam thân mật/suồng sã (俺): "tớ", "tao", "anh" hoặc "tôi" tùy quan hệ'),
    (("僕",), 'Ngôi 1 nam nhẹ nhàng/lịch sự (僕): "tớ", "mình", "em" hoặc "tôi"'),
    (("わし", "拙者", "余", "朕"), 'Ngôi 1 cổ phong/trưởng bối (わし/拙者/朕): "ta", "lão phu", "tại hạ", "trẫm"'),
    (("そっち", "こっち"), 'そっち/こっち: đổi sang đại từ người đối diện ("chị / em / anh / cậu / cháu"), TUYỆT ĐỐI KHÔNG dịch "bên đó / bên này"'),
)


def summarize_pronoun_lock(prev_vi_pages):
    """Build [Active Pronoun Lock] hint matching Rust summarize_pronoun_lock."""
    recent = list(prev_vi_pages[-6:])
    counts = {}
    for idx, page in enumerate(recent):
        weight = 2 if idx + 2 >= len(recent) else 1
        for reg in _classify_page_registers(page):
            counts[reg] = counts.get(reg, 0) + weight
    if not counts:
        return None
    best = max(counts, key=lambda reg: (counts[reg], 1 if reg != "toi-anh-chi" else 0))
    return f"[Active Pronoun Lock] Keep established Vietnamese register from earlier pages: {_REGISTER_LABELS[best]}"


def summarize_jvr_v3_pronoun_lock(prev_vi_pages):
    """Return top Vietnamese register labels for Lilyzono JVR v3 runtime lock."""
    recent = list(prev_vi_pages[-6:])
    counts = {}
    for idx, page in enumerate(recent):
        weight = 2 if idx + 2 >= len(recent) else 1
        for reg in _classify_page_registers(page):
            counts[reg] = counts.get(reg, 0) + weight
    if not counts:
        return []
    ranked = sorted(counts, key=lambda reg: (counts[reg], 1 if reg != "toi-anh-chi" else 0), reverse=True)
    return [_REGISTER_LABELS[reg] for reg in ranked[:4]]


def format_ja_pronoun_cues(ja_lines):
    """Build [Japanese Pronoun & Address Cues] matching Rust format_ja_pronoun_cues."""
    hints = []
    for needles, desc in _JA_CUE_HINTS:
        if any(needle in line for needle in needles for line in ja_lines):
            hints.append(f"- {desc}")
            if len(hints) >= 8:
                break
    if not hints:
        return None
    return "[Japanese Pronoun & Address Cues]\n" + "\n".join(hints)


def format_jvr_v3_ja_cues(ja_lines):
    """Build bullet list matching Lilyzono JVR v3 detectJvrJaPronounCues."""
    hints = []
    for needles, desc in _JVR_V3_JA_CUE_HINTS:
        if any(needle in line for needle in needles for line in ja_lines):
            hints.append(f"- {desc}")
            if len(hints) >= 8:
                break
    return hints


def repair_vi_translation(text, ja=""):
    """Clean punctuation & collapse accidental decoder repetition loops."""
    if not isinstance(text, str):
        return ""
    s = " ".join(text.split()).strip()
    if len(s) >= 2 and s.startswith('"') and s.endswith('"') and '"' not in s[1:-1]:
        s = s[1:-1].strip()
    if not s:
        return ""
    s = re.sub(r"\.{4,}", "…", s)
    s = re.sub(r"!{4,}", "!!", s)
    s = re.sub(r"\?{4,}", "??", s)
    s = re.sub(r"([^\W\d_])\1{5,}", lambda m: m.group(0)[:3], s, flags=re.UNICODE)
    ja_has_laugh = any(p in ja for p in ("ハハ", "フフ", "ホホ", "アハ", "クス", "はは", "ふふ", "わは", "あは", "くす", "へへ", "笑"))
    if not ja_has_laugh:
        s = NOSPACE_SYLLABLE_REPEAT_RE.sub(r"\1", s)
    return " ".join(s.split()).strip()


def _replace_whole_ci(text, pattern, repl):
    regex = re.compile(rf"(?<!\w){re.escape(pattern)}(?!\w)", re.IGNORECASE | re.UNICODE)

    def _sub(match):
        tok = match.group(0)
        return repl.capitalize() if tok and tok[0].isupper() else repl

    return regex.sub(_sub, text)


def synthesize_dpo_pairs(scenes, *, style="mixed", lock_pronouns=True, seed=4126):
    """Generate anti-repetition & anti-pronoun-drift DPO pairs cleanly in Python."""
    if style == "all":
        styles = ("koharu", "lilyzono", "jvr-v3")
    elif style == "mixed":
        styles = ("koharu", "lilyzono")
    else:
        styles = (style,)
    rng = random.Random(seed)
    pairs = []

    for scene_idx, scene in enumerate(scenes):
        for page_idx, page in enumerate(scene.pages):
            prev_vi = [list(p.vi.values()) for p in scene.pages[:page_idx]]
            ja_lines = list(page.ja.values())
            vi_items = list(page.vi.items())

            drift = None
            for idx, ja in enumerate(ja_lines):
                if "そっち" in ja or "こっち" in ja:
                    d_items = [list(item) for item in vi_items]
                    orig = d_items[idx][1]
                    mut = _replace_whole_ci(orig, "em", "bên đó")
                    mut = _replace_whole_ci(mut, "cậu", "bên đó")
                    if mut == orig:
                        mut = f"Bên đó sao rồi, {orig}"
                    d_items[idx][1] = mut
                    drift = ("drift", dict(d_items))
                    break
            if drift is None and prev_vi and _classify_page_registers(list(page.vi.values())):
                d_items = [list(item) for item in vi_items]
                changed = False
                for idx, (_, val) in enumerate(d_items):
                    if list(page.ja.keys())[idx] in page.sfx_keys:
                        continue
                    nxt = val
                    for pat in ("tớ", "mình", "em", "con", "cháu", "tao", "thần", "tại hạ"):
                        nxt = _replace_whole_ci(nxt, pat, "tôi")
                    for pat in ("cậu", "mày", "ngươi", "bệ hạ", "các hạ", "sư phụ", "chị", "anh"):
                        nxt = _replace_whole_ci(nxt, pat, "bạn")
                    if nxt != val:
                        d_items[idx][1] = nxt
                        changed = True
                if changed:
                    drift = ("drift", dict(d_items))

            repeat = None
            non_sfx = [
                (idx, val) for idx, (k, val) in enumerate(vi_items)
                if k not in page.sfx_keys and len(val.split()) >= 2
            ]
            if non_sfx:
                t_idx, t_val = max(non_sfx, key=lambda x: len(x[1]))
                r_items = [list(item) for item in vi_items]
                variant = (scene_idx + page_idx) % 4
                words_in_val = re.findall(r"[^\W\d_]+", t_val, re.UNICODE)
                if variant == 0:
                    stutter = words_in_val[0].lower() if words_in_val else "không"
                    r_items[t_idx][1] = f"{stutter.capitalize()}, {stutter}, {stutter} {t_val}"
                elif variant == 1:
                    core = t_val.rstrip(".!?… ").strip()
                    r_items[t_idx][1] = f"{core}, {core.lower()}, {t_val}"
                elif variant == 2:
                    r_items[t_idx][1] = f"{t_val} tôitôitôitôi"
                else:
                    bridge_pair = " ".join(words_in_val[:2]).lower() if len(words_in_val) >= 2 else "hôm nay"
                    core = t_val.rstrip(".!?… ").strip()
                    r_items[t_idx][1] = f"{core} {bridge_pair} của {bridge_pair}!"
                repeat = ("repeat", dict(r_items))

            sfx_bad = None
            if page.sfx_keys:
                s_items = [list(item) for item in vi_items]
                target_k = page.sfx_keys[0]
                for idx, (k, _) in enumerate(s_items):
                    if k == target_k:
                        bad_sfx_choices = (
                            ("BAM!", "CRASH!", "THUMP-THUMP", "SWOOSH")
                            if scene.lang == "en"
                            else ("Doki-doki", "Ko-on", "Shiin", "Gatan")
                        )
                        s_items[idx][1] = bad_sfx_choices[(scene_idx + page_idx) % 4]
                        sfx_bad = ("sfx", dict(s_items))
                        break

            leak_bad = None
            if non_sfx:
                l_idx, l_val = non_sfx[0]
                l_ja = ja_lines[l_idx]
                l_items = [list(item) for item in vi_items]
                if scene.lang == "en":
                    leak_mode = (scene_idx + page_idx) % 3
                    if leak_mode == 0 and len(l_ja.split()) >= 4:
                        l_items[l_idx][1] = l_ja
                    elif leak_mode == 1:
                        l_items[l_idx][1] = "This should be active inside the scene right now."
                    else:
                        l_items[l_idx][1] = f"Seriously, what is happening, {l_val}"
                    leak_bad = ("leak", dict(l_items))
                elif "先輩" in l_ja:
                    mut = _replace_whole_ci(l_val, "anh", "tiền bối")
                    mut = _replace_whole_ci(mut, "chị", "tiền bối")
                    if mut != l_val:
                        l_items[l_idx][1] = mut
                        leak_bad = ("leak", dict(l_items))
                elif "師匠" in l_ja:
                    mut = _replace_whole_ci(l_val, "sư phụ", "thầy")
                    if mut != l_val:
                        l_items[l_idx][1] = mut
                        leak_bad = ("leak", dict(l_items))
                elif (scene_idx + page_idx) % 4 == 0:
                    leak_mode = (scene_idx + page_idx) % 3
                    if leak_mode == 0:
                        l_items[l_idx][1] = f"Yaba, {l_val}"
                    elif leak_mode == 1:
                        l_items[l_idx][1] = "This should be active inside the scene right now."
                    else:
                        first_tok = re.findall(r"[^\W\d_]+", l_val, re.UNICODE)
                        stem = first_tok[0] if first_tok else "Này"
                        l_items[l_idx][1] = f"{stem}-san, {l_val}"
                    leak_bad = ("leak", dict(l_items))

            for current_style in styles:
                msgs = prompt_for(
                    page.ja,
                    scene.pages[:page_idx],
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
                            msgs[0]["content"] += "\n\n" + lock_hint
                    if scene.lang == "ja":
                        cues = format_ja_pronoun_cues(ja_lines)
                        if cues:
                            msgs[0]["content"] += "\n\n" + cues

                b_keys = lilyzono_keys(len(page.vi)) if current_style in ("lilyzono", "jvr-v3") else None
                chosen_obj = remap_keys(page.vi, b_keys) if b_keys else page.vi
                chosen_str = json_object(chosen_obj)

                for cand in (drift, repeat, sfx_bad, leak_bad):
                    if cand is None:
                        continue
                    kind, rej_dict = cand
                    rej_obj = remap_keys(rej_dict, b_keys) if b_keys else rej_dict
                    rej_str = json_object(rej_obj)
                    if rej_str == chosen_str:
                        continue
                    pairs.append({
                        "id": f"{scene.id}-p{page_idx + 1}-{current_style}-{kind}",
                        "style": current_style,
                        "prompt": msgs,
                        "chosen": chosen_str,
                        "rejected": rej_str,
                    })

    rng.shuffle(pairs)
    return pairs


def build_sft_jsonl(
    scenes,
    output_jsonl,
    *,
    style="all",
    lock_pronouns=True,
    rotate_styles=False,
    seed=4126,
):
    """Export unified bilingual ChatML SFT JSONL turns across Koharu/Lilyzono/JVR-v3."""
    if style == "all":
        styles = ("koharu", "lilyzono", "jvr-v3")
    elif style == "mixed":
        styles = ("koharu", "lilyzono")
    else:
        styles = (style,)

    rows = []
    by_lang = {}
    by_style = {}
    turn_idx = 0

    for scene in scenes:
        for page_idx, page in enumerate(scene.pages):
            prev_vi = [list(p.vi.values()) for p in scene.pages[:page_idx]]
            src_lines = list(page.ja.values())
            chosen_styles = (styles[turn_idx % len(styles)],) if rotate_styles else styles
            turn_idx += 1
            for current_style in chosen_styles:
                msgs = prompt_for(
                    page.ja,
                    scene.pages[:page_idx],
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
                            msgs[0]["content"] += "\n\n" + lock_hint
                    if scene.lang == "ja":
                        cues = format_ja_pronoun_cues(src_lines)
                        if cues:
                            msgs[0]["content"] += "\n\n" + cues
                target_vi = (
                    remap_keys(page.vi, lilyzono_keys(len(page.vi)))
                    if current_style in ("lilyzono", "jvr-v3")
                    else page.vi
                )
                rows.append({
                    "id": f"{scene.id}-p{page_idx + 1}-{current_style}",
                    "lang": scene.lang,
                    "style": current_style,
                    "messages": msgs + [{"role": "assistant", "content": json_object(target_vi)}],
                })
                by_lang[scene.lang] = by_lang.get(scene.lang, 0) + 1
                by_style[current_style] = by_style.get(current_style, 0) + 1

    if seed is not None:
        random.Random(seed).shuffle(rows)

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    return {
        "turns": len(rows),
        "by_lang": by_lang,
        "by_style": by_style,
        "output": str(out_path),
    }


def _clean_opus_line(raw):
    trimmed = raw.strip()
    if (
        not trimmed
        or "♪" in trimmed
        or "♫" in trimmed
        or (trimmed.startswith("[") and trimmed.endswith("]"))
        or (trimmed.startswith("(") and trimmed.endswith(")"))
    ):
        return ""
    text = re.sub(r"<[^>]+>", "", trimmed).strip()
    if text.startswith("- "):
        text = text[2:].lstrip()
    return " ".join(text.split())


def _is_clean_opus_pair(ja, vi):
    if not (2 <= len(ja) <= 90 and 2 <= len(vi) <= 140):
        return False
    lower_all = f"{ja} {vi}".lower()
    if "http://" in lower_all or "https://" in lower_all or "opensubtitles" in lower_all:
        return False
    if not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", ja):
        return False
    if KANA_RE.search(vi) or CJK_HAN_RE.search(vi):
        return False
    if not re.search(r"[^\W\d_]", vi, re.UNICODE):
        return False
    if len(vi) >= 12 and not VI_DIACRITICS_RE.search(vi):
        return False
    if has_repetition_loop(vi) or has_english_leak(vi) or has_romaji_leak(vi):
        return False
    return True


def _is_clean_opus_en_pair(en, vi):
    if not (2 <= len(en) <= 120 and 2 <= len(vi) <= 140):
        return False
    if en.casefold() == vi.casefold():
        return False
    lower_all = f"{en} {vi}".lower()
    if "http://" in lower_all or "https://" in lower_all or "opensubtitles" in lower_all or "subtitles by" in lower_all:
        return False
    if KANA_RE.search(en) or CJK_HAN_RE.search(en):
        return False
    if sum(1 for ch in en if "a" <= ch.lower() <= "z") < 2:
        return False
    if KANA_RE.search(vi) or CJK_HAN_RE.search(vi):
        return False
    if not re.search(r"[^\W\d_]", vi, re.UNICODE):
        return False
    if len(vi) >= 12 and not VI_DIACRITICS_RE.search(vi):
        return False
    if has_repetition_loop(vi) or has_english_leak(vi) or has_romaji_leak(vi):
        return False
    return True


def mine_opus_moses_zip(
    zip_path,
    output_jsonl,
    *,
    src_lang="ja",
    prefix="opus-sub24",
    bubbles_per_page=3,
    pages_per_scene=2,
    max_scenes=400,
    max_per_register=45,
    existing_pages=None,
    seed=4126,
):
    """Stream OPUS Moses (*.ja|*.en/*.vi) zip, balance registers, dedup against eval/train, and write JSONL."""
    if src_lang not in ("ja", "en"):
        raise ValueError(f"Unsupported OPUS source language: {src_lang}")
    existing = set(existing_pages or ())
    pair_cap = max(1, max_per_register) * max(1, bubbles_per_page) * max(1, pages_per_scene)
    buckets = {}
    pair_checker = _is_clean_opus_pair if src_lang == "ja" else _is_clean_opus_en_pair
    page_field = "ja" if src_lang == "ja" else "en"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        src_name = next((n for n in names if n.endswith(f".{src_lang}")), None)
        vi_name = next((n for n in names if n.endswith(".vi")), None)
        if not src_name or not vi_name:
            raise ValueError(f"Moses zip missing .{src_lang}/.vi entries: {zip_path}")
        with zf.open(src_name, "r") as fs, zf.open(vi_name, "r") as fv:
            for raw_s, raw_v in zip(fs, fv):
                src = _clean_opus_line(raw_s.decode("utf-8", errors="ignore"))
                vi = _clean_opus_line(raw_v.decode("utf-8", errors="ignore"))
                if not pair_checker(src, vi):
                    continue
                regs = _classify_page_registers([vi])
                reg = next((r for r in regs if r != "toi-anh-chi"), regs[0]) if regs else "neutral"
                bucket = buckets.setdefault(reg, [])
                if len(bucket) < pair_cap:
                    bucket.append((src, vi))
                if len(buckets) >= 10 and all(len(b) >= pair_cap for b in buckets.values()):
                    break

    rng = random.Random(seed)
    per_reg_scenes = {}
    for reg, pairs_list in buckets.items():
        rng.shuffle(pairs_list)
        pages = []
        for idx in range(0, len(pairs_list) - bubbles_per_page + 1, bubbles_per_page):
            chunk = pairs_list[idx : idx + bubbles_per_page]
            src_lines = [p[0] for p in chunk]
            vi_lines = [p[1] for p in chunk]
            key = tuple(src_lines)
            if key in existing:
                continue
            existing.add(key)
            pages.append({page_field: src_lines, "vi": vi_lines})
        reg_scenes = []
        guide = f"Giữ nhất quán xưng hô {_REGISTER_LABELS[reg]}." if reg in _REGISTER_LABELS else ""
        for idx in range(0, len(pages), pages_per_scene):
            page_chunk = pages[idx : idx + pages_per_scene]
            if not page_chunk:
                continue
            reg_scenes.append({
                "id": f"{prefix}-{reg}-{len(reg_scenes) + 1:04d}",
                **({"lang": "en"} if src_lang == "en" else {}),
                **({"guide": guide} if guide else {}),
                "pages": page_chunk,
            })
            if len(reg_scenes) >= max_per_register:
                break
        if reg_scenes:
            per_reg_scenes[reg] = reg_scenes

    selected = []
    reg_counts = {}
    reg_keys = sorted(per_reg_scenes)
    depth = 0
    while len(selected) < max_scenes:
        added_any = False
        for reg in reg_keys:
            if len(selected) >= max_scenes:
                break
            if depth < len(per_reg_scenes[reg]):
                selected.append(per_reg_scenes[reg][depth])
                reg_counts[reg] = reg_counts.get(reg, 0) + 1
                added_any = True
        if not added_any:
            break
        depth += 1

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        for row in selected:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    return {
        "scenes": len(selected),
        "pages": sum(len(row["pages"]) for row in selected),
        "register_counts": reg_counts,
        "output": str(out_path),
    }


if __name__ == "__main__":
    for name, split in zip(("train", "eval"), training_corpus(), strict=True):
        print(
            f"{name}: {len(split)} scenes, "
            f"{sum(len(scene.pages) for scene in split)} pages, "
            f"{sum(len(page.ja) for scene in split for page in scene.pages)} balloons"
        )
