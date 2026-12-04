"""Page-level dialogue data for the Japanese-to-Vietnamese pilot."""

from dataclasses import dataclass
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE_MODEL = "tencent/Hy-MT3-7B"
BASE_REVISION = "769b1a2c00af445807aa1b623a43f21549b9feae"
SYSTEM = (
    "Translate the manga text in each message into Vietnamese. Each message is a page's "
    "texts as a JSON object, numbered in reading order: translate only the values, and "
    "never alter the structure or the keys. Output only the translated JSON, without any "
    "explanation. Use earlier pages for names, terms, tone, and forms of address. "
    "Keep the dialogue concise and preserve uncertainty."
)
HISTORY_PAGES = 2


@dataclass(frozen=True)
class Page:
    ja: dict[str, str]
    vi: dict[str, str]


@dataclass(frozen=True)
class Scene:
    id: str
    pages: list[Page]


def json_object(values):
    return json.dumps(values, ensure_ascii=False, separators=(",", ":"))


def unique_keys(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON key")
    return result


def aligned_page(ja, vi):
    if not isinstance(ja, list) or not isinstance(vi, list) or not ja or len(ja) != len(vi):
        raise ValueError("Expected equal, nonempty Japanese and Vietnamese line arrays")
    if any(not isinstance(line, str) or not line.strip() for line in ja + vi):
        raise ValueError("Every line must contain text")
    width = len(str(len(ja)))
    keys = [str(number).zfill(width) for number in range(1, len(ja) + 1)]
    return Page(dict(zip(keys, ja, strict=True)), dict(zip(keys, vi, strict=True)))


def read_scenes(path):
    scenes = []
    with path.open(encoding="utf-8") as data:
        for line_number, line in enumerate(data, start=1):
            try:
                record = json.loads(line, object_pairs_hook=unique_keys)
                scene_id = record["id"]
                if not isinstance(scene_id, str) or not scene_id.strip():
                    raise ValueError("Expected a scene ID")
                pages = [aligned_page(item["ja"], item["vi"]) for item in record["pages"]]
                if not pages:
                    raise ValueError("Expected at least one page")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            scenes.append(Scene(scene_id, pages))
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


def training_corpus():
    train = read_scenes(ROOT / "data/train.jsonl")
    heldout = read_scenes(ROOT / "data/eval.jsonl")
    check_corpus(train, heldout)
    return train, heldout


def prompt_for(source, history):
    messages = [{"role": "system", "content": SYSTEM}]
    for previous in history[-HISTORY_PAGES:]:
        messages.extend([
            {"role": "user", "content": json_object(previous.ja)},
            {"role": "assistant", "content": json_object(previous.vi)},
        ])
    messages.append({"role": "user", "content": json_object(source)})
    return messages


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


if __name__ == "__main__":
    for name, split in zip(("train", "eval"), training_corpus(), strict=True):
        print(
            f"{name}: {len(split)} scenes, "
            f"{sum(len(scene.pages) for scene in split)} pages, "
            f"{sum(len(page.ja) for scene in split for page in scene.pages)} balloons"
        )
