"""Import and strictly filter open parallel JA-VI dialogue corpora into scene JSONL."""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manga_data import CJK_HAN_RE, KANA_RE, has_repetition_loop, read_scenes


SYMBOL_ONLY_RE = re.compile(r"^[\W\d_]+$", re.UNICODE)
LATIN_OR_VI_RE = re.compile(r"[A-Za-zÀ-ỹ]")
HTML_TAG_RE = re.compile(r"<[^>]+>")


def is_clean_pair(ja, vi, *, min_ratio=0.35, max_ratio=6.0, max_vi_chars=240):
    if not isinstance(ja, str) or not isinstance(vi, str):
        return False
    ja_s = " ".join(HTML_TAG_RE.sub("", ja).split())
    vi_s = " ".join(HTML_TAG_RE.sub("", vi).split())
    if not ja_s or not vi_s:
        return False
    if len(vi_s) > max_vi_chars or len(ja_s) > 200:
        return False
    if not KANA_RE.search(ja_s) and not CJK_HAN_RE.search(ja_s):
        return False
    if KANA_RE.search(vi_s) or CJK_HAN_RE.search(vi_s):
        return False
    if SYMBOL_ONLY_RE.match(vi_s) or not LATIN_OR_VI_RE.search(vi_s):
        return False
    if has_repetition_loop(vi_s):
        return False
    ratio = len(vi_s) / max(len(ja_s), 1)
    if not (min_ratio <= ratio <= max_ratio):
        return False
    return True


def load_parallel_pairs(path, fmt="auto"):
    path = Path(path)
    resolved_fmt = fmt
    if fmt == "auto":
        resolved_fmt = "jsonl" if path.suffix.lower() == ".jsonl" else "tsv"

    pairs = []
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            raw = line.rstrip("\r\n")
            if not raw.strip():
                continue
            if resolved_fmt == "tsv":
                parts = raw.split("\t")
                if len(parts) < 2:
                    continue
                ja, vi = parts[0], parts[1]
            else:
                obj = json.loads(raw)
                ja = obj.get("ja", "")
                vi = obj.get("vi", "")
            if is_clean_pair(ja, vi):
                pairs.append((" ".join(ja.split()), " ".join(vi.split())))
    return pairs


def group_pairs_into_scenes(
    pairs,
    *,
    prefix="corpus",
    bubbles_per_page=4,
    pages_per_scene=3,
    existing_pages=None,
):
    if bubbles_per_page < 1 or pages_per_scene < 1:
        raise ValueError("bubbles_per_page and pages_per_scene must be >= 1")
    existing_pages = existing_pages or set()
    scenes = []
    page_buf = []
    pages = []
    seen = set(existing_pages)

    for ja, vi in pairs:
        page_buf.append((ja, vi))
        if len(page_buf) < bubbles_per_page:
            continue
        ja_tuple = tuple(item[0] for item in page_buf)
        if ja_tuple not in seen:
            seen.add(ja_tuple)
            pages.append({
                "ja": list(ja_tuple),
                "vi": [item[1] for item in page_buf],
            })
        page_buf = []
        if len(pages) == pages_per_scene:
            scenes.append({"id": f"{prefix}-{len(scenes) + 1:05d}", "pages": pages})
            pages = []

    if page_buf:
        ja_tuple = tuple(item[0] for item in page_buf)
        if ja_tuple not in seen:
            seen.add(ja_tuple)
            pages.append({
                "ja": list(ja_tuple),
                "vi": [item[1] for item in page_buf],
            })
    if pages:
        scenes.append({"id": f"{prefix}-{len(scenes) + 1:05d}", "pages": pages})

    return scenes


def existing_source_pages(paths):
    pages = set()
    for path in paths:
        if not Path(path).exists():
            continue
        for scene in read_scenes(path):
            for page in scene.pages:
                pages.add(tuple(page.ja.values()))
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Parallel JA-VI TSV or JSONL file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--format", choices=("auto", "tsv", "jsonl"), default="auto")
    parser.add_argument("--prefix", default="corpus")
    parser.add_argument("--bubbles-per-page", type=int, default=4)
    parser.add_argument("--pages-per-scene", type=int, default=3)
    parser.add_argument("--max-scenes", type=int, default=0, help="0 means no limit")
    parser.add_argument("--dedup-against", action="append", type=Path, default=[])
    args = parser.parse_args()

    dedup_paths = args.dedup_against or [ROOT / "data/train.jsonl", ROOT / "data/eval.jsonl"]
    existing = existing_source_pages(dedup_paths)
    pairs = load_parallel_pairs(args.input, fmt=args.format)
    scenes = group_pairs_into_scenes(
        pairs,
        prefix=args.prefix,
        bubbles_per_page=args.bubbles_per_page,
        pages_per_scene=args.pages_per_scene,
        existing_pages=existing,
    )
    if args.max_scenes > 0:
        scenes = scenes[:args.max_scenes]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for scene in scenes:
            out.write(json.dumps(scene, ensure_ascii=False) + "\n")
    print(f"Kept {len(pairs)} clean pair(s) -> {len(scenes)} scene(s) in {args.output}")


if __name__ == "__main__":
    main()
