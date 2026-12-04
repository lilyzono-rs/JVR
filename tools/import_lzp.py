"""Import Lilyzono .lzp v2 archives into canonical scenes or DPO preference pairs."""

import argparse
import json
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manga_data import (
    Page,
    json_object,
    koharu_keys,
    lilyzono_keys,
    prompt_for,
    remap_keys,
    unique_keys,
    validate_translation,
)


def read_lzp_manifest(path):
    with ZipFile(path, "r") as archive:
        if "project.json" not in archive.namelist():
            raise ValueError(f"{path}: missing project.json")
        manifest = json.loads(archive.read("project.json").decode("utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(manifest, dict) or manifest.get("app") != "Lilyzono" or manifest.get("version") != 2:
        raise ValueError(f"{path}: expected Lilyzono LZP v2 manifest")
    pages = manifest.get("pages")
    if not isinstance(pages, list) or not pages:
        raise ValueError(f"{path}: project has no pages")
    return manifest


def _extract_page_metadata(entries):
    kept = []
    sfx_indices = []
    panel_buckets = {}
    for entry in entries:
        ja = str(entry.get("ja", "")).strip()
        vi = str(entry.get("translation", "")).strip()
        if not ja:
            continue
        idx = len(kept)
        kept.append((ja, vi))
        if entry.get("kind") == "free_text":
            sfx_indices.append(idx)
        panel = entry.get("panel")
        if isinstance(panel, dict) and all(k in panel for k in ("left", "top", "right", "bottom")):
            key = tuple(round(float(panel[k]), 3) for k in ("left", "top", "right", "bottom"))
            panel_buckets.setdefault(key, []).append(idx)
    panels = [group for group in panel_buckets.values() if group]
    return kept, sfx_indices, panels if len(panels) >= 2 else []


def lzp_to_scene(path, *, scene_id=None, guide="", glossary=None, skip_invalid=False):
    manifest = read_lzp_manifest(path)
    pages_out = []
    for page_idx, page in enumerate(manifest["pages"], start=1):
        entries = page.get("entries", [])
        kept, sfx_indices, panels = _extract_page_metadata(entries)
        if not kept:
            continue
        ja_list = [ja for ja, _ in kept]
        vi_list = [vi for _, vi in kept]
        if any(not vi for vi in vi_list):
            if skip_invalid:
                continue
            raise ValueError(f"{path}: page {page_idx} has untranslated Japanese regions")
        keys = koharu_keys(len(ja_list))
        source = dict(zip(keys, ja_list, strict=True))
        candidate = dict(zip(keys, vi_list, strict=True))
        check = validate_translation(json_object(candidate), source, glossary=glossary)
        if not check["ok"]:
            if skip_invalid:
                continue
            raise ValueError(f"{path}: page {page_idx} failed validation: {check['errors']}")
        page_record = {"ja": ja_list, "vi": vi_list}
        if sfx_indices:
            page_record["sfx"] = sfx_indices
        if panels:
            page_record["panels"] = panels
        pages_out.append(page_record)

    if not pages_out:
        raise ValueError(f"{path}: no valid translated pages found")

    record = {
        "id": scene_id or Path(path).stem,
        "pages": pages_out,
    }
    if guide.strip():
        record["guide"] = guide.strip()
    if glossary:
        record["glossary"] = glossary
    return record


def extract_dpo_pairs(draft_path, proofread_path, *, style="lilyzono", guide="", glossary=None):
    draft_manifest = read_lzp_manifest(draft_path)
    proof_manifest = read_lzp_manifest(proofread_path)
    draft_pages = draft_manifest["pages"]
    proof_pages = proof_manifest["pages"]
    if len(draft_pages) != len(proof_pages):
        raise ValueError("Draft and proofread LZP archives must have the same number of pages")

    pairs = []
    history = []
    scene_id = Path(proofread_path).stem
    for page_idx, (d_page, p_page) in enumerate(zip(draft_pages, proof_pages, strict=True), start=1):
        d_kept, _, _ = _extract_page_metadata(d_page.get("entries", []))
        p_kept, sfx_indices, panels = _extract_page_metadata(p_page.get("entries", []))
        if not p_kept or [ja for ja, _ in d_kept] != [ja for ja, _ in p_kept]:
            continue
        ja_list = [ja for ja, _ in p_kept]
        d_vi = [vi for _, vi in d_kept]
        p_vi = [vi for _, vi in p_kept]
        if any(not v for v in d_vi) or any(not v for v in p_vi):
            continue

        k_keys = koharu_keys(len(ja_list))
        source_k = dict(zip(k_keys, ja_list, strict=True))
        chosen_k = dict(zip(k_keys, p_vi, strict=True))
        rejected_k = dict(zip(k_keys, d_vi, strict=True))

        # Only emit a DPO pair when the proofreader actually edited the translation.
        if chosen_k != rejected_k:
            check = validate_translation(json_object(chosen_k), source_k, glossary=glossary)
            if check["ok"]:
                sfx_keys = tuple(k_keys[i] for i in sfx_indices)
                panel_groups = tuple(tuple(k_keys[i] for i in grp) for grp in panels)
                messages = prompt_for(
                    source_k,
                    history,
                    style=style,
                    guide=guide,
                    glossary=glossary,
                    sfx_keys=sfx_keys,
                    panels=panel_groups,
                )
                if style == "lilyzono":
                    b_keys = lilyzono_keys(len(ja_list))
                    chosen_out = json_object(remap_keys(chosen_k, b_keys))
                    rejected_out = json_object(remap_keys(rejected_k, b_keys))
                else:
                    chosen_out = json_object(chosen_k)
                    rejected_out = json_object(rejected_k)
                pairs.append({
                    "id": f"{scene_id}-p{page_idx}",
                    "style": style,
                    "prompt": messages,
                    "chosen": chosen_out,
                    "rejected": rejected_out,
                })

        history.append(Page(source_k, chosen_k))
    return pairs


def _load_glossary(path):
    if path is None:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    imp = subparsers.add_parser("import", help="Convert translated .lzp v2 archives into scene JSONL")
    imp.add_argument("inputs", nargs="+", type=Path)
    imp.add_argument("--output", type=Path, required=True)
    imp.add_argument("--guide", type=Path, default=None)
    imp.add_argument("--glossary", type=Path, default=None)
    imp.add_argument("--skip-invalid", action="store_true")

    dpo = subparsers.add_parser("dpo-diff", help="Extract DPO pairs from draft vs proofread .lzp archives")
    dpo.add_argument("--draft", type=Path, required=True)
    dpo.add_argument("--proofread", type=Path, required=True)
    dpo.add_argument("--output", type=Path, required=True)
    dpo.add_argument("--style", choices=("koharu", "lilyzono"), default="lilyzono")
    dpo.add_argument("--guide", type=Path, default=None)
    dpo.add_argument("--glossary", type=Path, default=None)

    args = parser.parse_args()
    guide_text = args.guide.read_text(encoding="utf-8-sig").strip() if args.guide else ""
    glossary = _load_glossary(args.glossary)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "import":
        records = [
            lzp_to_scene(
                path,
                guide=guide_text,
                glossary=glossary,
                skip_invalid=args.skip_invalid,
            )
            for path in args.inputs
        ]
        with args.output.open("w", encoding="utf-8", newline="\n") as out:
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Imported {len(records)} scene(s) -> {args.output}")
        return

    pairs = extract_dpo_pairs(
        args.draft,
        args.proofread,
        style=args.style,
        guide=guide_text,
        glossary=glossary,
    )
    with args.output.open("w", encoding="utf-8", newline="\n") as out:
        for pair in pairs:
            out.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"Extracted {len(pairs)} DPO pair(s) -> {args.output}")


if __name__ == "__main__":
    main()
