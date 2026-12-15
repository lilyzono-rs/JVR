"""Distill JA/EN manga or subtitle scenes into clean pronoun-locked VI JSONL using a local JVR-7 (26B) llama-server."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import manga_data


def _extract_source_lines(page_record: dict, default_lang: str) -> list[str]:
    if "ja" in page_record:
        lines = page_record["ja"]
    elif "en" in page_record:
        lines = page_record["en"]
    elif "src" in page_record:
        lines = page_record["src"]
    else:
        raise ValueError(f"Page missing ja/en/src lines (default lang={default_lang})")
    if not isinstance(lines, list) or not lines or any(not isinstance(x, str) or not x.strip() for x in lines):
        raise ValueError("Source lines must be a non-empty list of strings")
    return lines


def call_teacher(
    endpoint: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    timeout: int = 180,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty response from teacher endpoint: {data}")
    return choices[0]["message"]["content"]


def distill_scenes(
    input_path: Path,
    output_path: Path,
    *,
    lang: str = "ja",
    endpoint: str = "http://127.0.0.1:8787/v1/chat/completions",
    model: str = "jvr-7",
    style: str = "jvr-v3",
    max_scenes: int = 0,
    temperature: float = 0.2,
    resume: bool = True,
    dry_run: bool = False,
) -> dict:
    done_ids = set()
    if resume and not dry_run and output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    raw_scenes = [
        json.loads(line)
        for line in Path(input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_scenes > 0:
        raw_scenes = raw_scenes[:max_scenes]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and not dry_run and output_path.exists()) else "w"
    kept_scenes = 0
    kept_pages = 0
    rejected_pages = 0
    use_b_keys = style in ("lilyzono", "jvr-v3")

    handle = None if dry_run else output_path.open(mode, encoding="utf-8", newline="\n")
    try:
        for rec in raw_scenes:
            scene_id = rec["id"]
            if scene_id in done_ids:
                continue
            scene_lang = rec.get("lang", lang)
            guide = rec.get("guide", "")
            glossary = rec.get("glossary", {})
            history: list[manga_data.Page] = []
            prev_vi_pages: list[list[str]] = []
            prev_src = None
            prev_tr = None
            distilled_pages = []
            page_field = "en" if scene_lang == "en" else "ja"

            for page_rec in rec["pages"]:
                src_list = _extract_source_lines(page_rec, scene_lang)
                keys = manga_data.koharu_keys(len(src_list))
                src_map = dict(zip(keys, src_list, strict=True))
                eval_keys = manga_data.lilyzono_keys(len(src_list)) if use_b_keys else keys
                eval_source = manga_data.remap_keys(src_map, eval_keys) if use_b_keys else src_map
                sfx_keys = tuple(keys[i] for i in page_rec.get("sfx", []) if isinstance(i, int))
                panels = tuple(tuple(keys[i] for i in grp) for grp in page_rec.get("panels", []))

                msgs = manga_data.prompt_for(
                    src_map,
                    history,
                    style=style,
                    lang=scene_lang,
                    guide=guide,
                    glossary=glossary,
                    sfx_keys=sfx_keys,
                    panels=panels,
                    lock_pronouns=True,
                )
                if style != "jvr-v3":
                    if prev_vi_pages:
                        lock_hint = manga_data.summarize_pronoun_lock(prev_vi_pages)
                        if lock_hint:
                            msgs[0]["content"] += "\n\n" + lock_hint
                    if scene_lang == "ja":
                        cues = manga_data.format_ja_pronoun_cues(src_list)
                        if cues:
                            msgs[0]["content"] += "\n\n" + cues

                if dry_run:
                    print(json.dumps({"scene": scene_id, "lang": scene_lang, "messages": msgs}, ensure_ascii=False, indent=2))
                    return {"dry_run": True, "kept_scenes": 0, "kept_pages": 0, "rejected_pages": 0}

                raw_reply = call_teacher(endpoint, model, msgs, temperature=temperature)
                chk = manga_data.validate_translation(
                    raw_reply,
                    eval_source,
                    previous_source=prev_src,
                    previous_translation=prev_tr,
                    glossary=glossary,
                )
                if not chk["ok"]:
                    rejected_pages += 1
                    print(f"[skip] {scene_id} page {len(distilled_pages) + 1}: {chk['errors']}", file=sys.stderr)
                    break

                parsed = chk["parsed"]
                vi_lines = [manga_data.repair_vi_translation(parsed[k], src_list[i]) for i, k in enumerate(eval_keys)]
                vi_map = dict(zip(keys, vi_lines, strict=True))
                history.append(manga_data.Page(src_map, vi_map, sfx_keys=sfx_keys, panels=panels))
                prev_vi_pages.append(vi_lines)
                prev_src = eval_source
                prev_tr = parsed

                out_page = {page_field: src_list, "vi": vi_lines}
                if "sfx" in page_rec:
                    out_page["sfx"] = page_rec["sfx"]
                if "panels" in page_rec:
                    out_page["panels"] = page_rec["panels"]
                distilled_pages.append(out_page)

            if len(distilled_pages) == len(rec["pages"]):
                row = {
                    "id": scene_id,
                    **({"lang": scene_lang} if scene_lang != "ja" else {}),
                    **({"guide": guide} if guide else {}),
                    **({"glossary": glossary} if glossary else {}),
                    "pages": distilled_pages,
                }
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                kept_scenes += 1
                kept_pages += len(distilled_pages)
    finally:
        if handle is not None:
            handle.close()

    return {
        "dry_run": False,
        "kept_scenes": kept_scenes,
        "kept_pages": kept_pages,
        "rejected_pages": rejected_pages,
        "output": str(output_path),
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw JSONL with pages containing ja/en/src line arrays.")
    parser.add_argument("--output", type=Path, required=True, help="Destination distilled bilingual JSONL.")
    parser.add_argument("--lang", choices=("ja", "en"), default="ja", help="Default source language when scene lacks lang field.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8787/v1/chat/completions", help="Local JVR-7 llama-server chat completions URL.")
    parser.add_argument("--model", default="jvr-7", help="Model name passed to local llama-server.")
    parser.add_argument("--style", choices=("koharu", "lilyzono", "jvr-v3"), default="jvr-v3")
    parser.add_argument("--max-scenes", type=int, default=0, help="Optional cap on scenes to distill (0 = all).")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-resume", action="store_true", help="Overwrite output instead of skipping already-distilled scene IDs.")
    parser.add_argument("--dry-run", action="store_true", help="Print the first constructed teacher prompt and exit without HTTP calls.")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary = distill_scenes(
        args.input,
        args.output,
        lang=args.lang,
        endpoint=args.endpoint,
        model=args.model,
        style=args.style,
        max_scenes=args.max_scenes,
        temperature=args.temperature,
        resume=not args.no_resume,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
