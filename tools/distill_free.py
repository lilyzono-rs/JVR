"""Zero-budget free-tier distillation via any OpenAI-compatible endpoint with checkpoint resume."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen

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


def call_openai_chat(base_url, api_key, model, messages, *, temperature=0.1, max_tokens=1024, timeout=90):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }, ensure_ascii=False).encode("utf-8")
    request = Request(f"{base_url.rstrip('/')}/chat/completions", payload, headers)
    with urlopen(request, timeout=timeout) as response:
        body = json.load(response)
    return body["choices"][0]["message"]["content"]


def read_raw_scenes(path):
    scenes = []
    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line, object_pairs_hook=unique_keys)
            if not isinstance(record.get("id"), str) or not record["id"].strip():
                raise ValueError(f"{path}:{line_number}: missing scene id")
            if not isinstance(record.get("pages"), list) or not record["pages"]:
                raise ValueError(f"{path}:{line_number}: missing pages")
            scenes.append(record)
    return scenes


def read_done_ids(output_path):
    if not Path(output_path).exists():
        return set()
    done = set()
    with Path(output_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj.get("id"), str):
                done.add(obj["id"])
    return done


def distill_scene(raw_scene, caller, *, style="lilyzono", sleep_sec=0.0):
    guide = raw_scene.get("guide", "")
    glossary = raw_scene.get("glossary", {})
    history = []
    previous_source = None
    previous_translation = None
    translated_pages = []

    for page_idx, raw_page in enumerate(raw_scene["pages"], start=1):
        ja_list = raw_page["ja"]
        if not isinstance(ja_list, list) or not ja_list:
            raise ValueError(f"{raw_scene['id']}/p{page_idx}: empty ja array")
        k_keys = koharu_keys(len(ja_list))
        source_k = dict(zip(k_keys, ja_list, strict=True))
        sfx_indices = raw_page.get("sfx") or []
        panels_indices = raw_page.get("panels") or []
        sfx_keys = tuple(k_keys[i] for i in sfx_indices)
        panel_groups = tuple(tuple(k_keys[i] for i in grp) for grp in panels_indices)

        eval_source = (
            remap_keys(source_k, lilyzono_keys(len(ja_list)))
            if style == "lilyzono"
            else source_k
        )

        parsed = None
        last_errors = []
        for attempt, hist in enumerate((history, [])):
            if sleep_sec > 0 and (page_idx > 1 or attempt > 0):
                time.sleep(sleep_sec)
            messages = prompt_for(
                source_k,
                hist,
                style=style,
                guide=guide,
                glossary=glossary,
                sfx_keys=sfx_keys,
                panels=panel_groups,
            )
            raw_reply = caller(messages)
            result = validate_translation(
                raw_reply,
                eval_source,
                previous_source=previous_source,
                previous_translation=previous_translation,
                glossary=glossary,
            )
            if result["ok"]:
                parsed = result["parsed"]
                break
            last_errors = result["errors"]

        if parsed is None:
            raise RuntimeError(f"{raw_scene['id']}/p{page_idx} failed distillation: {last_errors}")

        vi_in_order = [parsed[k] for k in eval_source]
        vi_k = dict(zip(k_keys, vi_in_order, strict=True))
        history.append(Page(source_k, vi_k))
        previous_source = eval_source
        previous_translation = parsed

        out_page = {"ja": ja_list, "vi": vi_in_order}
        if sfx_indices:
            out_page["sfx"] = sfx_indices
        if panels_indices:
            out_page["panels"] = panels_indices
        translated_pages.append(out_page)

    out_scene = {"id": raw_scene["id"], "pages": translated_pages}
    if guide:
        out_scene["guide"] = guide
    if glossary:
        out_scene["glossary"] = glossary
    return out_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Raw Japanese scene JSONL")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com/v1beta/openai")
    parser.add_argument("--api-key", default=None, help="Defaults to DISTILL_API_KEY env var")
    parser.add_argument("--model", required=True, help="Teacher model ID on the free endpoint")
    parser.add_argument("--style", choices=("koharu", "lilyzono"), default="lilyzono")
    parser.add_argument("--rpm", type=float, default=10.0, help="Requests per minute limit for free tiers")
    parser.add_argument("--daily-limit", type=int, default=200, help="Max scenes to distill in one run")
    args = parser.parse_args()

    api_key = args.api_key if args.api_key is not None else os.environ.get("DISTILL_API_KEY", "")
    sleep_sec = 60.0 / args.rpm if args.rpm > 0 else 0.0
    scenes = read_raw_scenes(args.input)
    done_ids = read_done_ids(args.output)
    pending = [scene for scene in scenes if scene["id"] not in done_ids][:args.daily_limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    caller = lambda messages: call_openai_chat(args.base_url, api_key, args.model, messages)

    completed = 0
    failed = 0
    with args.output.open("a", encoding="utf-8", newline="\n") as out:
        for scene in pending:
            try:
                distilled = distill_scene(scene, caller, style=args.style, sleep_sec=sleep_sec)
            except Exception as error:
                failed += 1
                print(f"[skip] {scene['id']}: {error}", file=sys.stderr)
                continue
            out.write(json.dumps(distilled, ensure_ascii=False) + "\n")
            out.flush()
            completed += 1
            print(f"[ok] {scene['id']} ({completed}/{len(pending)})", flush=True)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    print(f"Distilled {completed} scene(s), skipped {failed}, already done {len(done_ids)}.")


if __name__ == "__main__":
    main()
