"""Evaluate held-out manga scenes with a local or remote OpenAI-compatible backend."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from manga_data import (
    BASE_MODEL,
    Page,
    ROOT,
    json_object,
    lilyzono_keys,
    prompt_for,
    read_scenes,
    remap_keys,
    training_corpus,
    validate_translation,
)


def evaluate(scenes, generate, *, style="koharu"):
    if style not in {"koharu", "lilyzono"}:
        raise ValueError(f"Unsupported evaluation style: {style}")

    results = []
    exact = 0
    covered = 0
    kana_free_pages = 0
    cjk_free_pages = 0
    echo_free_pages = 0
    repetition_free_pages = 0
    strict_pass_pages = 0
    glossary_hits = 0
    glossary_total = 0

    for scene in scenes:
        history = []
        previous_source = None
        previous_translation = None
        for index, page in enumerate(scene.pages, start=1):
            if style == "lilyzono":
                keys = lilyzono_keys(len(page.ja))
                source = remap_keys(page.ja, keys)
                reference = remap_keys(page.vi, keys)
            else:
                source = page.ja
                reference = page.vi

            messages = prompt_for(
                page.ja,
                history,
                style=style,
                guide=scene.guide,
                glossary=scene.glossary,
                sfx_keys=page.sfx_keys,
                panels=page.panels,
            )
            raw = generate(messages)
            validation = validate_translation(
                raw,
                source,
                previous_source=previous_source,
                previous_translation=previous_translation,
                glossary=scene.glossary,
            )
            predicted = validation["parsed"]
            if validation["kana_free"]:
                kana_free_pages += 1
            if validation["cjk_free"]:
                cjk_free_pages += 1
            if validation["echo_free"]:
                echo_free_pages += 1
            if validation["repetition_free"]:
                repetition_free_pages += 1
            if validation["ok"]:
                strict_pass_pages += 1
            glossary_hits += validation["glossary_hits"]
            glossary_total += validation["glossary_total"]

            if predicted is not None:
                history.append(Page(page.ja, remap_keys(predicted, list(page.ja.keys()))))
                previous_source = source
                previous_translation = predicted
                covered += len(predicted)
                exact += sum(
                    predicted[key].strip() == ref_text for key, ref_text in reference.items()
                )
            results.append({
                "scene": scene.id,
                "page": index,
                "style": style,
                "reference": reference,
                "prediction": predicted,
                "strict_ok": validation["ok"],
                "errors": validation["errors"],
                "warnings": validation["warnings"],
                "raw_if_invalid": raw if predicted is None else None,
            })
            status = "valid" if validation["ok"] else ("json-ok/issues" if predicted is not None else "invalid")
            print(f"[{style}] {scene.id}/{index}: {status}", flush=True)

    return {
        "style": style,
        "valid_pages": sum(result["prediction"] is not None for result in results),
        "strict_pass_pages": strict_pass_pages,
        "pages": len(results),
        "balloons": sum(len(result["reference"]) for result in results),
        "covered_balloons": covered,
        "exact_reference_matches": exact,
        "kana_free_pages": kana_free_pages,
        "cjk_free_pages": cjk_free_pages,
        "echo_free_pages": echo_free_pages,
        "repetition_free_pages": repetition_free_pages,
        "glossary_hits": glossary_hits,
        "glossary_total": glossary_total,
        "results": results,
    }


def run_endpoint(base_url, model_id, *, max_tokens=512, api_key=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def generate(messages):
        request = Request(
            f"{base_url.rstrip('/')}/chat/completions",
            json.dumps({
                "model": model_id,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
            }).encode("utf-8"),
            headers,
        )
        with urlopen(request, timeout=90) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    return generate


def format_markdown_summary(report):
    lines = [
        "# Evaluation Summary",
        "",
        f"- Model: `{report.get('model', 'unknown')}`",
        "",
        "| Style | Valid JSON Pages | Strict Pass Pages | Covered Balloons | Kana-Free | CJK-Free | Echo-Free | Glossary Hits |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    subreports = report["styles"].values() if "styles" in report else [report]
    for item in subreports:
        glossary = f"{item['glossary_hits']}/{item['glossary_total']}" if item["glossary_total"] else "n/a"
        lines.append(
            f"| {item.get('style', 'koharu')} "
            f"| {item['valid_pages']}/{item['pages']} "
            f"| {item.get('strict_pass_pages', item['valid_pages'])}/{item['pages']} "
            f"| {item['covered_balloons']}/{item['balloons']} "
            f"| {item.get('kana_free_pages', item['pages'])}/{item['pages']} "
            f"| {item.get('cjk_free_pages', item['pages'])}/{item['pages']} "
            f"| {item.get('echo_free_pages', item['pages'])}/{item['pages']} "
            f"| {glossary} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_report(path, report):
    with Path(path).open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8787/v1")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--style", choices=("koharu", "lilyzono", "both"), default="koharu")
    parser.add_argument("--eval-file", action="append", type=Path, help="Held-out scene JSONL (repeatable)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.markdown_out is not None and args.markdown_out.exists():
        parser.error(f"Markdown output already exists: {args.markdown_out}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_file:
        heldout = [scene for path in args.eval_file for scene in read_scenes(path)]
    else:
        _, heldout = training_corpus()

    generate = run_endpoint(
        args.base_url,
        args.model,
        max_tokens=args.max_tokens,
        api_key=args.api_key,
    )
    if args.style == "both":
        koharu_report = evaluate(heldout, generate, style="koharu")
        lilyzono_report = evaluate(heldout, generate, style="lilyzono")
        report = {
            "model": args.model,
            "styles": {
                "koharu": koharu_report,
                "lilyzono": lilyzono_report,
            },
            "valid_pages": koharu_report["valid_pages"] + lilyzono_report["valid_pages"],
            "strict_pass_pages": koharu_report["strict_pass_pages"] + lilyzono_report["strict_pass_pages"],
            "pages": koharu_report["pages"] + lilyzono_report["pages"],
            "balloons": koharu_report["balloons"] + lilyzono_report["balloons"],
            "covered_balloons": koharu_report["covered_balloons"] + lilyzono_report["covered_balloons"],
        }
    else:
        report = {"model": args.model, **evaluate(heldout, generate, style=args.style)}

    write_report(args.output, report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(format_markdown_summary(report), encoding="utf-8")


if __name__ == "__main__":
    main()
