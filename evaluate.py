"""Evaluate the same held-out scenes with a local OpenAI-compatible backend."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

from manga_data import BASE_MODEL, Page, parse_translation, prompt_for, training_corpus


def evaluate(scenes, generate):
    results = []
    exact = 0
    covered = 0
    for scene in scenes:
        history = []
        for index, page in enumerate(scene.pages, start=1):
            raw = generate(prompt_for(page.ja, history))
            predicted = parse_translation(raw, page.ja)
            if predicted is not None:
                history.append(Page(page.ja, predicted))
                covered += len(predicted)
                exact += sum(predicted[key].strip() == reference for key, reference in page.vi.items())
            results.append({
                "scene": scene.id,
                "page": index,
                "reference": page.vi,
                "prediction": predicted,
                "raw_if_invalid": raw if predicted is None else None,
            })
            print(f"{scene.id}/{index}: {'valid' if predicted is not None else 'invalid'}", flush=True)
    return {
        "valid_pages": sum(result["prediction"] is not None for result in results),
        "pages": len(results),
        "balloons": sum(len(result["reference"]) for result in results),
        "covered_balloons": covered,
        "exact_reference_matches": exact,
        "results": results,
    }


def run_endpoint(base_url, model_id):
    def generate(messages):
        request = Request(
            f"{base_url.rstrip('/')}/chat/completions",
            json.dumps({
                "model": model_id,
                "messages": messages,
                "temperature": 0,
                "max_tokens": 192,
            }).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=90) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    return generate


def write_report(path, report):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8787/v1")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _, heldout = training_corpus()
    report = evaluate(heldout, run_endpoint(args.base_url, args.model))
    write_report(args.output, {"model": args.model, **report})


if __name__ == "__main__":
    main()
