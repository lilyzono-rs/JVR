"""Review independent manga translations without passing references to the reviewer."""
import argparse
import json
from pathlib import Path

from evaluate_local import (
    LOCALIZATION, PROFILE, LocalEngine, add_engine_options, add_experiment_paths,
    dump, format_plan, nearby_dialogue, words,
)

EDITOR = """You are the Vietnamese dialogue editor. You receive a chapter excerpt in Japanese, independent candidate translations, and possibly tentative speaker notes. Resolve the original meaning before choosing words. The candidate translations are alternatives, never consecutive dialogue. Use the page's exchange to determine whose action or feeling is described. Correct differences in who asks, volunteers, receives a favor or is referred to in a thought. Preserve the original action, intent and proper names. If several candidates mean the same thing, prefer natural Vietnamese with enough information to track who did what. For a fragment, account for the previous bubble in the same sentence. Keep the candidate when it is already accurate. Return one Vietnamese string per exact original key, in JSON."""


def load_outputs(output_dir, split, recipes):
    translations = {}
    for recipe in recipes:
        name, method = recipe.rsplit(":", 1)
        path = output_dir / f"{name}-{split}.json"
        outputs = json.loads(path.read_text(encoding="utf-8"))[method]["outputs"]
        for page in outputs:
            translations.setdefault(page["id"], []).append(page)
    return translations


def present_options(page, others):
    options = {}
    for key, source in page["ja"].items():
        lines = [(other["prediction"] or {}).get(key, "") for other in others]
        options[key] = {"ja": source, "vi_options": list(dict.fromkeys(line for line in lines if line))}
    return dump(options)


def main():
    cli = argparse.ArgumentParser()
    add_experiment_paths(cli)
    add_engine_options(cli)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--recipes", nargs="+", required=True)
    cli.add_argument("--name", required=True)
    cli.add_argument("--split", choices=("valid", "test", "extra_test"), default="valid")
    cli.add_argument("--use-plan", action="store_true")
    cli.add_argument("--reason", action="store_true")
    args = cli.parse_args()
    incoming = load_outputs(args.output_dir, args.split, args.recipes)
    if any(any(len((candidate.get("prediction") or {})) and
               (set(candidate["prediction"]) != set(candidate["ja"])) for candidate in pages)
           for pages in incoming.values()):
        raise ValueError("Wrong source-to-target alignment in candidates")
    bundle = json.loads((args.data_dir / "corpus-v2-bundle.json").read_text(encoding="utf-8"))
    pages = bundle[args.split]
    nearby = json.loads((args.data_dir / "ja-pages.json").read_text(encoding="utf-8"))
    path = args.output_dir / f"{args.name}-{args.split}.json"
    result = {"metrics": {"pages": len(pages), "valid": 0, "pronoun_total": 0, "pronoun_exact": 0,
                          "reference_no_pronoun": 0, "added_pronoun": 0}, "outputs": []}
    with LocalEngine(args.model, server=args.server, device=args.device, output_dir=args.output_dir, ctx=5120) as model:
        for page in pages:
            others = incoming[page["id"]]
            hint = next((r["plan"] for r in others if r.get("plan")), None) if args.use_plan else None
            user = "Trang hiện tại với các phương án dịch:\n" + present_options(page, others)
            if args.use_plan:
                user = "Thoại nguồn ở trang liền kề:\n" + nearby_dialogue(page["id"], nearby) + "\n\n" + user
            if hint:
                user += "\n\nDự đoán vai, có thể cần sửa theo nguyên văn Nhật:\n" + format_plan(hint)
            prediction, raw, _ = model.chat(EDITOR + "\n" + PROFILE + "\n" + LOCALIZATION, user, page["ja"],
                                            thinking=360 if args.reason else False)
            if prediction and any(not isinstance(v, str) or not v.strip() for v in prediction.values()):
                prediction = None
            metrics = result["metrics"]
            metrics["valid"] += prediction is not None
            for key, reference in page["vi"].items():
                expected = words(reference)
                actual = words((prediction or {}).get(key))
                if expected:
                    metrics["pronoun_total"] += 1
                    metrics["pronoun_exact"] += expected == actual
                else:
                    metrics["reference_no_pronoun"] += 1
                    metrics["added_pronoun"] += bool(actual)
            result["outputs"].append({"id": page["id"], "ja": page["ja"], "reference": page["vi"],
                                      "prediction": prediction, "raw_if_invalid": raw if not prediction else None})
            path.write_text(json.dumps({"review": result}, ensure_ascii=False, indent=2), encoding="utf-8")
            print(page["id"], "JSON OK" if prediction else "JSON INVALID", f"{metrics['pronoun_exact']}/{metrics['pronoun_total']}", flush=True)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    main()
