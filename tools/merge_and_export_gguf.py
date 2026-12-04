"""Merge a PEFT LoRA adapter into Hy-MT3, convert to GGUF, and optionally push to Hugging Face."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from manga_data import BASE_MODEL, BASE_REVISION


def build_gguf_commands(merged_dir, gguf_dir, model_name, llama_cpp_dir, quants):
    convert_script = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
    quantize_bin = Path(llama_cpp_dir) / "build" / "bin" / "llama-quantize"
    f16_path = Path(gguf_dir) / f"{model_name}-F16.gguf"
    commands = [
        [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ]
    ]
    for quant in quants:
        q_upper = quant.upper()
        if q_upper == "F16":
            continue
        q_path = Path(gguf_dir) / f"{model_name}-{q_upper}.gguf"
        commands.append([str(quantize_bin), str(f16_path), str(q_path), q_upper])
    return commands


def merge_adapter(base_model, base_revision, adapter_dir, merged_dir):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=base_revision)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=base_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))


def upload_directory(local_dir, hf_repo):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=hf_repo, repo_type="model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", default=BASE_REVISION)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--gguf-dir", type=Path, default=None)
    parser.add_argument("--model-name", default="Hy-MT3-7B-Manga-Ja-Vi")
    parser.add_argument("--llama-cpp-dir", type=Path, default=Path("llama.cpp"))
    parser.add_argument("--quants", default="Q4_K_M,Q8_0", help="Comma-separated GGUF quantizations")
    parser.add_argument("--hf-repo", default=None, help="Optional Hugging Face repo ID to upload GGUFs")
    parser.add_argument("--dry-run", action="store_true", help="Print planned steps without running")
    args = parser.parse_args()

    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    if args.dry_run:
        print(f"[dry-run] merge {args.base_model}@{args.base_revision} + {args.adapter_dir} -> {args.merged_dir}")
        if args.gguf_dir is not None:
            for cmd in build_gguf_commands(args.merged_dir, args.gguf_dir, args.model_name, args.llama_cpp_dir, quants):
                print("[dry-run] cmd:", " ".join(shlex.quote(part) for part in cmd))
        if args.hf_repo:
            print(f"[dry-run] upload {args.gguf_dir or args.merged_dir} -> hf://{args.hf_repo}")
        return

    merge_adapter(args.base_model, args.base_revision, args.adapter_dir, args.merged_dir)
    if args.gguf_dir is not None:
        args.gguf_dir.mkdir(parents=True, exist_ok=True)
        for cmd in build_gguf_commands(args.merged_dir, args.gguf_dir, args.model_name, args.llama_cpp_dir, quants):
            subprocess.run(cmd, check=True)
    if args.hf_repo:
        upload_directory(args.gguf_dir or args.merged_dir, args.hf_repo)


if __name__ == "__main__":
    main()
