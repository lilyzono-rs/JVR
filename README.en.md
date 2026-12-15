# JVR — Manga Translation Models & Pipeline (Japanese → Vietnamese, English → Vietnamese)

**Language:** [Tiếng Việt](README.md) · English

**JVR** is an open-source manga/comic translation toolkit and model release focused on **Japanese → Vietnamese** and **English → Vietnamese**, prioritizing natural dialogue, consistent Vietnamese pronoun registers (*xưng hô*), and stable character names. The repository ships the offline **JVR‑7** runtime (`jvr7/`) and the **Rust + PyTorch** data/SFT/DPO/eval pipeline, with protocol integration for [Koharu](https://github.com/koharu-rs/koharu) and the web app [Lilyzono](https://lilyzono.pages.dev/).

## JVR‑7 — Offline & Browser GGUF Variants

Two quantized Gemma 4 GGUFs are hosted in one Hugging Face repository at [`surinatheworld/JVR`](https://huggingface.co/surinatheworld/JVR), supporting both **Japanese → Vietnamese** (benchmarked across 160 bubbles) and **English → Vietnamese** (offline smoke-tested; not formally benchmarked). Choose the language in the app or pass `--lang ja` / `--lang en` to the CLI. No cloud API or external AI editor is used during translation.

| Version | Size | Recommended RAM | 160-Bubble Score *(JA→VI)* | One-Command Download |
| --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** (`Gemma 4 E4B QAT`) | **~4.2 GB** (`3.93 GiB`) | ≥ 8 GB | 6.06 / 10 *(6.25 unseen40)* | `python jvr7/download_model.py --lite` |
| **JVR 7** (`Gemma 4 26B A4B`) | **~15.8 GB** (`15.78 GiB`) | ≥ 24 GB | **8.25 / 10** *(8.75 unseen40)* | `python jvr7/download_model.py` |

| Japanese → Vietnamese Split *(JVR‑7 26B)* | Score |
| --- | ---: |
| `old40` | 8.75 |
| `new40` | 8.00 |
| `fresh40` | 7.50 |
| **`unseen40` (held-out)** | **8.75** |
| **Total (160 bubbles)** | **8.25 / 10** |

> Scores are from blind AI judge evaluations, not human translators, and apply to Japanese → Vietnamese only. Both GGUF weights are unmodified upstream quantizations from Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) and Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)), not custom fine-tuned weights.

### Quick Start

1. Install `llama-server` (`llama.cpp` with `gemma4` support) and Python 3.12.
2. Download and verify a GGUF in one command from the repository root (resumable HTTP Range + automatic SHA‑256 check + writes `jvr7/release/default.json`):

   ```powershell
   # Recommended quality (~15.8 GB, >= 24 GB RAM)
   python jvr7/download_model.py

   # Lightweight option (~4.2 GB, >= 8 GB RAM)
   python jvr7/download_model.py --lite
   ```

   On Windows you can also launch [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) to download JVR 7, then open [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) for the local desktop UI.
3. Or run via CLI (`stdin`):

   ```powershell
   $env:PYTHONUTF8 = '1'
   Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
   Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
   ```

4. For browser-local usage without cloning this repository, open [Lilyzono](https://lilyzono.pages.dev/) and select **JVR 7 Lite (~4.2 GB)** or **JVR 7 (~15.8 GB)** in the JVR translator tab.

See [jvr7/README.md](jvr7/README.md), [reports/jvr-7-benchmark.md](reports/jvr-7-benchmark.md), and [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json) for full details.

---

## Rust + PyTorch Training & Evaluation Pipeline

Besides the JVR‑7 Gemma runtime, this repo contains the full Rust + PyTorch toolkit for curating Japanese → Vietnamese manga data, enforcing pronoun consistency, and fine-tuning LoRA/GGUF models (Hy‑MT3 / Qwen3‑4B):

- **Rust CLI (`src/`)**:
  - `pronouns.rs`: 15-register Vietnamese pronoun classifier, 2x recent-page weighting, Japanese pronoun cue extraction, drift checks (`check_pronoun_drift`), and `--lock-pronouns`.
  - `validate.rs`: repetition detection, punctuation normalization, SFX romaji blacklisting, and strict JSON/tag validation.
  - `opus.rs`, `sft.rs`, `http.rs`: OPUS OpenSubtitles v2024 mining (`fetch-opus`), unified ChatML export (`export-sft`) for Koharu + Lilyzono, and async/keep-alive evaluation against local `llama-server`.
- **Curated Data & Lexicon (`data/`)**: 110 curated JA→VI training scenes + 25 JA→VI held-out eval scenes, plus 35 EN→VI training scenes (`data/train_en_vi.jsonl`) + 10 EN→VI held-out eval scenes (`data/eval_en_vi.jsonl`), [data/sfx_lexicon.json](data/sfx_lexicon.json), and [docs/vietnamese-translation-guide.md](docs/vietnamese-translation-guide.md).
- **Training Layer (`train.py`, `windows_checkpoint.py`, `scripts/distill_from_jvr7.py`, `notebooks/`)**:
  - **Compact Bilingual Model (`Qwen2.5-3B-Instruct`, ~1.9 GB `Q4_K_M`)**: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lilyzono-rs/JVR/blob/main/notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb) — 1-click Colab/Kaggle notebook mining OPUS `ja-vi` + `en-vi`, training SFT + DPO on all 145 curated bilingual scenes, and exporting `Q4_K_M` GGUF, with optional teacher distillation via `scripts/distill_from_jvr7.py`.
  - 4-bit NF4 QLoRA and native `bf16` SFT/DPO workflows for local RTX 8 GB GPUs, Kaggle, or Google Colab. See [docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md) for the dual-protocol JSON specification.

---

## Testing

```powershell
cargo test
cargo run -- stats --all
python -m unittest discover -s tests -v
python -m unittest discover -s jvr7 -v
```

---

## License

All original source code, scripts, prompts, and documentation in this repository are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)). Weight provenance and upstream Apache-2.0 / embedded `gemma` metadata notices are documented in [jvr7/release/LICENSE.txt](jvr7/release/LICENSE.txt) and [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).
