# JVR — Japanese–Vietnamese & English–Vietnamese Manga Translation Models & Pipeline

**Language:** [Tiếng Việt](README.md) · English

**JVR** is an open-source manga/comic translation toolkit and model release focused on **Japanese → Vietnamese** and **English → Vietnamese**, prioritizing natural dialogue, consistent Vietnamese pronoun registers (*xưng hô*), and stable character names. You can translate directly in the browser on [Lilyzono](https://lilyzono.pages.dev/), run offline with `llama.cpp` ([jvr7/](jvr7/)), or train a compact bilingual model with the **Rust + PyTorch** pipeline.

---

## 1. JVR‑7 & JVR‑7 Lite (Ready to Use)

Two quantized Gemma 4 GGUFs are hosted in a single Hugging Face repository at [`surinatheworld/JVR`](https://huggingface.co/surinatheworld/JVR), supporting both **Japanese → Vietnamese** (benchmarked across 160 bubbles) and **English → Vietnamese** (offline smoke-tested; not formally benchmarked). No external API or second editor model is used during translation.

| Version | Size | Recommended RAM | 160-Bubble Score *(JA→VI)* | One-Command Download |
| --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** (`Gemma 4 E4B QAT`) | **~4.2 GB** (`3.93 GiB`) | ≥ 8 GB | 6.06 / 10 *(6.25 unseen40)* | `python jvr7/download_model.py --lite` |
| **JVR 7** (`Gemma 4 26B A4B`) | **~15.8 GB** (`15.78 GiB`) | ≥ 24 GB | **8.25 / 10** *(8.75 unseen40)* | `python jvr7/download_model.py` |

| Japanese → Vietnamese Split *(JVR‑7 26B)* | Blind AI Score |
| --- | ---: |
| `old40` | 8.75 |
| `new40` | 8.00 |
| `fresh40` | 7.50 |
| **`unseen40` (held-out)** | **8.75** |
| **Total (160 bubbles)** | **8.25 / 10** |

> **Provenance:** Both GGUFs are unmodified upstream quantizations from Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) and Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)). Scores come from blind AI judge evaluations on Japanese → Vietnamese only, not human translators.

### Quick Start (Offline / CLI)

1. Install `llama-server` (`llama.cpp` with `gemma4` support) and Python 3.12.
2. Download and verify a GGUF in one command (resumable HTTP Range + automatic SHA‑256 check), or open [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) on Windows:

   ```powershell
   python jvr7/download_model.py          # JVR 7 (~15.8 GB)
   python jvr7/download_model.py --lite   # or JVR 7 Lite (~4.2 GB)
   ```

3. Launch [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) for the local Windows desktop app, or run via CLI (`stdin`):

   ```powershell
   $env:PYTHONUTF8 = '1'
   Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
   Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
   ```

See [jvr7/README.md](jvr7/README.md), [reports/jvr-7-benchmark.md](reports/jvr-7-benchmark.md), and [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json) for full details.

---

## 2. JVR Mini (`Qwen2.5-3B-Instruct`, ~1.9 GB) — Bilingual Training

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lilyzono-rs/JVR/blob/main/notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb)

To train an even lighter bilingual model (**~1.9 GB `Q4_K_M` GGUF**) for both **JA → VI** and **EN → VI**:

1. Open [notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb](notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb) on **Google Colab (T4 / L4 / A100)** or **Kaggle (T4 / P100)** — automatically selects `bf16` on ≥ 22 GiB GPUs or `nf4` QLoRA on 16 GB GPUs.
2. On Colab, wait for `Drive verified` in cell 1. Training defaults to the 145 original scenes plus [16 additional scenes](data/train_teacher_v1.jsonl) (8 JA, 8 EN; 32 pages, 66 balloons including effects). The new targets were drafted offline by JVR 7 26B and checked and edited by AI, not a human translator. Disable `USE_TEACHER_V1` to compare against the original set. Optional OPUS examples use independent pairs. The notebook compares the base model and lowest-loss SFT adapter on the same 35 validation scenes used for selection, not an independent test set. Invalid pages miss all applicable cue and glossary checks. DPO is comparison-only and off by default. Review samples in cell 6 before entering the SFT code in cell 7 to export GGUF. No automatic Hub uploads.

   With Drive enabled, rerun the same configuration to reuse completed SHA-256-verified stages under `MyDrive/JVR-Mini-Backups/<MODEL_NAME>/`. The `intermediate/` snapshots contain adapters and progress, not optimizer state. Download outputs manually before ending a Kaggle or local-only session.
3. *(Optional)* Distill additional scenes from local **JVR‑7 (26B)** using [scripts/distill_from_jvr7.py](scripts/distill_from_jvr7.py):

   ```powershell
   python scripts/distill_from_jvr7.py --input data/raw/scenes.jsonl --output data/distilled/from_jvr7.jsonl --lang ja --local-model jvr7/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --temperature 0
   ```

4. [Compare offline Mini decoders](docs/mini-offline.md) with a Q4_K_M base and separate LoRA adapter. Experimental tooling only, not a model release.

5. Local 8 GB GPU training (`train.py`, with PyTorch CUDA + `requirements.txt`):

   ```powershell
   python train.py --preset qwen2.5-3b --bilingual --style all --eval-style jvr-v3 --lock-pronouns --optimizer paged_adamw_8bit --auto-truncate-history --epochs 2 --output runs/jvr-mini
   ```

---

## 3. Data & Rust + PyTorch Architecture

- **Curated Data (`data/`)**:
  - **Japanese → Vietnamese**: 110 training scenes (`data/train*.jsonl`) + 25 held-out eval scenes (`data/eval.jsonl`, `data/eval_extended.jsonl`).
  - **English → Vietnamese**: 35 training scenes (`data/train_en_vi.jsonl`) + 10 held-out eval scenes (`data/eval_en_vi.jsonl`).
  - **100+ SFX lexicon** ([data/sfx_lexicon.json](data/sfx_lexicon.json)) and Vietnamese translation guide ([docs/vietnamese-translation-guide.md](docs/vietnamese-translation-guide.md)).
- **Rust Layer (`src/`)**: 15-register Vietnamese pronoun engine (`pronouns.rs`), validators (`validate.rs`), OPUS miner (`opus.rs`), and SFT/DPO exporters (`sft.rs`, `dpo.rs`) compatible with [Koharu](https://github.com/koharu-rs/koharu) and [Lilyzono](https://lilyzono.pages.dev/) ([docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md)).
- **Python Layer (`manga_data.py`, `train.py`)**: multi-protocol prompt builder, bilingual OPUS (`ja`/`en`) miner, bilingual DPO synthesis, SFT training, and held-out evaluation.

---

## 4. Testing & License

```powershell
cargo test
cargo run -- stats --all
python -m unittest discover -s tests -v
python -m unittest discover -s jvr7 -v
```

Original source code, scripts, and documentation are licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)). Weight provenance and upstream Apache-2.0 / embedded `gemma` metadata notices are documented in [jvr7/release/LICENSE.txt](jvr7/release/LICENSE.txt) and [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).
