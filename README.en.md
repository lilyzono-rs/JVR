# JVR — Japanese–Vietnamese & English–Vietnamese Manga Translation Models & Pipeline

**Language:** [Tiếng Việt](README.md) · English

**JVR** is an open-source manga/comic translation toolkit and model release focused on **Japanese → Vietnamese** and **English → Vietnamese**, prioritizing natural dialogue, consistent Vietnamese pronoun registers (*xưng hô*), and stable character names. You can translate directly in the browser on [Lilyzono](https://lilyzono.pages.dev/), run offline with `llama.cpp` ([jvr7/](jvr7/)), or train a compact bilingual model with the **Rust + PyTorch** pipeline.

---

## 1. JVR 7 · Quality / Fast

One verified Gemma 4 26B GGUF for both modes. Only modes scoring at least 7/10 on the 160-bubble Japanese → Vietnamese benchmark ship in the desktop and CLI.

| Version | Size | Recommended RAM | 160-Bubble Score *(JA→VI)* | Download / CLI option |
| --- | ---: | ---: | ---: | --- |
| JVR 7 Quality (default) | 15.78 GiB | ≥ 24 GB | 8.25 / 10 | `python jvr7/download_model.py` |
| JVR 7 Fast | same GGUF | ≥ 24 GB | 7.41 / 10 | `--variant g4_fast` |

| Japanese → Vietnamese Split *(JVR‑7 26B)* | Blind AI Score |
| --- | ---: |
| `old40` | 8.75 |
| `new40` | 8.00 |
| `fresh40` | 7.50 |
| **`unseen40` (held-out)** | **8.75** |
| **Total (160 bubbles)** | **8.25 / 10** |

> Unmodified [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) quantized by [Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF). Blind AI grades, not human evaluation. English → Vietnamese is smoke-tested only.

### Quick Start (Offline / CLI)

1. Install `llama-server` (`llama.cpp` with `gemma4` support) and Python 3.12.
2. Download and verify a GGUF in one command (resumable HTTP Range + automatic SHA‑256 check), or open [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) on Windows:

   ```powershell
   python jvr7/download_model.py          # JVR 7 (~15.8 GB)
   ```

3. Launch [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) for the local Windows desktop app, or run via CLI (`stdin`):

   ```powershell
   $env:PYTHONUTF8 = '1'
   Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
   Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
   ```

See [jvr7/README.md](jvr7/README.md), [reports/jvr-7-benchmark.md](reports/jvr-7-benchmark.md), and [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json) for full details.

---

## 2. Release requirements

The desktop, CLI and downloader accept the approved 26B model only. Quality is the default. Fast uses the same weights. Older training experiments are not supported releases.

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
