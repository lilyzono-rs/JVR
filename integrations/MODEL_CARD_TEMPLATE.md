---
language:
- ja
- vi
license: apache-2.0
base_model: tencent/Hy-MT3-7B
tags:
- manga
- translation
- japanese-to-vietnamese
- koharu
- lilyzono
- gguf
---

# Hy-MT3 Manga (Japanese -> Vietnamese)

Fine-tuned **Hy-MT3** (`tencent/Hy-MT3-7B` / `tencent/Hy-MT3-1.8B`) LoRA/GGUF weights specialized for Japanese-to-Vietnamese manga dialogue, narration, and sound effects (SFX), trained with dual-format prompts compatible with both **[Koharu](https://github.com/koharu-rs/koharu)** and **[Lilyzono](https://github.com/surinatheworld/lilyzono)**.

- Training & evaluation code: `https://github.com/lilyzono-rs/manga-ja-vi`
- Prompt formats supported:
  - **Koharu**: 1-indexed zero-padded JSON keys (`"1"`, `"2"`, or `"01"`..`"12"`) with multi-page history
  - **Lilyzono**: `B001`, `B002`, ... keys with panel grouping, SFX key hints, and Vietnamese pronoun hard constraints

## Recommended Sampling Parameters

- `temperature`: `0.0` (strict JSON) or `0.7` (`top_p=0.6`, `top_k=20`, `repeat_penalty=1.05`)
- `n_ctx`: `4096` to `8192`

## Benchmark (fill in after running `evaluate.py --style both`)

| Split | Style | Valid JSON Pages | Strict Pass Pages | Kana-Free | CJK-Free | Glossary Hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `eval.jsonl` + `eval_extended.jsonl` | `koharu` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| `eval.jsonl` + `eval_extended.jsonl` | `lilyzono` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
