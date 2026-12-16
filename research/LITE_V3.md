# JVR 7 Lite V3 · Japanese to Vietnamese

This is a **base-model replacement**, not fine-tuning. No 26B teacher, network translation or other GGUF is needed during inference. Use the [Gemma 4 12B IT IQ2_M GGUF by Unsloth](https://huggingface.co/unsloth/gemma-4-12B-it-GGUF/blob/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-IQ2_M.gguf), 4,213,353,280 bytes. The model and benchmark dialogues are not distributed here. The loader checks file size and SHA-256. Requires Python 3.11+ and `llama-server` (tested build 13171) on PATH.

## Frozen design

- `direct`: English instruction, scene-level source, name and speaker hints, greedy decoding with thinking disabled.
- `context`: Vietnamese editorial instruction, 768-token reasoning budget, temperature 0.2. Malformed answers retry via the direct prompt using the same file. These retries are part of the scored candidate.
- Both profiles use at most ten bubbles per block, two previous lines within the scene, preserve blank-line scene boundaries and validate numbered outputs. No per-line voting or selection. No English quality result is implied.
- Inputs: original 160 and a newly authored 40 (set C). The latter consists of four independent ten-bubble scenes, no normalized exact-line overlap with the 240 previously evaluated sources. Input schema as in [Lite V2](README.md). Neither outputs nor grades are used as training targets.

```powershell
python -B research/lite_v3.py --model $gguf --source $standard $setC --out $run
# After independent blind assessment has written votes.json under $run:
python -B research/audit_lite_v3.py --source $standard $setC --root $run
```

The blind assessor presents each 40-bubble group to three AI judges separately. Each row contains the role-tagged Japanese source and both unnamed outputs. A/B order alternates by scene and judge. Scores per bubble: 0 for missing, materially incorrect or invented content, 1 for a translation that needs editing, 2 for faithful, publishable Vietnamese. Take the median per bubble, multiply the mean by five. AI judges can disagree or share systematic errors. This is not human certification.

Private `votes.json` is an array of objects with group, judge (0–2), sha (SHA-256 of the presented ballot), A and B (original anonymous grades), direct and context (arrays of 40 unmasked integers matching the originals). The auditor reconstructs every ballot, checks hashes, verifies the denominator, and writes `comparison.csv` plus an aggregate `scores.json`. See [auditor](audit_lite_v3.py) for exact formatting. Preserve the private inputs alongside outputs for reproducibility. No line-level answers are published.

Each standalone candidate must reach **224/320** on the full set and **56/80** on C before release consideration, without rounding. The gate also checks for missing outputs and pins model, code and input identities. No automatic release from a computed grade. Evaluate the two profiles independently. If both qualify, prioritize context for quality and direct for speed, not the higher holdout grade. Otherwise use only the qualifying profile.

## Execution notes

The 160-bubble and set C runs took 106.68 and 27.82 seconds for direct, and 599.45 and 143.08 seconds for context, excluding model load. Direct produced structurally valid output on all 21 blocks. Six context blocks fell back to direct after generation failed structural validation. Context also leaked bracketed role labels into 21 rendered lines (11 standard, 10 C). These lines are included exactly as generated and were **not** post-edited. No placeholders were found. Structural validation alone is not an adequacy score.

The runner dependencies (`protocol.py`, `runner.py`, `local_llm.py`) match Git revision `79bcce3d62bd44f86c08e8448045324e0ae96aac` after newline normalization. The observed `llama-server.exe` SHA-256 is `8f3d4c007ce18d85ceb1258030510c4270a4a6d4cc6273a29ac348d4a580f9a9` (Vulkan, RTX 4060 Laptop). The blind workflow script digest is `fc2e72aec305fae173b0f598854f83cddc02cc2ef1fb79cdc249fcb18368c2a3`.

[Results on C](lite-v3-scores.json): direct 5.5625 / 3.75, context 5.0 / 4.0 on 160 / C (40). Neither is eligible.

## V4 · lower compression, separate set D

[Qwen3.5 4B Q8_0](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q8_0.gguf), 4,482,403,488 bytes. Same 160 sources, new independently written set D (40 bubbles, no normalized exact-line overlap with the previous 280 sources). This experiment compares direct translation with a second profile which generates an English gloss locally and provides it to the same GGUF alongside the Japanese text and Vietnamese roles. The gloss is not an answer key. Only the Vietnamese output is scored. Both profiles disable thinking. The structure validator now removes exact copied source role prefixes and rejects other leading bracket labels. The same grade thresholds and eligibility rules apply; there is no combined score across profiles or rounds.

```powershell
python -B research/lite_v4.py --model $qwen --source $standard $setD --out $v4run
python -B research/audit_lite_v3.py --candidate v4 --source $standard $setD --root $v4run
```

Execution: direct took 65.27 seconds on 160 and 15.02 seconds on D. Context took 135.21 and 33.01 seconds respectively. On 10 of the 21 blocks the auxiliary step failed structural validation (7 gloss and 3 rendering failures), so the direct fallback was used. 97/200 final strings differed across profiles. No missing lines. Workflow SHA-256: `22e57615d76ed06f1a67c3f7cb47d1d0fe6d7d0eadc4c2c0762234cd9d41ccfc`.

[Results on D](lite-v4-scores.json): direct 4.09375 / 5.0, context 4.84375 / 5.0 on 160 / D (40). Neither is eligible.

## V5 · E4B QAT with an English intermediate

Use the same E4B QAT file as [V2](README.md), not a new adapter. Both variants generate a scene-level English translation with a 512-token budget on E4B, and then render the dialogue in Vietnamese with explicit speaker roles. The `direct` slot uses the English intermediate as the source for the second pass, while `context` also provides the original Japanese. Invalid intermediate results retry without thinking, then fall back to Japanese; invalid rendered blocks retry with the original direct prompt on E4B. Both profiles are frozen before scoring. The same original 160 and a separate 40 (set E) are evaluated. E has no normalized exact source overlap with the previous 320 sources. Compare profiles within a round, not absolute scores across different holdouts.

```powershell
python -B research/lite_v5.py --model $e4b --source $standard $setE --out $v5run
python -B research/audit_lite_v3.py --candidate v5 --source $standard $setE --root $v5run
```

[Results on E](lite-v5-scores.json): English pivot 5.59375 / 5.5, Japanese plus English 6.84375 / 6.625 on 160 / E. Both filled all slots without retries. The latter scored 219/320 and 53/80, missing the minimum by 5 and 3 points, respectively.

## V6 · independent drafts on E4B

Both profiles produce a local English gloss and a Japanese-to-Vietnamese draft. The `direct` profile uses these to rewrite the dialogue. The `context` profile also generates the V5 bilingual version, then edits the two drafts in context with a 640-token budget when the two drafts differ. A malformed edit falls back to the bilingual draft. The renderers never receive judge feedback. Same E4B model as V2 and V5; no external model or LoRA. The separately authored F set has 40 bubbles with no normalized exact-line overlap with the earlier 360 sources. Grade the two full pipelines separately with the original scoring rule. Workflow SHA-256: `20d0e988044c2b08b6a8ad465e57623e2506a092c6afab3415b621a53ab64a91`.

```powershell
python -B research/lite_v6.py --model $e4b --source $standard $setF --out $v6run
python -B research/audit_lite_v3.py --candidate v6 --source $standard $setF --root $v6run
```

[Results on F](lite-v6-scores.json): rewrite 6.4375 / 6.375, dual-draft editor 6.34375 / 6.625. All 21 blocks in both profiles were structurally valid. The second profile took 529.34 seconds for 160 bubbles compared with 290.28 seconds for rewrite. Neither is eligible.

## V7 · fixed training examples on E4B

An in-context experiment, not a weight update. Both variants start with the V5 bilingual procedure plus two fixed four-line scenes from `data/train_teacher_v1.jsonl` (`jvr7-v1-piano`, `jvr7-v1-snow`). The context variant also tracks speaking roles during English generation, allocates a larger thinking budget and adds register guidance. A copied example is rejected and retried without demonstrations. Same dual rule and fresh source set G, using no grade data in prompts. Measure each complete profile, with no manual selection of individual lines.

```powershell
python -B research/lite_v7.py --model $e4b --source $standard $setG --out $v7run
python -B research/audit_lite_v3.py --candidate v7 --source $standard $setG --root $v7run
```

[Results on G](lite-v7-scores.json): examples 6.71875 / 6.25, examples plus role tracking 6.3125 / 6.125 on 160 / G. No missing outputs or format retries. Neither profile passed.

## V8 · reasoning on both passes

Same E4B QAT and English gloss as V5. Restore the bilingual rendering prompt without any demonstrations. Allocate a second reasoning budget to the **Vietnamese rendering**: `direct` uses up to 1024 tokens per block of up to 10 bubbles; `context` uses 640 per target window of up to 5, with previous dialogue and up to two subsequent Japanese lines available as context. Invalid results retry without thinking. No changes to the grading criteria. H is an independent 40-bubble set with no exact normalized overlap with the preceding 440 sources. Workflow SHA-256: `f5dde4ced629969c9090b7b02df403b9c866e2eb0f4ffcafab2d574f67fee72b`.

```powershell
python -B research/lite_v8.py --model $e4b --source $standard $setH --out $v8run
python -B research/audit_lite_v3.py --candidate v8 --source $standard $setH --root $v8run
```

[Results on H](lite-v8-scores.json): full block 6.46875 / 7.125, short window 6.34375 / 6.375. The full block met the fresh threshold by one raw point, but fell short of the standard threshold by 17. Neither profile qualified.

## V9 · semantic reranking before evaluation

Fixed policies choose among four E4B translations at inference, with no access to grades or reference translations. Both policies share identical generations and a scene-level English gloss. The direct policy uses similarity to the Japanese source and English gloss with light surface-form checks. The conservative policy also uses agreement between options and a bonus for retaining the bilingual draft. They are graded separately; they do not select from scored trials. Both use the same elapsed time because the shared pass returns both at once. This is not fine-tuning. High embedding similarity can still hide negation, omitted details and wrong agency.

Resources: [multilingual E5 small](https://huggingface.co/Xenova/multilingual-e5-small/tree/761b726dd34fb83930e26aab4e9ac3899aa1fa78) and [multilingual MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42). E4B GGUF 4,215,695,776 bytes plus ONNX and tokenizer resources 262,672,711 bytes = **4,478,368,487 bytes**. This budget measures model assets only, not installed runtime libraries, RAM or VRAM. The hashes and exact filenames are pinned in [lite_semantics.py](lite_semantics.py). Both resource pairs must be in the normal HF Hub cache. Tested offline with tokenizers 0.22.2, NumPy 2.5.4 and ONNX Runtime 1.31.1. I is a new 40-bubble set, no normalized overlap with the previous 480. Workflow digest: `03829461a81e2c4aafd762fd72451355eca0105297ade8593591d05a96bc4b76`.

```powershell
python -B research/lite_v9.py --model $e4b --source $standard $setI --out $v9run
python -B research/audit_lite_v3.py --candidate v9 --source $standard $setI --root $v9run
```

[Results on I](lite-v9-scores.json): semantic 6.65625 / 5.125, conservative 6.65625 / 5.25. Both shared 392.89 seconds on the standard set and 97.12 seconds on I. They disagreed on 82 out of 200 choices. All 21 blocks returned complete candidates. Neither profile qualified.

## Decision across rounds C–I

No profile passed both gates. V5 bilingual is the closest on both sets in its own round, at 219/320 and 53/80. V8 full-block was the only one to clear its new holdout, but had just 207/320 on the standard set. Never pool these results or combine scores from distinct systems. The standard benchmark has now been used repeatedly for development; the observed maximum is subject to selection effects. Do not treat small differences between rounds as verified improvements or draw conclusions about English translation. No desktop change or new adapter was released. A future weight-training run needs its own validation data and a fresh, frozen acceptance test. The final data preparation run excluded 13 scenes and retained 906 bubbles (106 Japanese and 42 English scenes); no weights were trained in these trials.
