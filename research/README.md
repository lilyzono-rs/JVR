# JVR 7 Lite V2 — research only

Both experiments use the same 4,215,695,776-byte [E4B QAT GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF/tree/8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265), SHA-256 `df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3`. No adapter or remote translation service is used. This does not add a profile to the release app, change `jvr7/quality.py`, include weights, or distribute test dialogue.

## Method

Python 3.11+ and a `llama-server` build with Gemma 4 and reasoning budget support are required for generation; scoring uses the standard library. Use a source-only UTF-8 JSON array with one object per scene: `group`, `glossary` (e.g. `凪=Nagi`), and `text` (one `[speaker/listener] Japanese line` per bubble, no blank lines). No scene summaries, reference translations or grades are provided to the model. Generation refuses to overwrite its outputs.

```powershell
python -B research/lite_v2.py --model $gguf --source $input160 --out lite160.json
python -B research/lite_v2.py --model $gguf --source $setA --out lite40.json
python -B research/lite_v2.py --model $gguf --source $setB --out control40.json
python -B research/lite_lex.py --model $gguf --archive $jmZip --source $input160 --out dict160.json
python -B research/lite_lex.py --model $gguf --archive $jmZip --source $setB --out dict40.json
python -B research/score_lite.py votes.json
python -B research/score_lite.py lex_votes.json
```

**V2.** Group up to ten bubbles per block within a scene, injecting relevant names and up to two previous context lines. Use the same GGUF and up to 512 reasoning tokens to review linguistically risky blocks. Invalid edits fall back to the draft, with bounded splitting on structural failure. The draft shares prior context and failure recovery with the reviewed version. It is not an independent rerun of the historical Lite baseline.

**Lex.** Longest exact phrase lookup with kanji and at most two English senses, ignoring glossary names. Single translation pass with a different instruction and a 640-token reasoning budget, falling back to V2 on malformed output. This tests a package of changes, not the effect of the dictionary in isolation. The external archive is [JMdict English, scriptin JSON 3.6.2, 2026-12-15](https://github.com/scriptin/jmdict-simplified/releases/download/3.6.2%2B20261215195728/jmdict-eng-3.6.2%2B20261215195728.json.zip). The script verifies its SHA-256; no dictionary is bundled. JMdict is the property of the [Electronic Dictionary Research and Development Group](https://www.edrdg.org/), used under [its licence](https://www.edrdg.org/edrdg/licence.html).

**Grading.** Three blind AI passes per group of 40 bubbles. Swap A/B by scene and judge, present source, roles and names alongside both renderings, and unmask grades before scoring. Each entry of the local votes array has `group` (old40/new40/fresh40/unseen40/holdout40), `judge` (0, 1, 2), `draft` and `review` (40 integers each). In round 1 these are the intermediate draft and final V2. In round 2 these slots hold final V2 and Lex respectively. A severe error or missing translation scores 0, a usable line needing editing 1, a publishable translation 2. Take the median per bubble, then multiply the mean by five. Separate AI passes are not human review or independent model families. Scores can vary when evaluating identical output against a new comparator.

**Decision rule.** At least 224/320 on the full benchmark AND 56/80 on the independently authored holdout. No cherry-picking individual bubbles, pooling sets, or rounding to pass. The two rounds have different holdouts; compare candidates within a round. Both holdouts are now spent. Scores are Japanese to Vietnamese only.

## Future adapter data

`python -B research/prepare_lite_sft.py --benchmarks $input160 $setA $setB --output scenes.jsonl` creates bilingual chat examples, not trained weights. Exclude a whole scene if any normalized source line matches a supplied benchmark or validation line. This detects exact matches after NFKC, case folding and whitespace removal, not paraphrases. Validate each target and preserve alignment by source key. The current export excludes 12 scenes, retaining 107 Japanese (668 bubbles) and 42 English (245 bubbles), including 16 previously curated teacher scenes. Never use benchmark predictions or votes for training.

## Results

Round 1: the draft scored 6.34375/10 on 160 and 6.125/10 on set A. Reviewed V2 scored **6.40625/10** and **6.125/10** respectively, below both gates. All 200 slots were filled. Review changed 16 bubbles: four improved, two declined and ten retained the same median. The historical 6.0625 on 160 was a different grading session, not the paired control. V2 had 28 severe errors on 160, versus 23 for historical Lite Fast; the higher mean alone does not establish a safer translation engine.

Round 2: paired regrading gave the unchanged V2 control 6.71875 on 160 and 6.75 on set B. Lex scored **6.34375** and **6.375**, 0.375 lower on both sets. Lex filled every slot, using hints in 20/21 blocks without fallback. Compared with V2, 22 bubbles improved, 36 declined and 142 tied. The regraded V2 score on 160 is not a further improvement to the engine. Neither approach qualifies; keep production unchanged. See [aggregate grades, hashes and scene timing](lite-scores.json). Timing excludes loading the archive and GGUF.
