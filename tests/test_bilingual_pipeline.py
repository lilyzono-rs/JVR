import ast
import io
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import manga_data


class BilingualPipelineTests(unittest.TestCase):
    def test_curated_and_bilingual_corpora_disjoint(self):
        ja_train, ja_eval = manga_data.all_curated_corpus()
        self.assertEqual(len(ja_train), 110)
        self.assertEqual(len(ja_eval), 25)
        self.assertTrue(all(s.lang == "ja" for s in ja_train + ja_eval))

        bi_train, bi_eval = manga_data.all_bilingual_corpus()
        self.assertEqual(len(bi_train), 145)
        self.assertEqual(len(bi_eval), 35)
        en_train = [s for s in bi_train if s.lang == "en"]
        en_eval = [s for s in bi_eval if s.lang == "en"]
        self.assertEqual(len(en_train), 35)
        self.assertEqual(len(en_eval), 10)

    def test_curated_en_vi_references_pass_all_validators(self):
        for rel in ("data/train_en_vi.jsonl", "data/eval_en_vi.jsonl"):
            scenes = manga_data.read_scenes(ROOT / rel)
            for scene in scenes:
                self.assertEqual(scene.lang, "en")
                prev_src = prev_tr = None
                for page in scene.pages:
                    raw = manga_data.json_object(page.vi)
                    chk = manga_data.validate_translation(
                        raw,
                        page.ja,
                        previous_source=prev_src,
                        previous_translation=prev_tr,
                        glossary=scene.glossary,
                        checks=page.checks,
                    )
                    self.assertTrue(chk["ok"], f"{scene.id}: {chk['errors']}")
                    self.assertEqual(chk["glossary_hits"], chk["glossary_total"], scene.id)
                    self.assertEqual(chk["cue_hits"], chk["cue_total"], scene.id)
                    prev_src, prev_tr = page.ja, page.vi

    def test_prompt_for_en_and_ja_styles(self):
        bi_train, _ = manga_data.all_bilingual_corpus()
        en_scene = next(s for s in bi_train if s.lang == "en")
        ja_scene = next(s for s in bi_train if s.lang == "ja")
        for style in ("koharu", "lilyzono", "jvr-v3"):
            en_msgs = manga_data.prompt_for(
                en_scene.pages[0].ja,
                [],
                style=style,
                lang=en_scene.lang,
                guide=en_scene.guide,
                glossary=en_scene.glossary,
            )
            self.assertEqual(en_msgs[-1]["role"], "user")
            self.assertNotIn("Japanese Pronoun", en_msgs[0]["content"])
            self.assertNotIn("そっち/こっち", en_msgs[0]["content"])

            ja_msgs = manga_data.prompt_for(
                ja_scene.pages[0].ja,
                [],
                style=style,
                lang=ja_scene.lang,
                guide=ja_scene.guide,
                glossary=ja_scene.glossary,
            )
            self.assertEqual(ja_msgs[-1]["role"], "user")

    def test_synthesize_dpo_pairs_bilingual(self):
        bi_train, _ = manga_data.all_bilingual_corpus()
        subset = [s for s in bi_train if s.lang == "en"][:5] + [s for s in bi_train if s.lang == "ja"][:5]
        pairs = manga_data.synthesize_dpo_pairs(subset, style="all", lock_pronouns=True, seed=7)
        self.assertGreater(len(pairs), 20)
        for row in pairs:
            self.assertNotEqual(row["chosen"], row["rejected"])
            json.loads(row["chosen"])
            json.loads(row["rejected"])

    def test_build_sft_jsonl_full_and_rotated(self):
        bi_train, _ = manga_data.all_bilingual_corpus()
        sample = [bi_train[0], next(s for s in bi_train if s.lang == "en")]
        total_pages = sum(len(s.pages) for s in sample)
        with tempfile.TemporaryDirectory() as tmp:
            full_path = Path(tmp) / "full.jsonl"
            full_stats = manga_data.build_sft_jsonl(sample, full_path, style="all", rotate_styles=False)
            self.assertEqual(full_stats["turns"], total_pages * 3)
            self.assertIn("ja", full_stats["by_lang"])
            self.assertIn("en", full_stats["by_lang"])

            rot_path = Path(tmp) / "rot.jsonl"
            rot_stats = manga_data.build_sft_jsonl(sample, rot_path, style="all", rotate_styles=True)
            self.assertEqual(rot_stats["turns"], total_pages)

    def test_mine_opus_moses_zip_en_and_ja(self):
        with tempfile.TemporaryDirectory() as tmp:
            en_zip = Path(tmp) / "en-vi.zip"
            en_lines = [
                "Sis, wait up for me!",
                "You left your bag upstairs again.",
                "Let's hurry before the rain starts.",
                "Grandma made warm tea for us.",
                "Hold onto my hand, little sister.",
                "Thank you so much, grandma!",
                "Ignore http://opensubtitles.org ads",
            ]
            vi_lines = [
                "Chị ơi, đợi em với nào!",
                "Em lại để quên cặp trên lầu rồi kìa.",
                "Chị em mình đi nhanh kẻo trời đổ mưa.",
                "Bà pha sẵn trà ấm cho tụi mình rồi.",
                "Cháu nắm chặt tay bà nhé.",
                "Cháu cảm ơn bà nhiều lắm ạ!",
                "Quảng cáo bỏ qua đi",
            ]
            with zipfile.ZipFile(en_zip, "w") as zf:
                zf.writestr("OpenSubtitles.en-vi.en", "\n".join(en_lines))
                zf.writestr("OpenSubtitles.en-vi.vi", "\n".join(vi_lines))

            out_jsonl = Path(tmp) / "mined_en.jsonl"
            stats = manga_data.mine_opus_moses_zip(
                en_zip, out_jsonl, src_lang="en", bubbles_per_page=2, pages_per_scene=1, max_scenes=10
            )
            self.assertGreater(stats["scenes"], 0)
            loaded = manga_data.read_scenes(out_jsonl)
            self.assertTrue(all(s.lang == "en" for s in loaded))

    def test_distill_script_dry_run_en_and_ja(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_in = Path(tmp) / "raw.jsonl"
            out_path = Path(tmp) / "out.jsonl"
            raw_in.write_text(
                json.dumps({"id": "sample-en", "lang": "en", "pages": [{"en": ["Sis, wait!", "Coming!"]}]}) + "\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts/distill_from_jvr7.py"), "--input", str(raw_in), "--output", str(out_path), "--dry-run"],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Anh → Việt", res.stdout)

    def test_qwen25_3b_notebook_ast_valid(self):
        nb_path = ROOT / "notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(line for line in cell["source"] if not line.lstrip().startswith(("!", "%")))
                ast.parse(src)


if __name__ == "__main__":
    unittest.main()
