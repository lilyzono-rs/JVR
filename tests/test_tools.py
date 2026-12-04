"""Unit tests for tools/import_lzp.py, import_corpus.py, distill_free.py, and merge_and_export_gguf.py."""

import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from manga_data import json_object
from tools.distill_free import distill_scene
from tools.import_corpus import group_pairs_into_scenes, is_clean_pair
from tools.import_lzp import extract_dpo_pairs, lzp_to_scene
from tools.merge_and_export_gguf import build_gguf_commands


def _write_lzp(path: Path, pages: list[dict]):
    manifest = {"app": "Lilyzono", "version": 2, "pages": pages}
    with ZipFile(path, "w") as archive:
        archive.writestr("project.json", json.dumps(manifest, ensure_ascii=False))


class ToolsTests(unittest.TestCase):
    def test_import_lzp_and_dpo_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            draft_path = tmp_dir / "draft.lzp"
            proof_path = tmp_dir / "proof.lzp"

            _write_lzp(draft_path, [
                {
                    "name": "001.png",
                    "entries": [
                        {
                            "ja": "行くぞ",
                            "translation": "Tôi đi đây",
                            "kind": "dialogue",
                            "panel": {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 0.5},
                        },
                        {
                            "ja": "ドン",
                            "translation": "Đoàng",
                            "kind": "free_text",
                            "panel": {"left": 0.5, "top": 0.5, "right": 1.0, "bottom": 1.0},
                        },
                    ],
                },
                {
                    "name": "002.png",
                    "entries": [
                        {"ja": "わかった", "translation": "Hiểu rồi", "kind": "dialogue"},
                    ],
                },
            ])
            _write_lzp(proof_path, [
                {
                    "name": "001.png",
                    "entries": [
                        {
                            "ja": "行くぞ",
                            "translation": "Đi thôi nào",
                            "kind": "dialogue",
                            "panel": {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 0.5},
                        },
                        {
                            "ja": "ドン",
                            "translation": "RẦM",
                            "kind": "free_text",
                            "panel": {"left": 0.5, "top": 0.5, "right": 1.0, "bottom": 1.0},
                        },
                    ],
                },
                {
                    "name": "002.png",
                    "entries": [
                        {"ja": "わかった", "translation": "Hiểu rồi", "kind": "dialogue"},
                    ],
                },
            ])

            scene = lzp_to_scene(proof_path, scene_id="lzp-test", guide="Xưng tớ - cậu")
            self.assertEqual(scene["id"], "lzp-test")
            self.assertEqual(scene["pages"][0]["sfx"], [1])
            self.assertEqual(scene["pages"][0]["panels"], [[0], [1]])
            self.assertEqual(scene["pages"][0]["vi"], ["Đi thôi nào", "RẦM"])

            pairs = extract_dpo_pairs(draft_path, proof_path, style="lilyzono")
            # Only page 1 was edited; page 2 is unchanged so it should not emit a DPO pair.
            self.assertEqual(len(pairs), 1)
            self.assertEqual(json.loads(pairs[0]["chosen"]), {"B001": "Đi thôi nào", "B002": "RẦM"})
            self.assertEqual(json.loads(pairs[0]["rejected"]), {"B001": "Tôi đi đây", "B002": "Đoàng"})

    def test_corpus_filtering_and_grouping(self):
        self.assertTrue(is_clean_pair("おはよう", "Chào buổi sáng"))
        self.assertFalse(is_clean_pair("おはよう", "Chào おはよう"))
        self.assertFalse(is_clean_pair("おはよう", "你好"))
        self.assertFalse(is_clean_pair("12345", "12345"))

        pairs = [(f"テスト{i}", f"Thử nghiệm {i}") for i in range(5)]
        scenes = group_pairs_into_scenes(pairs, bubbles_per_page=2, pages_per_scene=2)
        self.assertEqual(len(scenes), 2)
        self.assertEqual(len(scenes[0]["pages"]), 2)
        self.assertEqual(scenes[1]["pages"][0]["ja"], ["テスト4"])

    def test_distill_scene_retries_and_validates(self):
        raw_scene = {
            "id": "raw-1",
            "guide": "Xưng tớ - cậu",
            "glossary": {"聖紋": "Thánh Ấn"},
            "pages": [
                {"ja": ["聖紋が光った"]},
                {"ja": ["すごいな"]},
            ],
        }
        calls = {"count": 0}

        def fake_caller(messages):
            calls["count"] += 1
            user_payload = json.loads(messages[-1]["content"])
            if user_payload["B001"] == "聖紋が光った":
                return json_object({"B001": "Thánh Ấn phát sáng rồi"})
            # First attempt leaks kana, second attempt succeeds
            if calls["count"] == 2:
                return json_object({"B001": "Tuyệt quá な"})
            return json_object({"B001": "Tuyệt quá đi"})

        distilled = distill_scene(raw_scene, fake_caller, style="lilyzono")
        self.assertEqual(calls["count"], 3)
        self.assertEqual(distilled["pages"][0]["vi"], ["Thánh Ấn phát sáng rồi"])
        self.assertEqual(distilled["pages"][1]["vi"], ["Tuyệt quá đi"])

    def test_build_gguf_commands(self):
        cmds = build_gguf_commands(
            Path("runs/merged"),
            Path("runs/gguf"),
            "Hy-MT3-7B-Manga-Ja-Vi",
            Path("llama.cpp"),
            ["Q4_K_M", "Q8_0"],
        )
        self.assertEqual(len(cmds), 3)
        self.assertTrue(cmds[0][1].endswith("convert_hf_to_gguf.py"))
        self.assertEqual(cmds[1][-1], "Q4_K_M")
        self.assertEqual(cmds[2][-1], "Q8_0")


if __name__ == "__main__":
    unittest.main()
