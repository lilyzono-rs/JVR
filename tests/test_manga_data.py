"""Unit tests for manga_data.py dual prompts, corpora, and strict validators."""

import json
from pathlib import Path
import unittest

from manga_data import (
    HISTORY_PAGES,
    Page,
    ROOT,
    SYSTEM,
    json_object,
    koharu_keys,
    lilyzono_keys,
    parse_translation,
    prompt_for,
    read_corpus,
    remap_keys,
    system_for,
    training_corpus,
    validate_translation,
)


class MangaDataTests(unittest.TestCase):
    def test_existing_training_corpus_backward_compatible(self):
        train, eval_set = training_corpus()
        self.assertEqual(len(train), 10)
        self.assertEqual(len(eval_set), 4)
        self.assertEqual(sum(len(s.pages) for s in train), 30)
        self.assertEqual(sum(len(s.pages) for s in eval_set), 12)

    def test_extended_corpus_disjoint_and_valid(self):
        train, eval_set = read_corpus(
            [ROOT / "data/train.jsonl", ROOT / "data/train_extended.jsonl"],
            [ROOT / "data/eval.jsonl", ROOT / "data/eval_extended.jsonl"],
        )
        self.assertEqual(len(train), 30)
        self.assertEqual(len(eval_set), 12)
        for scene in train + eval_set:
            for page in scene.pages:
                check = validate_translation(
                    json_object(page.vi),
                    page.ja,
                    glossary=scene.glossary,
                )
                self.assertTrue(check["ok"], f"{scene.id}: {check['errors']}")
                self.assertEqual(check["warnings"], [], f"{scene.id}: {check['warnings']}")

    def test_koharu_keys_and_prompt_default_compatibility(self):
        self.assertEqual(koharu_keys(3), ["1", "2", "3"])
        self.assertEqual(koharu_keys(10)[0], "01")
        self.assertEqual(lilyzono_keys(3), ["B001", "B002", "B003"])

        train, _ = training_corpus()
        scene = train[0]
        messages = prompt_for(scene.pages[2].ja, scene.pages[:2])
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM})
        self.assertEqual(len(messages), 1 + 2 * HISTORY_PAGES + 1)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertIn('"1"', messages[-1]["content"])

    def test_lilyzono_prompt_metadata_and_history_char_cap(self):
        page1 = Page({"1": "あ", "2": "い"}, {"1": "A", "2": "B"})
        page2 = Page(
            {"1": "ドン", "2": "行くぞ", "3": "待て"},
            {"1": "RẦM", "2": "Đi thôi", "3": "Đợi đã"},
            sfx_keys=("1",),
            panels=(("1", "2"), ("3",)),
        )
        messages = prompt_for(
            page2.ja,
            [page1],
            style="lilyzono",
            guide="A xưng tớ - cậu",
            glossary={"蒼穹石": "Lam Khung Thạch"},
            sfx_keys=page2.sfx_keys,
            panels=page2.panels,
        )
        sys_prompt = messages[0]["content"]
        self.assertIn("Panel grouping (reading order): Panel 1: B001, B002; Panel 2: B003", sys_prompt)
        self.assertIn("Off-bubble sound effects or scene text keys: B001", sys_prompt)
        self.assertIn("[Chapter recurring terms]\n蒼穹石 → Lam Khung Thạch", sys_prompt)
        self.assertIn("[Hard Constraint] Names, terms and forms of address:\nA xưng tớ - cậu", sys_prompt)
        self.assertEqual(json.loads(messages[1]["content"]), {"B001": "あ", "B002": "い"})
        self.assertEqual(json.loads(messages[-1]["content"]), {"B001": "ドン", "B002": "行くぞ", "B003": "待て"})

        # Test character budget cap truncates older history
        big_history = [Page({"1": "あ" * 1200}, {"1": "a" * 1200}) for _ in range(4)]
        capped = prompt_for({"1": "テスト"}, big_history, style="lilyzono", history_chars=2600)
        # Only 1 history exchange fits under 2600 chars (system + 2 history + current = 4 messages)
        self.assertEqual(len(capped), 4)

    def test_system_for_koharu_with_guide(self):
        sys_txt = system_for("koharu", guide="Giu nguyen ten", glossary={"星": "Sao"})
        self.assertTrue(sys_txt.startswith(SYSTEM))
        self.assertIn("Giu nguyen ten", sys_txt)
        self.assertIn("- 星 -> Sao", sys_txt)

    def test_validators_catch_all_failure_modes(self):
        source = {"B001": "行くぞ", "B002": "蒼穹石だ"}
        # Valid fenced JSON
        fenced = '```json\n{"B001": "Đi thôi", "B002": "Là Lam Khung Thạch đấy"}\n```'
        ok_res = validate_translation(fenced, source, glossary={"蒼穹石": "Lam Khung Thạch"})
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["glossary_hits"], 1)
        self.assertEqual(ok_res["glossary_total"], 1)
        self.assertIn("wrapped_in_markdown_fence", ok_res["warnings"])
        # Original strict parse_translation keeps rejecting markdown fences
        self.assertIsNone(parse_translation(fenced, source))

        # Duplicate key
        dup = '{"B001": "A", "B001": "B", "B002": "C"}'
        self.assertFalse(validate_translation(dup, source)["ok"])

        # Kana leakage
        kana = '{"B001": "Đi thôi ぞ", "B002": "Lam Khung Thạch"}'
        kana_res = validate_translation(kana, source)
        self.assertFalse(kana_res["ok"])
        self.assertFalse(kana_res["kana_free"])

        # CJK Han leakage
        cjk = '{"B001": "Đi thôi 行く", "B002": "Lam Khung Thạch"}'
        cjk_res = validate_translation(cjk, source)
        self.assertFalse(cjk_res["ok"])
        self.assertFalse(cjk_res["cjk_free"])

        # Echo detection
        prev_src = {"B001": "おはよう", "B002": "寒いね"}
        prev_tr = {"B001": "Chào buổi sáng", "B002": "Lạnh quá nhỉ"}
        echoed = '{"B001": "Chào buổi sáng", "B002": "Lạnh quá nhỉ"}'
        echo_res = validate_translation(
            echoed,
            source,
            previous_source=prev_src,
            previous_translation=prev_tr,
        )
        self.assertFalse(echo_res["ok"])
        self.assertFalse(echo_res["echo_free"])

        # Repetition loop
        loop = '{"B001": "aaaaaaaaaaaaaaa", "B002": "Lam Khung Thạch"}'
        loop_res = validate_translation(loop, source)
        self.assertFalse(loop_res["ok"])
        self.assertFalse(loop_res["repetition_free"])


if __name__ == "__main__":
    unittest.main()
