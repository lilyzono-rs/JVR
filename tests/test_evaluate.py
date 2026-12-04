"""Unit tests for evaluate.py with mock endpoints across Koharu & Lilyzono styles."""

import json
import unittest

from evaluate import evaluate, format_markdown_summary
from manga_data import Page, Scene, json_object, lilyzono_keys, remap_keys


class EvaluateTests(unittest.TestCase):
    def _sample_scenes(self):
        return [
            Scene(
                id="mock-scene",
                guide="Xưng tớ - cậu",
                glossary={"蒼穹石": "Lam Khung Thạch"},
                pages=[
                    Page(
                        {"1": "蒼穹石だ", "2": "ドン"},
                        {"1": "Là Lam Khung Thạch", "2": "RẦM"},
                        sfx_keys=("2",),
                    ),
                    Page(
                        {"1": "すごいな"},
                        {"1": "Tuyệt thật đấy"},
                    ),
                ],
            )
        ]

    def test_evaluate_koharu_and_lilyzono(self):
        scenes = self._sample_scenes()

        def mock_koharu(messages):
            user_obj = json.loads(messages[-1]["content"])
            if user_obj.get("1") == "蒼穹石だ":
                return json_object({"1": "Là Lam Khung Thạch", "2": "RẦM"})
            return json_object({"1": "Tuyệt thật đấy"})

        report_k = evaluate(scenes, mock_koharu, style="koharu")
        self.assertEqual(report_k["valid_pages"], 2)
        self.assertEqual(report_k["strict_pass_pages"], 2)
        self.assertEqual(report_k["exact_reference_matches"], 3)
        self.assertEqual(report_k["glossary_hits"], 1)
        self.assertEqual(report_k["glossary_total"], 1)

        def mock_lilyzono(messages):
            user_obj = json.loads(messages[-1]["content"])
            self.assertIn("B001", user_obj)
            if user_obj.get("B001") == "蒼穹石だ":
                return json_object({"B001": "Là Lam Khung Thạch", "B002": "RẦM"})
            return json_object({"B001": "Tuyệt thật đấy"})

        report_l = evaluate(scenes, mock_lilyzono, style="lilyzono")
        self.assertEqual(report_l["valid_pages"], 2)
        self.assertEqual(report_l["strict_pass_pages"], 2)
        self.assertEqual(report_l["covered_balloons"], 3)

        combined = {
            "model": "mock-model",
            "styles": {"koharu": report_k, "lilyzono": report_l},
        }
        md = format_markdown_summary(combined)
        self.assertIn("| koharu | 2/2 | 2/2 |", md)
        self.assertIn("| lilyzono | 2/2 | 2/2 |", md)


if __name__ == "__main__":
    unittest.main()
