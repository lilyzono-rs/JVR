"""Checks for the supplemental data and local generation route (no model required)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import manga_data as m
from scripts.distill_from_jvr7 import distill_scenes


class TeacherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / 'input.jsonl'
        self.dst = Path(tmp.name) / 'output.jsonl'
        self.record = {'id': 'test-one', 'lang': 'en', 'pages': [
            {'en': ['Is that blue?'], 'checks': {'must_contain_any': [['xanh']]}},
            {'en': ['It is Moon Ink.']}], 'glossary': {'Moon Ink': 'Mực Trăng'}}

    def generate(self, responses):
        self.src.write_text(json.dumps(self.record), encoding='utf-8')
        teacher = Mock()
        teacher.generate.side_effect = [{'B001': text} for text in responses]
        return distill_scenes(self.src, self.dst, teacher=teacher)

    def test_reject_partial_scene_and_resume_complete_only(self):
        self.assertEqual(self.generate(['Màu đỏ à?'])['rejected_pages'], 1)
        self.assertEqual(self.generate(['Màu xanh à?', 'Đó là mực.'])['kept_scenes'], 0)
        self.assertEqual(self.dst.read_text(), '')
        self.assertEqual(self.generate(['Màu xanh à?', 'Đó là Mực Trăng.'])['kept_scenes'], 1)
        self.assertEqual(self.generate([])['kept_scenes'], 0)
        scenes = m.read_scenes(self.dst)
        self.assertEqual(scenes[0].pages[0].checks, self.record['pages'][0]['checks'])
        m.check_teacher_scenes(scenes, *m.all_bilingual_corpus())
        self.record['pages'][0]['en'] = ['Is that green?']
        with self.assertRaisesRegex(ValueError, 'Changed source'):
            self.generate([])

    def test_block_validation_before_generation(self):
        _, validation = m.all_bilingual_corpus()
        held = next(s for s in validation if s.lang == 'en')
        self.record['pages'] = [{'en': ['  ' + text.upper() for text in held.pages[0].ja.values()]}]
        with self.assertRaisesRegex(ValueError, 'Validation page'):
            self.generate([])
        self.assertFalse(self.dst.exists())

    def test_reviewed_supplement(self):
        scenes = m.read_scenes(m.ROOT / 'data/train_teacher_v1.jsonl')
        m.check_teacher_scenes(scenes, *m.all_bilingual_corpus())
        for lang in ['ja', 'en']:
            self.assertEqual(sum(s.lang == lang for s in scenes), 8)
        pages = [p for s in scenes for p in s.pages]
        self.assertEqual((len(pages), sum(len(p.vi) for p in pages)), (32, 66))
        self.assertTrue(all(p.checks.get('must_contain_any') for p in pages))

    def test_reject_conflicting_languages(self):
        self.record['pages'][0]['ja'] = ['こんにちは']
        with self.assertRaisesRegex(ValueError, 'unambiguous'):
            self.generate([])

    def test_block_duplicate_pages_and_leakage_on_import(self):
        page = m.aligned_page(['A blue pen'], ['Bút màu xanh'])
        with self.assertRaisesRegex(ValueError, 'duplicate source'):
            m.check_teacher_scenes([m.Scene('new', [page, page])], [], [])
        bad = m.aligned_page(['A blue pen'], ['Bút màu 青'])
        with self.assertRaisesRegex(ValueError, 'cjk_han_leakage'):
            m.check_teacher_scenes([m.Scene('new', [bad])], [], [])
