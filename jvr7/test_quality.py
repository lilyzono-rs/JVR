import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import quality


class QualityTests(unittest.TestCase):
    def test_release_matches_160_scores(self):
        data = json.loads(quality.MANIFEST.read_text(encoding='utf8'))
        self.assertEqual(list(data['variants']), ['jvr_7'])
        scores_path = quality.MANIFEST.parent / data['benchmark']
        totals = json.loads(scores_path.read_text(encoding='utf8'))['v2']['total']
        options = quality.profiles()
        self.assertEqual(list(options), ['g4_think768', 'g4_fast'])
        for key, variant in [('think', 'g4_think768'), ('fast', 'g4_fast')]:
            record = totals[key]
            self.assertEqual(record['n'], 160)
            self.assertEqual(record['grade'], 5*(2*record['publishable']+record['editing'])/160)
            self.assertEqual(options[variant]['score'], record['grade'])
            self.assertGreaterEqual(record['grade'], 7)

    def test_cutoff_and_missing_grades(self):
        spec = dict(sha256=quality.MODEL_SHA, bytes=quality.MODEL_BYTES)
        with self.assertRaises(ValueError):
            quality.approved_profiles(spec)
        spec['benchmark_ai_blind'] = dict(total160_fast=6.999, total160_think768=7)
        self.assertEqual(list(quality.approved_profiles(spec)), ['g4_think768'])
        with self.assertRaises(ValueError):
            quality.approved_profiles(dict(spec, sha256='0'*64))

    def test_reject_retired_or_modified_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / 'renamed.gguf'
            f.write_bytes(b'good')
            with self.assertRaises(ValueError):
                quality.verify_model(f, 'mini_mt')
            with self.assertRaises(ValueError):
                quality.verify_model(f, 'g4_fast')
            with patch.object(quality, 'MODEL_BYTES', 4), patch.object(quality, 'MODEL_SHA', hashlib.sha256(b'good').hexdigest()), patch.object(quality, 'allowed_modes', return_value=['g4_fast']):
                self.assertEqual(quality.verify_model(f, 'g4_fast'), f.resolve())
                f.unlink()
                f.write_bytes(b'fake')
                with self.assertRaises(ValueError):
                    quality.verify_model(f, 'g4_fast')
