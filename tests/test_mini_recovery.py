"""Offline tests: real notebook data preparation, fake GPU subprocesses and Hub."""
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import manga_data
import mini_checkpoint as ck

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = next((ROOT / 'notebooks').glob('04*.ipynb'))
CELLS = [''.join(cell['source']) for cell in json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_local_directory_is_not_a_mount(self):
        (self.root / 'MyDrive').mkdir()
        with self.assertRaises(RuntimeError):
            ck.require_mount(self.root)

    def test_restore_checks_marker_config_and_content(self):
        saved, target = self.root / 'saved', self.root / 'out'
        for name in ck.ADAPTER_FILES:
            (self.root / name).write_bytes(b'valid')
        folder = ck.snapshot(saved, 'key', self.root, ck.ADAPTER_FILES)
        self.assertFalse(ck.restore(saved, 'other', target, ck.ADAPTER_FILES))
        self.assertFalse(ck.restore(saved, 'key', target, [ck.WEIGHTS]))
        (folder / ck.WEIGHTS).write_bytes(b'wrong')
        self.assertFalse(ck.restore(saved, 'key', target, ck.ADAPTER_FILES))
        (folder / ck.WEIGHTS).write_bytes(b'valid')
        (folder / 'complete.json').unlink()
        self.assertFalse(ck.restore(saved, 'key', target, ck.ADAPTER_FILES))
        ck.snapshot(saved, 'key', self.root, ck.ADAPTER_FILES)
        self.assertTrue(ck.restore(saved, 'key', target, ck.ADAPTER_FILES))
        with self.assertRaises(FileExistsError):
            ck.restore(saved, 'key', target, ck.ADAPTER_FILES)

    def test_invalid_page_has_fixed_denominators(self):
        kwargs = dict(source={'a': 'Sun', 'b': 'Sun'}, glossary={'Sun': 'Mặt Trời'},
                      checks={'must_contain_any': [['chị']], 'must_not_contain': ['you']})
        for text in ['bad', '{}', '{"a":"x","b":"y"}']:
            result = manga_data.validate_translation(text, **kwargs)
            self.assertEqual((result['glossary_total'], result['cue_total']), (2, 2))
            if not result['parsed']:
                self.assertEqual(result['cue_hits'], 0)

    def test_oversized_turn_skip_is_opt_in(self):
        tree = ast.parse((ROOT / 'train.py').read_text(encoding='utf-8'))
        names = {'_trim_history_to_fit', 'TurnTooLongError', '_encode_turn', 'sft_examples_from_jsonl'}
        tree.body = [node for node in tree.body if getattr(node, 'name', None) in names]
        env = dict(Path=Path, json=json, chat_ids=lambda _, msgs: list(''.join(m['content'] for m in msgs)))
        exec(compile(tree, 'train.py', 'exec'), env)
        path = self.root / 'sft.jsonl'
        path.write_text(''.join(json.dumps({'messages': [{'role': 'user', 'content': 'a' * length},
                                                         {'role': 'assistant', 'content': 'b'}]}) + '\n'
                                for length in [12, 1]), encoding='utf-8')
        with self.assertRaises(env['TurnTooLongError']):
            env['sft_examples_from_jsonl'](None, path, 4)
        self.assertEqual(len(env['sft_examples_from_jsonl'](None, path, 4, True)), 1)

    def test_sft_restore_and_dpo_cannot_replace_export(self):
        os.chdir(self.root)
        self.addCleanup(os.chdir, ROOT)
        calls = []
        row = dict(valid_pages=1, clean_pages=1, pages=1, cjk_leak_pages=0, covered_balloons=2,
                   balloons=2, cue_hits=1, cue_total=1, glossary_hits=0, glossary_total=0)
        report = dict(row, by_lang={'ja': row, 'en': row}, results=[])

        def adapter(path):
            path.mkdir(parents=True)
            for name in ck.ADAPTER_FILES:
                (path / name).write_text(path.name, encoding='utf-8')

        def fake_gpu(cmd):
            calls.append(cmd)
            if cmd[1] == '-c':
                ast.parse(cmd[2])
                return
            if cmd[1].endswith('run_dpo.py'):
                ast.parse(Path(cmd[1]).read_text(encoding='utf-8'))
                adapter(Path(cmd[1]).parent / 'adapter')
                return
            out = Path(cmd[cmd.index('--output') + 1])
            out.mkdir()
            if '--train-only' in cmd:
                adapter(out / 'adapter')
                adapter(out / 'adapter-best')
                history = [{'step': 50, 'eval_loss': 1.1}, {'step': 100, 'eval_loss': 1.5}]
                (out / 'training.json').write_text(json.dumps(dict(steps=100, eval_loss_history=history)))
                (out / 'base-eval.json').write_text(json.dumps(report))
            elif '--eval-only' in cmd:
                (out / 'eval-only.json').write_text(json.dumps(dict(report, valid_pages=0)))
            else:
                best = Path(cmd[cmd.index('--adapter') + 1])
                self.assertEqual(best.name, 'adapter-best')
                d = dict(report, adapter_sha256=ck.sha256_file(best / ck.WEIGHTS))
                (out / 'adapter-eval.json').write_text(json.dumps(d))

        hub = MagicMock()
        hub.HfApi.return_value.model_info.return_value.sha = 'pinned'
        env = dict(Path=Path, sys=sys, os=os, TRAINER_REV='test', PRECISION='bf16', GRAD_ACCUM=4,
                   MAX_LENGTH=1280, LORA_R=16, LORA_ALPHA=32, DPO_BATCH=2, DPO_GRAD_ACCUM=4,
                   MOUNT_GOOGLE_DRIVE=False, DRIVE_BACKUP_DIR=self.root / 'backup', run_logged=fake_gpu)
        with patch.dict(sys.modules, {'torch': MagicMock(), 'huggingface_hub': hub}), redirect_stdout(io.StringIO()):
            for _ in range(2):
                for i in range(3, 8):
                    exec(CELLS[i], env)
                self.assertEqual(env['selection']['step'], 50)
                self.assertEqual(len(calls), 2)  # second run restores both stages
                self.assertEqual(len(env['curated_train']), 161)
            augmented_key = env['sft_key']
            exec(CELLS[3], env)
            env['USE_TEACHER_V1'] = False
            exec(CELLS[4], env)
            self.assertEqual(len(env['curated_train']), 145)
            self.assertNotEqual(env['sft_key'], augmented_key)
            self.assertEqual(len(calls), 4)
            env['RUN_DPO'] = True
            exec(CELLS[5], env)
            self.assertEqual(env['final_eval_json'].parent.name, 'selected-eval')
            self.assertIn('adapter-best', env['merge_sft_code'])
            self.assertNotIn('DPO_MERGED', CELLS[7])
            with self.assertRaises(RuntimeError):
                exec(CELLS[7].replace("REVIEWED_SFT = ''", "REVIEWED_SFT = 'bad'"), env)
