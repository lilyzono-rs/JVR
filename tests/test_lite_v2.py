"""No model or GPU required; isolate research from production."""
import unittest
from unittest.mock import Mock
from research.lite_v2 import SceneTranslator, FAIL, messages, split_line, needs_review
from quality import allowed_modes


def fake(*replies):
    server = Mock()
    server.request.side_effect = [{'choices':[{'message':{'content':s}, 'finish_reason':'stop'}]} for s in replies]
    return SceneTranslator(server)


class LiteResearchTests(unittest.TestCase):
    def test_gate_requires_both_sets_and_complete_votes(self):
        from research.score_lite import score, GROUPS
        votes = [dict(group=g, judge=j, draft=[2]*40, review=[2]*40) for g in GROUPS for j in range(3)]
        for v in votes:
            if v['group'] == 'holdout40':
                v['review'] = [1]*40
        result = score(votes)
        self.assertTrue(result['draft']['passes_both'])
        self.assertFalse(result['review']['passes_both'])
        with self.assertRaises(ValueError):
            score(votes[:-1])
        votes[0]['draft'][0] = 3
        with self.assertRaises(ValueError):
            score(votes)

    def test_file_run_links_provenance_and_refuses_overwrite(self):
        from research import lite_v2 as lite
        from pathlib import Path
        import tempfile, json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root/'input.json', root/'out.json'
            source.write_text(json.dumps([dict(group='demo',text='そうだ。')]), encoding='utf8')
            server = fake('1| Ừ.').runtime
            with patch.object(lite, 'SHA', lite.sha(source)), patch.object(lite, 'Local') as local:
                local.return_value.__enter__.return_value = server
                lite.run(source, source, target)
                data = json.loads(target.read_text(encoding='utf8'))
                self.assertEqual(data['code_sha256'], lite.sha(lite.__file__))
                self.assertEqual(data['outputs'][0]['lines'], ['Ừ.'])
                with self.assertRaises(FileExistsError):
                    lite.run(source, source, target)

    def test_not_released(self):
        self.assertFalse(any('lite' in mode for mode in allowed_modes()))

    def test_reviewer_only_for_risky_input(self):
        self.assertFalse(needs_review([split_line('そうだ。')], ['Ừ.']))
        self.assertTrue(needs_review([split_line('そうじゃない。')], ['Ừ.']))
        engine = fake('1| Vâng.', '1| Không phải thế.')
        record = engine.scene('[em/anh] そうじゃない。', '')
        self.assertEqual(record['lines'], ['Không phải thế.'])
        self.assertEqual(record['draft'], ['Vâng.'])
        self.assertTrue(record['trace'][1]['revision'])
        self.assertEqual(record['trace'][1]['budget'], 512)

    def test_fallback_on_bad_revision(self):
        engine = fake('1| Chưa đâu.', '1| まだだよ。')
        self.assertEqual(engine.scene('まだ行かない。', '')['lines'], ['Chưa đâu.'])

    def test_split_preserves_missing_slot(self):
        engine = fake('bad', 'bad', '1| Chào.', 'bad', 'bad')
        self.assertEqual(engine.scene('こんにちは\nはい', '')['lines'], ['Chào.', FAIL])

    def test_hints_and_memory_are_bounded(self):
        msg = messages([split_line('[em/anh] 凪です。')], {'凪':'Nagi','春':'Haru'}, ['old','two','three'])[-1]['content']
        self.assertIn('Nagi', msg)
        self.assertNotIn('Haru', msg)
        self.assertIn('xưng em, gọi anh', msg)
        self.assertNotIn('old', msg)
        self.assertIn('two', msg)

    def test_lexical_match_prefers_longest_and_excludes_names(self):
        from research.lite_lex import hints
        lex = {'図書':'books', '図書館':'library', '大島':'island'}
        rows = [split_line('[em/anh] 大島さんは図書館にいる。'), split_line('図書館？')]
        self.assertEqual(hints(rows, lex, {'大島':'Oshima'}), '図書館: library')

    def test_lexical_pass_falls_back_on_truncated_output(self):
        from research.lite_lex import LexTranslator
        llm = Mock()
        llm.request.side_effect = [dict(choices=[dict(message={'content':'1| Partial'},finish_reason='length')]),
                                   dict(choices=[dict(message={'content':'1| Thư viện.'},finish_reason='stop')])]
        row = LexTranslator(llm, {'図書館':'library'}).scene('図書館。', '')
        self.assertEqual(row['lines'], ['Thư viện.'])
        self.assertEqual([call['valid'] for call in row['trace']], [False, True])
        payload = llm.request.call_args_list[0].args[1]
        self.assertIn('library', payload['messages'][1]['content'])

    def test_lexical_archive_hash_required(self):
        from research.lite_lex import dictionary
        with self.assertRaisesRegex(ValueError, 'JMdict'):
            dictionary(__file__)

    def test_threshold_uses_medians_without_rounding(self):
        from research.score_lite import score, GROUPS
        votes = [dict(group=g, judge=j, draft=[0]*40, review=[2]*16+[1]*24)
                 for g in GROUPS for j in range(3)]
        votes[-1]['review'] = [0]*40
        self.assertTrue(score(votes)['review']['passes_both'])
        votes[-2]['review'][0] = 1
        self.assertEqual(score(votes)['review']['holdout40']['grade'], 6.875)
        self.assertFalse(score(votes)['review']['passes_both'])

    def test_exclude_a_whole_training_scene_after_normalization(self):
        import json, tempfile
        from pathlib import Path
        from research.prepare_lite_sft import build, m
        train, _ = m.all_bilingual_corpus()
        first = train[0]
        line = next(iter(first.pages[0].ja.values()))
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp)/'bench.json', Path(tmp)/'train.jsonl'
            source.write_text(json.dumps([{'text':'[em/anh] ' + '　'.join(line)}]), encoding='utf8')
            report = build([source], out)
            self.assertEqual(report['skipped'][first.id], 'overlap')
            records = [json.loads(s) for s in out.read_text('utf8').splitlines()]
            self.assertNotIn(first.id, {s['id'] for s in records})
            self.assertEqual({s['lang'] for s in records}, {'ja', 'en'})
            for record in records:
                roles = [msg['role'] for msg in record['messages']]
                self.assertEqual(roles, ['system', 'user', 'assistant'])
                if record['lang'] == 'en':
                    self.assertFalse(any('Nhật' in msg['content'] for msg in record['messages'][:2]))
