import unittest
from unittest.mock import Mock, patch
import tempfile
from pathlib import Path
import hashlib
import json
from research import lite_v3 as lite, audit_lite_v3 as audit


def runtime(*texts):
    server = Mock()
    server.request.side_effect = [{'choices':[{'message':{'content':t}, 'finish_reason':'stop'}]} for t in texts]
    return server


class LiteCandidateTests(unittest.TestCase):
    def test_fallback_and_scene_reset(self):
        llm = runtime('bad', '1| Vâng.', '1| Đi thôi!')
        engine = lite.Engine(llm, 'context')
        self.assertEqual(engine.translate('はい。\n\n行こう！'), 'Vâng.\n\nĐi thôi!')
        self.assertEqual([x['profile'] for x in engine.trace], ['context','direct','context'])
        self.assertNotIn('Vâng', str(llm.request.call_args))

    def test_split_and_preserve_failed_slot(self):
        engine = lite.Engine(runtime('bad', '1| Đi thôi.', '1| だめ'), 'direct')
        self.assertEqual(engine.translate('行こう。\nだめ。'), 'Đi thôi.\n'+lite.FAIL)

    def test_invalid_profile_and_size(self):
        with self.assertRaises(ValueError):
            lite.Engine(Mock(), 'v2')
        with self.assertRaises(ValueError):
            lite.verify(__file__)
        with patch.object(lite, 'SIZE', Path(__file__).stat().st_size):
            with self.assertRaises(ValueError):
                lite.verify(__file__)

    def test_terms_and_roles(self):
        rows = [lite.split_line('[em/anh] 春が来た。')]
        for profile in lite.PROFILES:
            content = lite.prompt(rows, {'春':'Haru','冬':'Fuyu'}, profile, [str(i) for i in range(3)])[1]['content']
            self.assertIn('Haru', content)
            self.assertNotIn('Fuyu', content)
            self.assertIn('anh', content)
            self.assertTrue(content.startswith('Previous dialogue for context only (do not translate):\n1\n2\n'))

    def test_audit_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sources, votes = [], []
            for i, groups in enumerate((audit.GROUPS[:4],audit.GROUPS[4:])):
                src = root/f'set{i}.json'
                sources.append(src)
                src.write_text(json.dumps([dict(group=g,text='\n'.join(['テスト']*40)) for g in groups]), encoding='utf8')
                rows = []
                for g in groups:
                    output = dict(lines=['Thử.']*40, seconds=1, trace=[])
                    rows.append(dict(group=g,direct=output,context=output))
                    ballot = '\n'.join(['Scene 1; names: ']+[f'{j:02} テスト │ A: Thử. │ B: Thử.' for j in range(1,41)])
                    for j in range(3):
                        votes.append(dict(group=g,judge=j,A=[2]*40,B=[2]*40,direct=[2]*40,context=[2]*40,sha=hashlib.sha256(ballot.encode()).hexdigest()))
                pred = dict(inputs_sha256=lite.digest(src), model_sha256=lite.SHA, code_sha256=lite.digest(lite.__file__), outputs=rows)
                (root/f'set{i}.pred.json').write_text(json.dumps(pred), encoding='utf8')
            path = root/'votes.json'
            path.write_text(json.dumps(votes),encoding='utf8')
            report = audit.audit(sources,root)
            self.assertTrue(report['context']['passes_both'])
            self.assertEqual(report['direct']['total160']['n'],160)
            votes[1]['A'][0] = 1
            path.write_text(json.dumps(votes),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'decoding'):
                audit.audit(sources,root)
            votes[1]['A'][0] = 2
            votes[0]['sha'] = 'invalid'
            path.write_text(json.dumps(votes),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'bound'):
                audit.audit(sources,root)

    def test_safe_cells(self):
        self.assertEqual(audit.safe(' =1+1'), "' =1+1")
        self.assertEqual(audit.safe(1), 1)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.hashes = ['a'*64, 'b'*64]
        self.report = dict(model_sha256=lite.SHA, model_bytes=lite.SIZE,
                           code_sha256='c'*64, votes_sha256='d'*64,
                           total160=dict(inputs_sha256=self.hashes[0], outputs_sha256='e'*64),
                           holdout40=dict(inputs_sha256=self.hashes[1], outputs_sha256='f'*64),
                           context=dict(passes_both=True,
                               total160=dict(n=160, grade=7, critical=0, needs_edit=96, publishable=64, failed=0),
                               holdout40=dict(n=40, grade=7, critical=0, needs_edit=24, publishable=16, failed=0)))

    def eligible(self):
        from research.lite_gate import approved
        return approved(self.report, lite.SHA, lite.SIZE, 'c'*64, self.hashes)

    def test_must_pass_both(self):
        self.assertEqual(self.eligible(), {'context':(7, 7)})
        row = self.report['context']['holdout40']
        row.update(needs_edit=25, publishable=15, grade=6.875)
        self.assertFalse(self.eligible())
        row.update(grade=7)
        self.assertFalse(self.eligible())

    def test_fail_closed(self):
        self.report['context']['total160']['failed'] = 1
        self.assertFalse(self.eligible())
        self.report['code_sha256'] = '0'*64
        with self.assertRaises(ValueError):
            self.eligible()


class QwenTrialTests(unittest.TestCase):
    def test_english_is_intermediate_only(self):
        from research import lite_v4 as q
        server = runtime('1| Wait.', '1| [em] Chờ em với!')
        eng = q.Engine(server, 'context')
        self.assertEqual(eng.translate('[em/anh] 待って！'), 'Chờ em với!')
        payload = server.request.call_args.args[1]
        self.assertIn('Wait.', payload['messages'][1]['content'])
        self.assertIn('待って！', payload['messages'][1]['content'])
        self.assertEqual([s['profile'] for s in eng.trace], ['gloss', 'context'])

    def test_invalid_gloss_does_not_leak(self):
        from research import lite_v4 as q
        eng = q.Engine(runtime('1| はい', '1| Vâng.'), 'context')
        self.assertEqual(eng.translate('はい'), 'Vâng.')
        self.assertEqual([s['profile'] for s in eng.trace], ['gloss', 'direct'])

    def test_do_not_accept_spurious_labels(self):
        from research import lite_v4 as q
        eng = q.Engine(runtime('1| [anh] Được.'), 'direct')
        self.assertEqual(eng.translate('[em/chị] はい'), lite.FAIL)
        with self.assertRaises(ValueError):
            q.verify(__file__)


class E4BBridgeTests(unittest.TestCase):
    def test_english_bridge_and_dual_source(self):
        from research import lite_v5 as e
        for profile in e.PROFILES:
            server = runtime('1| Are you coming?', '1| [em] Anh đi không?')
            engine = e.Engine(server, profile)
            self.assertEqual(engine.translate('[em/anh] 行く？'), 'Anh đi không?')
            text = server.request.call_args.args[1]['messages'][-1]['content']
            self.assertIn('Are you coming?', text)
            self.assertEqual('行く？' in text, profile=='context')
            self.assertEqual(engine.trace[0]['budget'], 512)

    def test_bridge_failure_uses_source(self):
        from research import lite_v5 as e
        server = runtime('bad', 'bad', '1| Vâng.')
        engine = e.Engine(server,'direct')
        self.assertEqual(engine.translate('はい。'), 'Vâng.')
        self.assertIn('はい。', server.request.call_args.args[1]['messages'][-1]['content'])
        with self.assertRaises(ValueError):
            e.verify(__file__)


class E4BEditorTests(unittest.TestCase):
    def test_editor_sees_two_translations(self):
        from research import lite_v6 as e
        server = runtime('1| Hurry!', '1| Mau!', '1| Nhanh lên!', '1| Mau lên!')
        engine = e.Engine(server, 'context')
        self.assertEqual(engine.translate('急いで！'), 'Mau lên!')
        req = server.request.call_args.args[1]
        for term in ('Hurry!', 'Mau!', 'Nhanh lên!', '急いで！'):
            self.assertIn(term, req['messages'][1]['content'])
        self.assertEqual(req['reasoning_budget_tokens'], 640)

    def test_invalid_editor_keeps_valid_bilingual_version(self):
        from research import lite_v6 as e
        server = runtime('1| Hurry!', '1| Mau!', '1| Nhanh lên!', '1| [role] Mau lên!')
        self.assertEqual(e.Engine(server,'context').translate('急いで！'), 'Nhanh lên!')

    def test_agreeing_drafts_skip_editor(self):
        from research import lite_v6 as e
        server = runtime('1| Hurry!', '1| Nhanh!', '1| Nhanh!')
        self.assertEqual(e.Engine(server,'context').translate('急いで！'), 'Nhanh!')
        self.assertEqual(server.request.call_count, 3)

    def test_direct_rewrite(self):
        from research import lite_v6 as e
        server = runtime('1| Hurry!', '1| Nhanh!', '1| Nhanh lên!')
        self.assertEqual(e.Engine(server,'direct').translate('急いで！'), 'Nhanh lên!')
        self.assertEqual(server.request.call_count, 3)


class StyleTests(unittest.TestCase):
    def test_fixed_examples_from_training_only(self):
        from research import lite_v7 as e
        data = lite.ROOT/'data/train_teacher_v1.jsonl'
        pairs = [(jp,vi) for scene in map(json.loads,data.read_text('utf8').splitlines())
                 if scene['id'] in ('jvr7-v1-piano','jvr7-v1-snow') for p in scene['pages']
                 for jp,vi in zip(p['ja'],p['vi'],strict=True)]
        self.assertEqual(list(e.DEMO), pairs)

    def test_reject_copied_example(self):
        from research import lite_v7 as e
        server = runtime('1| Hurry!', '1| '+e.DEMO[0][1], '1| Mau!')
        self.assertEqual(e.Engine(server,'context').translate('急いで！'), 'Mau!')
        self.assertEqual(server.request.call_count, 3)


class BilingualReasoningTests(unittest.TestCase):
    def test_two_languages_have_separate_budgets(self):
        from research import lite_v8 as e
        server = runtime('1| Hurry!', '1| Nhanh lên!')
        engine = e.Engine(server, 'direct')
        self.assertEqual(engine.translate('急いで！'), 'Nhanh lên!')
        self.assertEqual([s['budget'] for s in engine.trace],[512,1024])
        self.assertIn('Vietnamese',server.request.call_args.args[1]['reasoning_budget_message'])

    def test_subwindows_keep_adjacent_context(self):
        from research import lite_v8 as e
        gloss = '\n'.join(f'{i}| Yes.' for i in range(1,7))
        first = '\n'.join(f'{i}| Vâng.' for i in range(1,6))
        server = runtime(gloss,first,'1| Đi thôi!')
        result = e.Engine(server,'context').translate('はい。\n'*5+'行こう！')
        self.assertEqual(result,'Vâng.\n'*5+'Đi thôi!')
        self.assertIn('行こう！',server.request.call_args_list[1].args[1]['messages'][-1]['content'])
        self.assertIn('Vâng.',server.request.call_args.args[1]['messages'][-1]['content'])

    def test_retry_preserves_japanese(self):
        from research import lite_v8 as e
        server = runtime('1| Yes.', '1| [role] Bad.', '1| Vâng.')
        self.assertEqual(e.Engine(server,'direct').translate('はい。'), 'Vâng.')
        self.assertIn('はい。',server.request.call_args.args[1]['messages'][-1]['content'])


class SemanticChoiceTests(unittest.TestCase):
    def test_encoder_budget_and_integrity(self):
        from research import lite_v9 as e
        self.assertEqual(e.SIZE,4478368487)
        self.assertLess(e.SIZE,4_500_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'models--org--name/snapshots/test/demo'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                e.semantic.paths(('org/name','test',('demo',3,'0'*64)),root)

    def test_choice_is_reference_free(self):
        from research import lite_v9 as e
        rows = [lite.split_line('歩く。')]
        candidates = [['Tàu hỏa.'],['Đi bộ.'],None]
        def sim(src, text):
            return float(text=='Đi bộ.')
        for flag in (False,True):
            self.assertEqual(e.choose(rows,{},['Walk.'],candidates,sim,flag), ['Đi bộ.'])
            self.assertEqual(e.choose(rows,{},None,[[lite.FAIL]],sim,flag), [lite.FAIL])

    def test_both_policies_share_generation(self):
        from research import lite_v9 as e
        runtime1 = runtime('1| Walk.', '1| Đi bộ.', '1| Đi bộ.', '1| Đi bộ.', '1| Đi bộ.')
        match = Mock()
        match.similarities.return_value = lambda a,b:1.
        engine = e.Engine(runtime1,'direct',match)
        out = engine.both('歩く。\n\n')
        self.assertEqual(out,dict(direct=['Đi bộ.',''],context=['Đi bộ.','']))
        self.assertEqual(runtime1.request.call_count,5)
        match.similarities.assert_called_once()
