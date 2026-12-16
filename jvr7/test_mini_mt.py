import unittest
from unittest.mock import Mock
from mini_mt import MiniMT, parse, make_prompt, natural_roles, FAIL
from protocol import split_line


class MiniTests(unittest.TestCase):
    def test_stable_keys(self):
        self.assertEqual(parse('1. Tớ về nhé.\n2. Ừ.', 2), ['Tớ về nhé.', 'Ừ.'])
        self.assertIsNone(parse('2. Sau\n1. Trước', 2))
        self.assertIsNone(parse('1. 味', 1))
        self.assertIsNone(parse('1. Có', 2))

    def test_guide_and_name(self):
        rows = [split_line('[chị/em] Nao, is that you?')]
        msg = make_prompt(rows, {'Nao':'Nao', 'Nan':'Other'}, 'en', 'en')
        self.assertIn('chị/em', msg)
        self.assertIn('Nao=Nao', msg)
        self.assertNotIn('Other', msg)

    def test_no_plural_rewrite(self):
        role = split_line('[em/anh] 私')
        self.assertEqual(natural_roles('Tôi đi.',role), 'Em đi.')
        self.assertEqual(natural_roles('Chúng tôi đi.',role), 'Chúng tôi đi.')
        self.assertEqual(natural_roles('Tôi đi.',split_line('私')), 'Tôi đi.')

    def test_retries_and_preserves_scenes(self):
        engine = MiniMT.__new__(MiniMT)
        engine.llm = Mock()
        engine.lang, engine.style, engine.trace = 'ja', 'en', []
        def response(text):
            return {'choices':[{'message':{'content':text}, 'finish_reason':'stop'}]}
        engine.llm.request.side_effect = [response(x) for x in ['a', 'b', '1. Chào', '2. lỗi', '1. Em', '猫', '猫']]
        self.assertEqual(engine.translate('こんにちは\n妹\n\n猫'), 'Chào\nEm\n\n' + FAIL)
        self.assertEqual(len(engine.trace), 7)
