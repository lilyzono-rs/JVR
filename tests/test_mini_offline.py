import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from jvr7.local_llm import Local

from scripts.mini_compare import blocks, translate
from scripts.mini_offline import grammar, request


class MiniOfflineTests(unittest.TestCase):
    def test_mini_uses_safe_cache_without_changing_jvr7(self):
        for adapter in (None, Path(__file__)):
            with patch('jvr7.local_llm.find_server', return_value='test'), \
                    patch('jvr7.local_llm.subprocess.run') as devices, \
                    patch('jvr7.local_llm.subprocess.Popen') as start, \
                    patch.object(Local, 'request', return_value={'status': 'ok'}):
                devices.return_value.stdout = b'Vulkan1: NVIDIA GPU'
                start.return_value.poll.return_value = None
                with Local(Path(__file__), adapter=adapter) as runtime:
                    runtime.start()
                args = start.call_args.args[0]
                self.assertEqual(args[args.index('--flash-attn') + 1], 'off' if adapter else 'on')
                self.assertEqual('--lora' in args, bool(adapter))
                for option in ('-ctk', '-ctv'):
                    self.assertEqual(args[args.index(option) + 1], 'f16' if adapter else 'q8_0')

    def test_blocks_preserve_order(self):
        for length in range(1, 61):
            values = list(range(length))
            parts = list(blocks(values))
            self.assertEqual(sum(parts, []), values)
            self.assertTrue(all((length == 1 or len(part) >= 2) and len(part) <= 4 for part in parts))

    def test_retry_flagged_only(self):
        scenes = [{'group': 'test', 'text': '[em/anh] こんにちは'},
                  {'group': 'test', 'text': '[anh/em] ありがとう'}]
        generate = Mock(side_effect=[['{"B001":"你好"}', '{"B001":"Cảm ơn em."}'],
                                     ['{"B001":"Chào anh."}']])
        result = translate(scenes, generate, 'precision')
        self.assertEqual(result[0]['lines'], ['Chào anh.'])
        self.assertEqual(result[1]['lines'], ['Cảm ơn em.'])
        self.assertEqual(len(generate.call_args_list[-1].args[0]), 1)

    def test_invalid_preserves_slots(self):
        result = translate([{'group': 'test', 'text': '一\n二'}], lambda *_: ['{}'], 'alpha')
        self.assertEqual(result[0]['lines'], ['', ''])
        self.assertTrue(result[0]['trace'][0]['issues'])

    def test_ordered_grammar_for_precision_only(self):
        server = Mock()
        server.request.return_value = {'choices': [{'message': {'content': '{}'}}]}
        source = {'B001': '一', 'B002': '二'}
        msgs = [{'role': 'user', 'content': json.dumps(source)}]
        request(server, msgs, 'alpha')
        self.assertNotIn('grammar', server.request.call_args.args[1])
        request(server, msgs, 'precision')
        body = server.request.call_args.args[1]
        self.assertEqual(body['repeat_penalty'], 1.0)
        self.assertEqual(body['grammar'], grammar(source))
        self.assertLess(body['grammar'].index('B001'), body['grammar'].index('B002'))
