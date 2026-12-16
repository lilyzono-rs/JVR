"""Local Qwen2.5 + Mini GGUF adapter. Compare two decoders with identical weights."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.mini_compare import translate
from jvr7.local_llm import Local
from mini_checkpoint import sha256_file


def grammar(keys):
    # Constrain keys and order; allow Vietnamese, digits, spaces and punctuation, but no Han/kana.
    pairs = [json.dumps(json.dumps(k)) + ' ":" ws value' for k in keys]
    return ('root ::= "{" ws ' + ' ws "," ws '.join(pairs) + ' ws "}"\n'
            r'ws ::= [ \t\n]{0,4}' '\n'
            r'value ::= "\"" char+ "\""' '\n'
            r'char ::= [^"\\\x00-\x1f\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\ufffd] | "\\" ["\\/]')


def request(runtime, messages, mode):
    body = dict(model='JVR', messages=messages, temperature=0.0, max_tokens=256, stream=False,
                seed=4126, repeat_penalty=1.15 if mode == 'alpha' else 1.0, repeat_last_n=8192)
    if mode == 'precision':
        body['grammar'] = grammar(json.loads(messages[-1]['content']))
    result = runtime.request('/v1/chat/completions', body)['choices'][0]
    return result['message'].get('content') or ''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['base', 'adapter', 'input', 'out']:
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--mode', choices=['alpha', 'precision', 'both'], default='both')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    scenes = json.loads(args.input.read_text(encoding='utf-8'))
    data = dict(inputs_sha256=sha256_file(args.input), adapter_sha256=sha256_file(args.adapter),
                base_sha256=sha256_file(args.base), seconds={})
    with Local(args.base, adapter=args.adapter) as runtime:
        runtime.start()
        active = runtime.request('/lora-adapters')
        if len(active) != 1 or active[0]['scale'] != 1:
            raise RuntimeError('Expected one active adapter at scale 1')
        print('LoRA active, scale 1', flush=True)
        def generate(batch, mode):
            return [request(runtime, msgs, mode) for msgs in batch]
        for mode in (('alpha', 'precision') if args.mode == 'both' else [args.mode]):
            start = time.monotonic()
            data[mode] = translate(scenes, generate, mode)
            data['seconds'][mode] = round(time.monotonic()-start, 2)
            print(mode, data['seconds'][mode], 'seconds', flush=True)
    with args.out.open('x', encoding='utf-8') as out:
        json.dump(data, out, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
