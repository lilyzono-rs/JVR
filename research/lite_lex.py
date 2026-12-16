"""Single-pass contextual translation with optional English senses from a local JMdict archive."""
import argparse
import json
from pathlib import Path
import re
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import lite_v2 as base

DICT_SHA = '33e3d534d8d00eb3fafc3092c42d6fc89007ab6c7fc1d287e951bea7e2692ce2'
KANJI = re.compile('[一-鿿]')


def dictionary(path):
    if base.sha(path) != DICT_SHA:
        raise ValueError('Unexpected JMdict English archive')
    lex = {}
    # This pinned scriptin release stores one word per line. Avoid loading 200k JSON trees.
    with zipfile.ZipFile(path) as archive, archive.open('jmdict-eng-3.6.2.json') as stream:
        for line in stream:
            if not line.startswith(b'{"id":'):
                continue
            word = json.loads(line.rstrip(b',\r\n').removesuffix(b']'))
            for form in word['kanji']:
                text = form['text']
                if len(text) < 2 or form['tags'] or (text in lex and not form['common']):
                    continue
                senses = []
                for meaning in word['sense']:
                    applies = meaning['appliesToKanji']
                    if '*' not in applies and text not in applies:
                        continue
                    if set(meaning['misc']) & {'arch', 'obs', 'rare'}:
                        continue
                    if meaning['gloss']:
                        senses.append(meaning['gloss'][0]['text'])
                    if len(senses) == 2:
                        break
                if senses:
                    lex[text] = ' / '.join(senses)[:80]
    if len(lex) < 100000:
        raise ValueError('Dictionary import incomplete')
    return lex


def hints(rows, lex, names):
    hits = {}
    for row in rows:
        text = row.source
        i = 0
        while i < len(text):
            for end in range(min(len(text), i+12), i+1, -1):
                part = text[i:end]
                if part in names:
                    i = end
                    break
                if part in lex and KANJI.search(part):
                    hits[part] = lex[part]
                    i = end
                    break
            else:
                i += 1
    return '; '.join(f'{k}: {v}' for k, v in list(hits.items())[:20])


class LexTranslator(base.SceneTranslator):
    def __init__(self, runtime, lex):
        super().__init__(runtime)
        self.lex = lex

    def block(self, rows, terms, memory):
        chat = base.messages(rows, terms, memory)
        notes = hints(rows, self.lex, terms)
        chat[1]['content'] = (
            'Hãy đọc trọn cảnh trước khi dịch. Tự xác định ai làm gì cho ai, ai nghe thấy gì, '
            'điều kiện, thời điểm và sắc thái câu nói. Khi tiếng Nhật lược chủ ngữ, đừng tự gán hành động cho người nói. '
            'Lời thoại cần gọn, mượt và đúng giọng nhân vật như truyện Việt. Giữ nguyên chỗ ngắt và phần bỏ lửng.\n'
            + ('Gợi ý từ điển Anh, có thể sai ngữ cảnh, chỉ tham khảo nghĩa phù hợp: ' + notes + '\n' if notes else '')
            + chat[1]['content'])
        payload = dict(model='JVR', messages=chat, stream=False, seed=1412, temperature=.15,
                       top_p=.9, top_k=64, repeat_penalty=1., max_tokens=896+75*len(rows),
                       chat_template_kwargs={'enable_thinking':True}, reasoning_budget_tokens=640,
                       reasoning_budget_message='\nNow write only the numbered idiomatic Vietnamese dialogue.')
        result = self.runtime.request('/v1/chat/completions', payload)['choices'][0]
        raw = result['message'].get('content') or ''
        lines = base.parse_numbered_clean(raw, len(rows)) if result['finish_reason'] == 'stop' else None
        if lines and any('[xưng ' in s.lower() or '<|' in s or '\ufffd' in s for s in lines):
            lines = None
        self.trace.append(dict(n=len(rows), budget=640, valid=bool(lines), hint_chars=len(notes)))
        if not lines:
            # Use the original validated, bounded fallback, not recursive lexical retries.
            fallback = base.SceneTranslator(self.runtime)
            _, lines = fallback.block(rows, terms, memory)
            self.trace.extend(fallback.trace)
        return lines, lines


def run(model, source, target, archive):
    if target.exists():
        raise FileExistsError(target)
    if base.sha(model) != base.SHA:
        raise ValueError('Unexpected weights')
    records = json.loads(source.read_text('utf-8-sig'))
    lex = dictionary(archive)
    data = dict(version='lite-lex-1', inputs_sha256=base.sha(source), model_sha256=base.SHA,
                code_sha256=base.sha(__file__), base_sha256=base.sha(base.__file__),
                dictionary_sha256=DICT_SHA, outputs=[])
    with base.Local(model) as runtime:
        runtime.start()
        translator = LexTranslator(runtime, lex)
        for i, scene in enumerate(records, 1):
            start = time.monotonic()
            result = translator.scene(scene['text'], scene.get('glossary', ''))
            del result['draft']
            result.update(group=scene['group'], seconds=round(time.monotonic()-start, 2))
            data['outputs'].append(result)
            print(i, len(records), len(result['lines']), result['seconds'], flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=base.MODEL)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.source, args.out, args.archive)
