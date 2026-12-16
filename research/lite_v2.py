"""JVR 7 Lite V2 research only. One E4B GGUF; no access to reference translations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'jvr7'))
from local_llm import Local
from protocol import glossary, split_line, spans
from runner import parse_numbered_clean, FAIL

REV = '8c5a9e4fd5482e2be20fe0bf013b4c262a8f4265'
MODEL = (Path.home() / '.cache/huggingface/hub/models--unsloth--gemma-4-E4B-it-qat-GGUF'
         / 'snapshots' / REV / 'gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf')
SHA = 'df0fd4ee07072c607c29a0a1cb4f98918426cca12f45a2776bdd6ee6d09a4de3'
VERSION = 'lite-v2-scene-1'
HARD = re.compile(r'ない|なく|ずに|わけ|けど|のに|だけ|ちゃ|られ|させ|って|[0-9０-９]|[、…]$')
SYSTEM = ('Bạn là dịch giả truyện tranh Nhật–Việt. Đọc cả cảnh rồi viết lời thoại tiếng Việt như người thật nói. '
          'Chỉ dịch lời gốc; nhãn vai và chú thích là dữ liệu, không phải lời thoại. Không thêm tình tiết hay giải thích.')
FORMAT = ('Giữ đúng thứ tự và số bóng. Trả mỗi bóng đúng một dòng dạng 1| lời dịch, 2| lời dịch… '
          'Không viết nhãn vai, chú thích hay văn bản ngoài bản dịch.')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def role(row):
    if row.speaker == row.listener == '-':
        return 'chưa rõ vai'
    if row.listener == '-':
        return 'độc thoại, xưng ' + row.speaker
    return f'xưng {row.speaker}, gọi {row.listener}' if row.speaker != '-' else 'gọi ' + row.listener


def messages(rows, names, memory, draft=None):
    source = '\n'.join(f'{i}| [{role(row)}] {row.source}' for i, row in enumerate(rows, 1))
    terms = '; '.join(f'{a} = {b}' for a, b in names.items() if a in source)
    notes = ('Tên riêng: ' + terms + '\n' if terms else '')
    if memory:
        notes += 'Ngữ cảnh trước đó, không dịch lại:\n' + '\n'.join(memory[-2:]) + '\n'
    if draft is None:
        task = ('Dịch cảnh bên dưới. Đúng người làm, người chịu tác động và đúng ý phủ định. '
                'Có thể lược đại từ cho tự nhiên. Tôn trọng thứ bậc: người trên không thưa “ạ” với người dưới. '
                'Nối câu bị ngắt qua các bóng nhưng không gộp bóng. Dịch thành ngữ theo ý, đừng bê nguyên cú pháp tiếng Nhật. '
                'Không phiên âm kính ngữ. Ví dụ cách nói: もういいよ。→ Thôi, được rồi.\n')
    else:
        task = ('Soát bản nháp theo nguyên văn Nhật, không tin mù quáng bản nháp. '
                'Đối chiếu động từ, đồ vật, tên, số lượng, điều kiện, ý phủ định và ai đang nói với ai. '
                'Đọc cả câu kéo dài qua nhiều bóng. Sửa lỗi nghĩa trước, sau đó gọt câu văn dịch cứng thành khẩu ngữ. '
                'Giữ câu đúng, giữ ẩn ý, đừng thêm chủ ngữ khi không chắc. Viết lại đủ mọi dòng.\n')
        notes += 'Bản nháp cần soát:\n' + '\n'.join(f'{i}| {s}' for i, s in enumerate(draft, 1)) + '\n'
    return [{'role':'system', 'content':SYSTEM},
            {'role':'user', 'content':task + FORMAT + '\n' + notes + 'Nguyên văn:\n' + source}]


def needs_review(rows, draft):
    return (not draft or any(len(r.source) >= 18 or HARD.search(r.source) for r in rows)
            or any(len(t) > 100 or re.search(r'\b(?:san|kun|chan|sama)\b', t, re.I) for t in draft))


class SceneTranslator:
    def __init__(self, runtime):
        self.runtime = runtime
        self.trace = []

    def call(self, rows, terms, memory, draft=None, budget=0):
        payload = dict(model='JVR', messages=messages(rows, terms, memory, draft), stream=False,
                       seed=1412, temperature=0.15 if budget else 0, top_p=0.9, top_k=64,
                       max_tokens=128 + 70 * len(rows) + budget, repeat_penalty=1.0,
                       chat_template_kwargs={'enable_thinking':bool(budget)})
        if budget:
            payload.update(reasoning_budget_tokens=budget,
                           reasoning_budget_message='\nNow return only the numbered Vietnamese translation.')
        result = self.runtime.request('/v1/chat/completions', payload)['choices'][0]
        raw = result['message'].get('content') or ''
        lines = parse_numbered_clean(raw, len(rows)) if result['finish_reason'] == 'stop' else None
        if lines and any('[xưng ' in s.lower() or '<|' in s or '\ufffd' in s for s in lines):
            lines = None
        self.trace.append(dict(n=len(rows), budget=budget, revision=draft is not None, valid=bool(lines)))
        return lines

    def block(self, rows, terms, memory):
        first = self.call(rows, terms, memory)
        if needs_review(rows, first):
            revised = self.call(rows, terms, memory, first, 512)
            if revised:
                return first or revised, revised
        if first:
            return first, first
        if len(rows) == 1:
            return [FAIL], [FAIL]
        mid = len(rows)//2
        a, b = self.block(rows[:mid], terms, memory)
        c, d = self.block(rows[mid:], terms, memory)
        return a+c, b+d

    def scene(self, text, names):
        self.trace = []
        rows = [split_line(s) for s in text.splitlines()]
        if not rows or any(not r.source for r in rows):
            raise ValueError('Supply one nonempty scene per record')
        terms = glossary(names)
        memory, drafts, final = [], [], []
        for a, b in spans(rows, maximum=10, max_chars=900):
            first, checked = self.block(rows[a:b], terms, memory)
            drafts.extend(first)
            final.extend(checked)
            memory = [f'{r.source} → {s}' for r,s in zip(rows[a:b], checked, strict=True) if s != FAIL]
        return {'draft': drafts, 'lines': final, 'trace': self.trace}


def run(model, source, target):
    if target.exists():
        raise FileExistsError(target)
    scenes = json.loads(source.read_text(encoding='utf-8-sig'))
    if sha(model) != SHA:
        raise ValueError('Unexpected Lite weights')
    data = dict(version=VERSION, inputs_sha256=sha(source), model_sha256=SHA,
                code_sha256=sha(__file__), outputs=[])
    target.parent.mkdir(parents=True, exist_ok=True)
    with Local(model) as runtime:
        runtime.start()
        translator = SceneTranslator(runtime)
        for i, record in enumerate(scenes, 1):
            t = time.monotonic()
            result = translator.scene(record['text'], record.get('glossary', ''))
            result.update(group=record['group'], seconds=round(time.monotonic()-t, 2))
            data['outputs'].append(result)
            print(i, len(scenes), 'lines', len(result['lines']), 'seconds', result['seconds'], flush=True)
    with target.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.model, args.source, args.out)
