"""Compact offline MT mode. No training references or external services."""
import re
from pathlib import Path
from local_llm import Local
from protocol import glossary, split_line, spans

MODEL_NAME = 'Hy-MT3-1.8B-Q8_0.gguf'
MODEL_SHA = '03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8'
REVISION = '02969629feae5b30a9c084179517a5de188f8862'
REPO = 'tencent/Hy-MT3-1.8B-GGUF'
FOREIGN = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\ufffd]')
FAIL = '[Không dịch được]'


def model_path():
    installed = Path(__file__).resolve().parent / 'models' / MODEL_NAME
    if installed.is_file():
        return installed
    cache = Path.home() / '.cache/huggingface/hub'
    cached = cache / ('models--' + REPO.replace('/', '--')) / 'snapshots' / REVISION / MODEL_NAME
    if cached.is_file():
        return cached
    raise FileNotFoundError(f'Không thấy {MODEL_NAME} trong models hoặc bộ nhớ đệm.')


def make_prompt(rows, terms, style, lang):
    text = '\n'.join(f'{i}. {r.source}' for i, r in enumerate(rows, 1))
    roles = '; '.join(f'{i}: {r.speaker}/{r.listener}' for i, r in enumerate(rows, 1)
                      if (r.speaker, r.listener) != ('-', '-'))
    names = '; '.join(f'{k}={v}' for k, v in terms.items() if k in text)
    if style in ('dialogue', 'context'):
        pronouns = '; '.join(f'{i}: xưng {r.speaker}, gọi {r.listener}' for i, r in enumerate(rows, 1)
                             if r.speaker != '-' and r.listener != '-')
        info = '\n'.join(s for s in [names, pronouns] if s)
        if style == 'dialogue':
            return (f'[Background Information]\n{info}\n\nPlease translate the following dialogue into '
                    'natural spoken Vietnamese based on the background information. '
                    'Keep each numbered line. Output only the translation.\n\n[Source Text]\n' + text)
        return (f'【背景信息】\n{info}\n\n请结合背景信息将以下漫画对白翻译成越南语，使用地道的越南语口语。'
                '请保留每行的数字编号，注意语气、否定和人称，不要翻译背景信息，只输出译文。\n\n【待翻译文本】\n' + text)
    if style == 'zh':
        source = '日语' if lang == 'ja' else '英语'
        hints = ('\n每行的第一人称/第二人称（-表示省略）：' + roles if roles else '')
        hints += ('\n人名和术语：' + names if names else '')
        return (f'【待翻译文本】\n{text}\n\n【翻译任务】\n将以上{source}漫画对话翻译成自然简洁的越南语。'
                '结合上下文，注意主语、否定和跨行衔接。保留行号，每行对应一行，只输出译文。' + hints)
    source = 'Japanese' if lang == 'ja' else 'English'
    hints = ('\nVietnamese pronouns by line (speaker/listener, - unspecified): ' + roles if roles else '')
    hints += ('\nNames and terms: ' + names if names else '')
    return (f'[Source Text]\n{text}\n\n[Translation Tasks]\nTranslate the {source} manga dialogue into '
            'concise, natural Vietnamese. Read all lines together. Preserve the line numbers and speaker roles.'
            + hints + '\nReturn only the numbered Vietnamese translation, one line per original.')


def parse(raw, n):
    lines = [x.strip() for x in raw.splitlines() if x.strip()]
    if len(lines) != n:
        return None
    out = []
    for i, line in enumerate(lines, 1):
        match = re.fullmatch(r'(\d+)[.)、:|]\s*(.*)', line)
        if match:
            if int(match[1]) != i:
                return None
            line = match[2].strip()
        elif n != 1:
            return None
        if not line or FOREIGN.search(line) or '<|' in line:
            return None
        out.append(line)
    return out


def natural_roles(line, row):
    # Only map isolated first-person pronouns. Never change plural references or names.
    if row.speaker not in ('em', 'anh', 'chị', 'con', 'bố', 'mẹ', 'cháu', 'ông', 'bà', 'tớ', 'ta'):
        return line
    def fix(match):
        if re.search(r'\b(chúng|bọn|tụi|hai|của nhà)\s+$', line[:match.start()], re.I):
            return match[0]
        return row.speaker.capitalize() if match[0][0].isupper() else row.speaker
    return re.sub(r'\b[Tt]ôi\b', fix, line)


class MiniMT:
    def __init__(self, model, style=None, lang='ja'):
        self.llm = Local(model, safe_kv=True)
        self.style = style or ('dialogue' if lang == 'ja' else 'en')
        self.lang = lang
        self.trace = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.llm.close()

    def block(self, rows, terms):
        n = len(rows)
        fallback = {'en':'zh', 'zh':'en', 'dialogue':'context', 'context':'dialogue'}
        for style in (self.style, fallback[self.style]):
            msg = make_prompt(rows, terms, style, self.lang)
            req = dict(model='JVR', messages=[{'role': 'user', 'content': msg}], temperature=0,
                       repeat_penalty=1.02, max_tokens=100+64*n, seed=1412, stream=False)
            choice = self.llm.request('/v1/chat/completions', req)['choices'][0]
            raw = choice['message'].get('content') or ''
            result = parse(raw, n) if choice['finish_reason'] == 'stop' else None
            if result and self.style in ('dialogue', 'context'):
                result = [natural_roles(line, row) for line, row in zip(result, rows)]
                if any(re.search(r'\bxưng\b.+\bgọi\b', text, re.I) for text in result):
                    result = None
            self.trace.append(dict(style=style, n=n, valid=result is not None))
            if result:
                return result
        if n == 1:
            return [FAIL]
        mid = n // 2
        return self.block(rows[:mid], terms) + self.block(rows[mid:], terms)

    def translate(self, text, glossary_text='', progress=None):
        self.trace.clear()
        terms = glossary(glossary_text)
        self.llm.start()
        result = []
        for scene in re.split(r'(\n(?:[ \t]*\n)+)', text.replace('\r\n', '\n').strip('\n')):
            if not scene.strip():
                result.append(scene)
                continue
            rows = [split_line(x) for x in scene.splitlines()]
            lines = []
            for left, right in spans(rows, maximum=10, max_chars=850):
                if progress:
                    progress(f'Đang dịch bóng {left+1}–{right}…')
                lines.extend(self.block(rows[left:right], terms))
            result.append('\n'.join(lines))
        return ''.join(result)
