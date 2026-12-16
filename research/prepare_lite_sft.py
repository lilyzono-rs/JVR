"""Prepare scene-level chat examples for a future Lite adapter. Never train on benchmarks."""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import manga_data as m
from research.lite_v2 import messages, split_line, sha


def normalized(line):
    return ''.join(unicodedata.normalize('NFKC', line).casefold().split())


def build(benchmarks, output):
    train, dev = m.all_bilingual_corpus()
    teacher = m.read_scenes(m.ROOT/'data/train_teacher_v1.jsonl')
    m.check_teacher_scenes(teacher, train, dev)
    held = {normalized(line) for s in dev for p in s.pages for line in p.ja.values()}
    for path in benchmarks:
        scenes = json.loads(path.read_text(encoding='utf-8-sig'))
        held.update(normalized(split_line(line).source) for s in scenes for line in s['text'].splitlines())
    report = dict(benchmarks=[sha(p) for p in benchmarks], skipped={}, ja=0, en=0, lines=0)
    records = []
    for scene in train + teacher:
        source = [line for page in scene.pages for line in page.ja.values()]
        if any(normalized(line) in held for line in source):
            report['skipped'][scene.id] = 'overlap'
            continue
        targets = []
        for page in scene.pages:
            # Two references use deliberate laughter. Normalize the repeated syllables only
            # when the Japanese source also contains a laugh; validators remain unchanged.
            translated = {k: re.sub(r'^Ha ha ha(?=[!,])', 'Ha ha', text)
                          if page.ja[k].startswith('わはは') else text for k,text in page.vi.items()}
            validation = m.validate_translation(m.json_object(translated), page.ja,
                                                glossary=scene.glossary, checks=page.checks)
            if not m.passes_training_checks(validation):
                report['skipped'][scene.id] = 'target check failed'
                break
            targets.extend(translated[k] for k in page.ja)
        if scene.id in report['skipped']:
            continue
        chat = messages([split_line(line) for line in source], scene.glossary, [])
        if scene.lang == 'en':
            from research.lite_v2 import FORMAT
            chat[0]['content'] = chat[0]['content'].replace('Nhật–Việt', 'Anh–Việt')
            numbered = '\n'.join(f'{i}| {line}' for i, line in enumerate(source, 1))
            names = '; '.join(f'{k} = {v}' for k, v in scene.glossary.items() if k in numbered)
            notes = f'Tên riêng: {names}\n' if names else ''
            chat[1]['content'] = ('Dịch cảnh tiếng Anh sang tiếng Việt, giữ đúng vai, sắc thái, '
                                  'thành ngữ và chỗ ngắt lời. ' + FORMAT + '\n' + notes + 'Nguyên văn:\n' + numbered)
        if scene.guide.strip():
            chat[1]['content'] = 'Bối cảnh: ' + scene.guide.strip() + '\n' + chat[1]['content']
        target = '\n'.join(f'{i}| {text}' for i,text in enumerate(targets, 1))
        chat.append(dict(role='assistant', content=target))
        report[scene.lang] += 1
        report['lines'] += len(targets)
        records.append(dict(id=scene.id, lang=scene.lang, messages=chat))
    if not records or not all(report[k] for k in ('ja','en')):
        raise ValueError('No usable bilingual split')
    with output.open('x', encoding='utf8', newline='\n') as f:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=f)
    report['sha256'] = sha(output)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmarks', nargs='+', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.benchmarks, args.output), ensure_ascii=False))
