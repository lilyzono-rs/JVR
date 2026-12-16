"""Verify a blind comparison, export private CSV and public numeric summary."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import lite_v3 as lite
from research.score_lite import score, GROUPS


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def safe(s):
    return "'"+s if isinstance(s, str) and s.lstrip().startswith(('=', '+', '-', '@')) else s


def audit(sources, root, candidate=lite):
    votes = read(root/'votes.json')
    for v in votes:
        for slot in ('A','B'):
            if len(v[slot]) != 40 or any(type(x) is not int or x not in (0,1,2) for x in v[slot]):
                raise ValueError('Invalid anonymous ballot')
    results = score([dict(group=v['group'], judge=v['judge'], draft=v['direct'], review=v['context']) for v in votes])
    report = {p:results[k] for p,k in zip(lite.PROFILES, ('draft','review'), strict=True)}
    report['votes_sha256'] = lite.digest(root/'votes.json')
    report['model_sha256'] = candidate.SHA
    report['model_bytes'] = candidate.SIZE
    report['code_sha256'] = lite.digest(candidate.__file__)
    if candidate is not lite:
        report['base_sha256'] = lite.digest(lite.__file__)
    if hasattr(candidate, 'semantic'):
        report['semantic_sha256'] = lite.digest(candidate.semantic.__file__)
        report['gguf_bytes'] = candidate.pivot.SIZE
        report['encoder_bytes_with_tokenizers'] = candidate.semantic.NBYTES
        report['encoder_files_sha256'] = [item[2] for spec in candidate.semantic.FILES for item in spec[2:]]
    if hasattr(candidate, 'pivot'):
        report['pivot_sha256'] = lite.digest(candidate.pivot.__file__)
    if hasattr(candidate, 'pivot') or candidate.__name__.endswith('lite_v5'):
        report['helper_sha256'] = lite.digest(Path(lite.__file__).with_name('lite_v2.py'))
    output = []
    for src, expected, name in zip(sources, (GROUPS[:4], GROUPS[4:]), ('total160','holdout40'), strict=True):
        pred = root/(src.stem+'.pred.json')
        data = read(pred)
        if (data['model_sha256'] != candidate.SHA or data['inputs_sha256'] != lite.digest(src)
                or data.get('base_sha256') != report.get('base_sha256')
                or data.get('helper_sha256') != report.get('helper_sha256')
                or data.get('pivot_sha256') != report.get('pivot_sha256')
                or data.get('semantic_sha256') != report.get('semantic_sha256')
                or data['code_sha256'] != report['code_sha256']):
            raise ValueError('Unexpected run identity')
        entries = {}
        for scene, pair in zip(read(src), data['outputs'], strict=True):
            if scene['group'] != pair['group']:
                raise ValueError('Scene mismatch')
            entries.setdefault(scene['group'], []).append((scene,pair))
        if set(entries) != set(expected):
            raise ValueError('Missing or unexpected groups')
        report[name] = dict(inputs_sha256=lite.digest(src), outputs_sha256=lite.digest(pred))
        for profile in lite.PROFILES:
            parts = [pair[profile] for pair in data['outputs']]
            report[profile][name].update(seconds=round(sum(p['seconds'] for p in parts), 2),
                failed=sum(t == lite.FAIL or not t.strip() for p in parts for t in p['lines']),
                retries=sum(not x['valid'] for p in parts for x in p['trace']))
        for group, scenes in entries.items():
            ballot = sorted([v for v in votes if v['group'] == group], key=lambda v:v['judge'])
            text = [[],[],[]]
            pos = 0
            for ix, (s,x) in enumerate(scenes):
                for block in text:
                    block.append('Scene '+str(ix+1)+'; names: '+s.get('glossary',''))
                for source, a, b in zip(s['text'].splitlines(), x['direct']['lines'], x['context']['lines'], strict=True):
                    grades = [[v[key][pos] for v in ballot] for key in lite.PROFILES]
                    pos += 1
                    for j,block in enumerate(text):
                        swapped = (ix+j)%2
                        first, last = (b,a) if swapped else (a,b)
                        vote = ballot[j]
                        raw = (vote['A'][pos-1], vote['B'][pos-1])
                        if (grades[0][j], grades[1][j]) != (raw[swapped],raw[1-swapped]):
                            raise ValueError('A/B decoding mismatch')
                        block.append(f'{pos:02} {source} │ A: {first} │ B: {last}')
                    for line, seq in zip((a,b), grades, strict=True):
                        if (not line.strip() or line == lite.FAIL) and any(seq):
                            raise ValueError('Invalid credit for missing output')
                    output.append([group,ix+1,pos,source,a,b,*grades[0],*grades[1],*map(median,grades)])
            if pos != 40 or any(hashlib.sha256('\n'.join(t).encode()).hexdigest()!=v['sha'] for t,v in zip(text,ballot,strict=True)):
                raise ValueError('Votes not bound to expected scenes')
    with (root/'comparison.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('group scene bubble source direct context d1 d2 d3 c1 c2 c3 direct_median context_median'.split())
        writer.writerows([safe(v) for v in row] for row in output)
    with (root/'scores.json').open('x', encoding='utf8', newline='\n') as f:
        print(json.dumps(report, indent=2), file=f)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, nargs=2, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--candidate', choices=('v3','v4','v5','v6','v7','v8','v9'), default='v3')
    args = parser.parse_args()
    candidate = lite
    if args.candidate == 'v4':
        from research import lite_v4 as candidate
    elif args.candidate == 'v5':
        from research import lite_v5 as candidate
    elif args.candidate == 'v6':
        from research import lite_v6 as candidate
    elif args.candidate == 'v7':
        from research import lite_v7 as candidate
    elif args.candidate == 'v8':
        from research import lite_v8 as candidate
    elif args.candidate == 'v9':
        from research import lite_v9 as candidate
    print(json.dumps(audit(args.source, args.root, candidate), indent=2))
