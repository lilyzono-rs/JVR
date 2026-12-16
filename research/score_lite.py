"""Recompute anonymized Lite votes. Never transfer source text or predictions to training."""
import argparse
import json
from pathlib import Path
from statistics import median

GROUPS = ('old40', 'new40', 'fresh40', 'unseen40', 'holdout40')


def score(votes):
    if not isinstance(votes, list) or len(votes) != 3 * len(GROUPS):
        raise ValueError('Expected exactly three votes per group')
    for v in votes:
        if (not isinstance(v, dict) or v.get('group') not in GROUPS
                or type(v.get('judge')) is not int
                or any(not isinstance(v.get(tag), list) for tag in ('draft', 'review'))):
            raise ValueError('Invalid ballot')
    report = {}
    for variant in ('draft', 'review'):
        groups = {}
        standard = []
        for group in GROUPS:
            subset = [v for v in votes if v['group'] == group]
            if sorted(v['judge'] for v in subset) != [0, 1, 2]:
                raise ValueError(f'Missing or repeated judge: {group}')
            lists = [v[variant] for v in subset]
            if any(len(seq) != 40 or any(type(n) is not int or n not in (0, 1, 2) for n in seq) for seq in lists):
                raise ValueError(f'Invalid grades: {group}')
            grades = [median(triple) for triple in zip(*lists, strict=True)]
            groups[group] = stats(grades)
            if group != 'holdout40':
                standard.extend(grades)
        groups['total160'] = stats(standard)
        groups['passes_both'] = min(groups[k]['grade'] for k in ('total160', 'holdout40')) >= 7
        report[variant] = groups
    return report


def stats(grades):
    return dict(n=len(grades), grade=5*sum(grades)/len(grades), critical=grades.count(0),
                needs_edit=grades.count(1), publishable=grades.count(2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('votes', type=Path)
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.votes.read_text(encoding='utf8'))), indent=2))
