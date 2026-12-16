"""Fail closed: release decisions require both complete sets for one frozen profile."""
import re


def checked_grade(row, n):
    if not isinstance(row, dict) or row.get('n') != n or row.get('failed') != 0:
        raise ValueError('Incomplete translations')
    counts = [row.get(key) for key in ('critical', 'needs_edit', 'publishable')]
    if any(type(k) is not int or k < 0 for k in counts) or sum(counts) != n:
        raise ValueError('Invalid counts')
    raw = counts[1] + 2 * counts[2]
    if row.get('grade') != 5 * raw / n:
        raise ValueError('Inconsistent grade')
    if 5 * raw < 7 * n:
        raise ValueError('Below threshold')
    return 5 * raw / n


def approved(report, model_sha, model_bytes, code_sha, inputs):
    if not 0 < model_bytes < 4_500_000_000 or report.get('model_bytes') != model_bytes:
        raise ValueError('Failed size constraint')
    if report.get('model_sha256') != model_sha or report.get('code_sha256') != code_sha:
        raise ValueError('Incorrect candidate identity')
    if len(set(inputs)) != 2:
        raise ValueError('Expected two distinct sets')
    for key, expected in zip(('total160','holdout40'), inputs, strict=True):
        if report[key].get('inputs_sha256') != expected:
            raise ValueError('Unexpected evaluation source')
    hashes = [model_sha, code_sha, *inputs, report.get('votes_sha256'),
              report['total160'].get('outputs_sha256'), report['holdout40'].get('outputs_sha256')]
    if any(not isinstance(h, str) or not re.fullmatch('[a-f0-9]{64}', h) for h in hashes):
        raise ValueError('Missing provenance')
    eligible = {}
    for key in ('direct','context'):
        profile = report.get(key)
        if not isinstance(profile, dict) or profile.get('passes_both') is not True:
            continue
        try:
            full = checked_grade(profile.get('total160'), 160)
            fresh = checked_grade(profile.get('holdout40'), 40)
        except ValueError:
            continue
        eligible[key] = (full, fresh)
    return eligible
