"""Paired JA→VI inference on source-only JVR scenes, without loading references.

Run from the checkout with --input scenes.json --adapter ... --revision SHA --out new.json.
One batch per scene position; scenes never share dialogue history. No training or uploads.
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path.cwd()))
from jvr7.protocol import glossary, split_line
import manga_data as m
from mini_checkpoint import WEIGHTS, sha256_file


FOREIGN = re.compile(r'[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]')


def blocks(lines, size=4):
    # Keep both halves of a long scene in the same history, without a singleton tail.
    if size < 3:
        raise ValueError('Require at least three bubbles per block')
    start = 0
    while start < len(lines):
        stop = start + size
        if len(lines) - stop == 1:
            stop -= 1
        yield lines[start:stop]
        start = stop


def prompt(rows, history, names, mode):
    source = dict(zip(m.koharu_keys(len(rows)), (r.source for r in rows)))
    roles = '; '.join(f'{k}: {r.speaker}/{r.listener}' for k, r in zip(m.lilyzono_keys(len(rows)), rows))
    guide = 'Vai xưng/gọi theo từng bóng (dấu - là chưa rõ): ' + roles
    if mode == 'precision':
        guide += ('\nĐọc cả đoạn trước khi dịch. Mỗi bóng giữ đúng ý, ai làm gì cho ai, '
                  'phủ định, câu hỏi, điều kiện và mức độ chắc chắn. Không tự thêm chi tiết. '
                  'Khi câu nối sang bóng sau, giữ mạch ý. Có thể lược đại từ nếu tự nhiên.')
    return m.prompt_for(source, history, style='jvr-v3', lang='ja', guide=guide,
                        glossary=names, lock_pronouns=True)


def parse(raw, rows, names):
    source = dict(zip(m.lilyzono_keys(len(rows)), (r.source for r in rows)))
    result = m.validate_translation(raw, source, glossary=names)
    texts = list(result['parsed'].values()) if result['parsed'] else [''] * len(rows)
    issues = list(result['errors']) + list(result['warnings'])
    if any('\ufffd' in s or FOREIGN.search(s) for s in texts):
        issues.append('unexpected script')
    return texts, issues


def translate(scenes, generate, mode):
    jobs = [list(blocks([split_line(line) for line in s['text'].splitlines() if line.strip()])) for s in scenes]
    names = [glossary(s.get('glossary', '')) for s in scenes]
    history = [[] for _ in jobs]
    output = [dict(group=s['group'], lines=[], trace=[]) for s in scenes]
    for step in range(max(map(len, jobs))):
        indices = [i for i, scene in enumerate(jobs) if step < len(scene)]
        requests = [prompt(jobs[i][step], history[i], names[i], mode) for i in indices]
        raw = generate(requests, mode)
        decoded = {i: parse(text, jobs[i][step], names[i]) for i, text in zip(indices, raw, strict=True)}
        retry = [i for i in indices if decoded[i][1] and mode == 'precision']
        if retry:
            # History can propagate corrupt output. Retry only flagged groups, once, without history.
            retry_requests = [prompt(jobs[i][step], [], names[i], mode) for i in retry]
            for msgs in retry_requests:
                msgs[0]['content'] += '\nKiểm tra lại khóa JSON và tên riêng; chỉ viết tiếng Việt.'
            for i, text in zip(retry, generate(retry_requests, mode), strict=True):
                alt = parse(text, jobs[i][step], names[i])
                if all(alt[0]) and (not all(decoded[i][0]) or len(alt[1]) < len(decoded[i][1])):
                    decoded[i] = alt
        for i in indices:
            rows = jobs[i][step]
            texts, errors = decoded[i]
            output[i]['lines'].extend(texts)
            output[i]['trace'].append(dict(count=len(rows), retry=i in retry, issues=errors))
            if all(texts) and (not errors or mode == 'alpha'):
                history[i].append(m.aligned_page([row.source for row in rows], texts))
            else:
                history[i].clear()
        print(mode, 'batch', step+1, 'bubbles', sum(len(o['lines']) for o in output), flush=True)
    return output


def inference(model, tokenizer):
    import torch
    from train import chat_ids
    special = set(tokenizer.all_special_ids)
    banned = [i for i in tokenizer.get_vocab().values() if i not in special and FOREIGN.search(tokenizer.decode([i]))]
    blocked = torch.tensor(banned, device=model.device, dtype=torch.long)

    class ScriptFilter:
        def __call__(self, input_ids, scores):
            return scores.index_fill_(1, blocked, -float('inf'))

    @torch.inference_mode()
    def generate(requests, mode):
        ids = [chat_ids(tokenizer, r) for r in requests]
        width = max(len(row) for row in ids)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        tokens = torch.tensor([[pad]*(width-len(row))+row for row in ids], device=model.device)
        mask = torch.tensor([[0]*(width-len(row))+[1]*len(row) for row in ids], device=model.device)
        output = model.generate(input_ids=tokens, attention_mask=mask, pad_token_id=pad,
                                do_sample=False, temperature=None, top_p=None, top_k=None,
                                max_new_tokens=256, use_cache=True,
                                repetition_penalty=1.15 if mode == 'alpha' else 1.0,
                                logits_processor=[ScriptFilter()] if mode == 'precision' else [])
        return tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)
    return generate


def main():
    from peft import PeftModel
    from train import load_base
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    scenes = json.loads(args.input.read_text(encoding='utf-8'))
    result = dict(inputs_sha256=sha256_file(args.input), adapter_sha256=sha256_file(args.adapter / WEIGHTS),
                  revision=args.revision, script_sha256=sha256_file(__file__))
    base, tok, _, _ = load_base(None, base_model=m.BASE_MODEL_3B, base_revision=args.revision, precision='bf16')
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    generate = inference(model, tok)
    for mode in ('alpha', 'precision'):
        result[mode] = translate(scenes, generate, mode)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
    print('Completed', args.out, sha256_file(args.out))


if __name__ == '__main__':
    main()
