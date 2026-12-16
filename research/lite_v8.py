"""E4B QAT bilingual rendering with a separate Vietnamese reasoning budget."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import lite_v5 as pivot
from research.lite_v5 import MODEL, SHA, SIZE, verify, Local, PROFILES, digest, FAIL


class Engine(pivot.Engine):
    def think_vi(self, rows, terms, memory, gloss, before, after):
        chat = pivot.render(rows,terms,memory,gloss,'context')
        border = ''
        if before or after:
            border = ('Chỉ để hiểu ngữ cảnh, không dịch: ' +
                      ('trước đoạn này: ' + ' '.join(before) if before else '') +
                      ('; sau đoạn này: ' + ' '.join(after) if after else '') + '\n')
        chat[-1]['content'] = border + chat[-1]['content']
        budget = 1024 if self.profile == 'direct' else 640
        request = dict(model='JVR',messages=chat,stream=False,temperature=.15,seed=1412,
                       top_p=.9,top_k=64,repeat_penalty=1.,max_tokens=256+budget+80*len(rows),
                       chat_template_kwargs={'enable_thinking':True},reasoning_budget_tokens=budget,
                       reasoning_budget_message='\nNow give only the numbered natural Vietnamese dialogue.')
        answer = self.runtime.request('/v1/chat/completions',request)['choices'][0]
        raw = answer['message'].get('content') or ''
        text = pivot.parse_numbered_clean(raw,len(rows)) if answer['finish_reason']=='stop' else None
        if text and any(s.startswith('[') or ' | ' in s or '<|' in s or '\ufffd' in s for s in text):
            text = None
        self.trace.append(dict(profile='think_vi',n=len(rows),valid=bool(text),budget=budget))
        if text:
            return text
        fallback = pivot.render(rows,terms,memory,gloss,'context')
        return self.call(fallback,rows,'bilingual') or pivot.base.Engine.block(self,rows,terms,memory,'direct')

    def block(self, rows, terms, memory, profile):
        gloss = self.call(pivot.bridge(rows,terms),rows,'bridge',512)
        if not gloss:
            gloss = self.call(pivot.bridge(rows,terms),rows,'bridge')
        if profile == 'direct' or len(rows) <= 5:
            return self.think_vi(rows,terms,memory,gloss,[],[])
        out = []
        # A full-scene English pass plus shorter target windows with look-ahead.
        for a,b in pivot.base.spans(rows,maximum=5,max_chars=600):
            window = gloss[a:b] if gloss else None
            before = [r.source for r in rows[max(0,a-2):a]]
            after = [r.source for r in rows[b:b+2]]
            lines = self.think_vi(rows[a:b],terms,memory,window,before,after)
            out.extend(lines)
            memory = [r.source+' → '+line for r,line in zip(rows[a:b],lines,strict=True) if line!=FAIL]
        return out


def run(model, sources, out):
    out.mkdir(parents=True,exist_ok=True)
    with Local(verify(model)) as runtime:
        runtime.start()
        for src in sources:
            dest = out/(src.stem+'.pred.json')
            if dest.exists():
                raise FileExistsError(dest)
            data = dict(model_sha256=SHA, inputs_sha256=digest(src), code_sha256=digest(__file__),
                        base_sha256=digest(pivot.base.__file__), helper_sha256=digest(Path(__file__).with_name('lite_v2.py')),
                        pivot_sha256=digest(pivot.__file__), outputs=[])
            for i,scene in enumerate(json.loads(src.read_text('utf-8-sig')),1):
                pair = dict(group=scene['group'])
                for profile in PROFILES:
                    engine = Engine(runtime,profile)
                    start = time.monotonic()
                    lines = engine.translate(scene['text'],scene.get('glossary','')).splitlines()
                    if len(lines) != len(scene['text'].splitlines()):
                        raise ValueError('Mismatched lines')
                    pair[profile] = dict(lines=lines,seconds=round(time.monotonic()-start,2),trace=engine.trace)
                    print(src.name,i,profile,pair[profile]['seconds'],lines.count(FAIL),flush=True)
                data['outputs'].append(pair)
            with dest.open('x',encoding='utf8',newline='\n') as f:
                json.dump(data,f,ensure_ascii=False,indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--source', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.model,args.source,args.out)
