"""E4B bilingual generation with online, reference-free semantic selection."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import lite_v2 as ja, lite_v5 as pivot, lite_semantics as semantic
from research.lite_v5 import MODEL, SHA, verify, Local, PROFILES, digest, FAIL

SIZE = pivot.SIZE + semantic.NBYTES


def choose(rows, terms, gloss, versions, sim, guarded):
    result = []
    for i, r in enumerate(rows):
        values = [v[i] for v in versions if v and v[i] != FAIL]
        if not values:
            result.append(FAIL)
            continue
        def quality(s):
            src = sim(r.source,s)
            score = .69*src + .31*sim(gloss[i],s) if gloss else src
            if guarded:
                score += .22*sum(sim(s,v) for v in values)/len(values)
                score += .038*(s==values[0])
            if any(k in r.source and name.casefold() not in s.casefold() for k,name in terms.items()):
                score -= .06
            if s.endswith('?') != r.source.endswith(('？','?')):
                score -= .025
            if re.search(r'\b(?:kun|chan|sama|san)\b',s,re.I):
                score -= .05
            if r.source.endswith(('…','、')) and s.endswith('.'):
                score -= .04
            if i and s==result[-1] and r.source!=rows[i-1].source:
                score -= .18
            return score
        result.append(max(dict.fromkeys(values),key=quality))
    return result


class Engine(pivot.Engine):
    def __init__(self, runtime, profile, matcher=None):
        super().__init__(runtime,profile)
        self.matcher = matcher or semantic.Match()

    def options(self, rows, names, memory):
        gloss = self.call(pivot.bridge(rows,names),rows,'bridge',512)
        if not gloss:
            gloss = self.call(pivot.bridge(rows,names),rows,'bridge')
        main = self.call(pivot.render(rows,names,memory,gloss,'context'),rows,'bilingual')
        draft = self.call(ja.messages(rows,names,memory),rows,'japanese')
        simple = self.call(pivot.base.prompt(rows,names,'direct',memory),rows,'plain')
        alt = pivot.render(rows,names,memory,gloss,'context')
        alt[0]['content'] = ('Bạn là người Việt chuyên chuyển ngữ truyện tranh Nhật. Hãy viết lời thoại như văn nói, '
                             'đúng từng chi tiết. Đọc đến cuối cảnh để hiểu nghĩa câu trước. Không dịch sát chữ.')
        alternate = self.call(alt,rows,'dialogue')
        versions = [v for v in (main,draft,simple,alternate) if v]
        if not versions:
            versions = [pivot.base.Engine.block(self,rows,names,memory,'direct')]
        texts = [r.source for r in rows]+(gloss or [])+[line for v in versions for line in v]
        similarity = self.matcher.similarities(texts)
        predictions = {p:choose(rows,names,gloss,versions,similarity,p=='context') for p in PROFILES}
        return predictions,versions[0]

    def both(self, text, names='', progress=None):
        # Only the bilingual draft is used for memory. Both policies share identical candidates.
        terms = pivot.base.glossary(names)
        out = {p:[] for p in PROFILES}
        self.trace = []
        rows = []
        for line in text.splitlines()+['']:
            if line.strip():
                rows.append(pivot.base.split_line(line))
                continue
            memory = []
            for a,b in pivot.base.spans(rows,maximum=10,max_chars=1000):
                if progress:
                    progress(f'Đang dịch bóng {len(out[self.profile])+1}…')
                choices,draft = self.options(rows[a:b],terms,memory)
                for p in PROFILES:
                    out[p].extend(choices[p])
                memory = [r.source+' → '+t for r,t in zip(rows[a:b],draft,strict=True) if t!=FAIL]
            rows = []
            for p in PROFILES:
                out[p].append('')
        return {p:v[:-1] for p,v in out.items()}

    def translate(self, text, names='', progress=None):
        return '\n'.join(self.both(text,names,progress)[self.profile])


def run(model, sources, out):
    out.mkdir(parents=True,exist_ok=True)
    matcher = semantic.Match()
    with Local(verify(model)) as runtime:
        runtime.start()
        engine = Engine(runtime,'context',matcher)
        for src in sources:
            dest = out/(src.stem+'.pred.json')
            if dest.exists():
                raise FileExistsError(dest)
            data = dict(model_sha256=SHA,inputs_sha256=digest(src),code_sha256=digest(__file__),
                        base_sha256=digest(pivot.base.__file__),helper_sha256=digest(ja.__file__),
                        pivot_sha256=digest(pivot.__file__),semantic_sha256=digest(semantic.__file__),outputs=[])
            for i,scene in enumerate(json.loads(src.read_text('utf-8-sig')),1):
                start = time.monotonic()
                result = engine.both(scene['text'],scene.get('glossary',''))
                seconds = round(time.monotonic()-start,2)
                if any(len(v)!=len(scene['text'].splitlines()) for v in result.values()):
                    raise ValueError('Missing rows')
                pair = {p:dict(lines=v,seconds=seconds,trace=engine.trace) for p,v in result.items()}
                data['outputs'].append(dict(group=scene['group'],**pair))
                print(src.name,i,seconds,[v.count(FAIL) for v in result.values()],flush=True)
            with dest.open('x',encoding='utf8',newline='\n') as f:
                json.dump(data,f,ensure_ascii=False,indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=MODEL)
    parser.add_argument('--source',type=Path,nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    run(args.model,args.source,args.out)
