"""Offline, one explicitly selected GGUF; requests go only to our llama.cpp child."""
import argparse, hashlib, json, re, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
from local_llm import Local, find_model
from protocol import split_line, prompt, spans
from quality import allowed_modes, verify_model

FAIL='[Không dịch được]'
JAPANESE=re.compile(r'[ぁ-ゖァ-ヿ一-鿿]')
THOUGHT=re.compile(r'<think\b[^>]*>.*?</think\s*>|<\|thought\|>.*?<\|/thought\|>',re.I|re.S)
THOUGHT_MARK=re.compile(r'</?think\b|<\|/?thought\|>',re.I)
GEMMA_SYSTEM='You are an expert Japanese-to-Vietnamese manga translator. Translate faithfully in natural, concise Vietnamese.'
GEMMA_THINK_SYSTEM=GEMMA_SYSTEM+' Briefly check Japanese words, implicit subjects, speaker and listener roles, and cross-bubble links before writing the numbered Vietnamese lines.'
GEMMA_EN2VI_SYSTEM='You are an expert English-to-Vietnamese manga and comic translator. Translate faithfully in natural, concise Vietnamese.'
THINK_VARIANTS=('g4_think768','g4_en2vi')
FAST_NUMBERED=('g4_fast','g4_en2vi_fast')
FENCE=re.compile(r'```(?:[a-zA-Z0-9_-]+)?')


def parse_numbered(raw,n):
    text=THOUGHT.sub('',raw).strip()
    if THOUGHT_MARK.search(text):return None
    parts=[re.fullmatch(r'(\d+)\s*\|\s*(.+)',line.strip()) for line in text.splitlines()]
    if len(parts)!=n or not all(p and int(p[1])==i and p[2].strip() and not JAPANESE.search(p[2]) for i,p in enumerate(parts,1)):
        return None
    return [p[2].strip() for p in parts]

def parse_numbered_clean(raw,n):
    text=THOUGHT.sub('',raw).strip()
    if THOUGHT_MARK.search(text):return None
    lines=[s.strip() for s in text.splitlines() if s.strip()]
    if len(lines)>=2 and FENCE.fullmatch(lines[0]) and lines[-1]=='```':lines=lines[1:-1]
    if any(FENCE.fullmatch(s) for s in lines):return None
    return parse_numbered('\n'.join(lines),n)


def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def write(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n');tmp.replace(p)
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

class Engine:
    def __init__(self,model,variant):
        self.llm=Local(verify_model(model,variant));self.variant=variant
        if not self.llm.model.is_file():raise FileNotFoundError(model)
        self.trace=[]
    def close(self):self.llm.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def completion(self,msg,n):
        gemma=self.variant in FAST_NUMBERED
        messages=[{'role':'user','content':msg}]
        req=dict(model='JVR',messages=messages,temperature=0,repeat_penalty=1.04,seed=1412,stream=False,max_tokens=min(550,60+52*n))
        if gemma:
            messages.insert(0,{'role':'system','content':GEMMA_EN2VI_SYSTEM if self.variant=='g4_en2vi_fast' else GEMMA_SYSTEM})
            req.update(temperature=0.,repeat_penalty=1.,max_tokens=min(600,80+64*n),chat_template_kwargs={'enable_thinking':False})
        r=self.llm.request('/v1/chat/completions',req)
        x=r['choices'][0];return x['message'].get('content','') or '',x.get('finish_reason')
    def think_block(self,rows,names):
        n=len(rows)
        system=(GEMMA_EN2VI_SYSTEM+' Briefly check idioms, referents, speaker and listener roles, and cross-bubble links before writing the numbered Vietnamese lines.'
                if self.variant=='g4_en2vi' else GEMMA_THINK_SYSTEM)
        payload=dict(model='JVR',messages=[{'role':'system','content':system},
                    {'role':'user','content':prompt(rows,names,self.variant)}],temperature=.2,top_p=.9,top_k=64,
                    repeat_penalty=1.,seed=1412,stream=False,chat_template_kwargs={'enable_thinking':True},
                    reasoning_budget_tokens=768,reasoning_budget_message='\nDone thinking. Output ONLY the numbered Vietnamese lines now.',
                    max_tokens=2200)
        start=time.monotonic()
        response=self.llm.request('/v1/chat/completions',payload)
        elapsed=round(time.monotonic()-start,2)
        choice=response['choices'][0];msg=choice['message'];reason=choice.get('finish_reason');raw=msg.get('content') or ''
        lines=parse_numbered_clean(raw,n) if reason=='stop' else None
        trace=dict(stage='think',n=n,finish=reason,valid=lines is not None,raw=THOUGHT.sub('',raw),
                   seconds=elapsed,completion_tokens=response['usage']['completion_tokens'],reasoning_chars=len(msg.get('reasoning_content') or ''))
        self.trace.append(trace)
        if lines is not None:return lines
        fast_mode='g4_en2vi_fast' if self.variant=='g4_en2vi' else 'g4_fast'
        if fast_mode not in allowed_modes():return [FAIL]*n
        trace['fallback']='fast'
        i=len(self.trace)
        variant=self.variant
        try:
            self.variant='g4_en2vi_fast' if variant=='g4_en2vi' else 'g4_fast'
            return self.block(rows,names)
        finally:
            self.variant=variant
            for t in self.trace[i:]:t['stage']='fast'
    def block(self,rows,names):
        if self.variant in THINK_VARIANTS:return self.think_block(rows,names)
        x,reason=self.completion(prompt(rows,names,self.variant),len(rows))
        if self.variant in FAST_NUMBERED:
            lines=parse_numbered(x,len(rows)) if reason=='stop' else None
            ok=lines is not None
            x=THOUGHT.sub('',x)
        else:
            lines=[s.strip() for s in x.strip().splitlines()];ok=reason=='stop' and len(lines)==len(rows) and all(t and not JAPANESE.search(t) for t in lines)
        self.trace.append(dict(n=len(rows),finish=reason,valid=ok,raw=x))
        if ok:return lines
        if len(rows)==1:return [FAIL]
        n=len(rows)//2
        return self.block(rows[:n],names)+self.block(rows[n:],names)
    def translate(self,text,glossary='',progress=None):
        groups=[]; lines=[]
        for l in text.splitlines():
            if l.strip():lines.append(split_line(l))
            else:
                if lines:groups.append(lines);lines=[]
                groups.append(None)
        if lines:groups.append(lines)
        out=[];self.trace=[]
        if any(x is not None for x in groups): self.llm.start()
        for g in groups:
            if g is None:out.append('');continue
            windows=spans(g,maximum=12,max_chars=1200) if self.variant in THINK_VARIANTS else spans(g)
            for a,b in windows:
                if progress:progress(f'Đang dịch bóng {len(out)+1}…')
                out.extend(self.block(g[a:b],glossary))
        return '\n'.join(out)

def evaluate(model,variant,manifest,out):
    inputs=read(manifest)
    if out.exists():raise FileExistsError(out)
    output=[]
    with Engine(model,variant) as e:
        for i,scene in enumerate(inputs,1):
            start=time.monotonic();lines=e.translate(scene['text'],scene['glossary']).splitlines(); assert len(lines)==len(scene['text'].splitlines())
            output.append(dict(group=scene['group'],lines=lines,seconds=round(time.monotonic()-start,2),trace=e.trace))
            print(i,scene['group'],len(lines),output[-1]['seconds'],flush=True)
    write(out,dict(inputs_sha256=digest(manifest),model_sha256=digest(model),variant=variant,outputs=output))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path);p.add_argument('--lang',choices=('ja','en'))
    p.add_argument('--variant',choices=allowed_modes());p.add_argument('--glossary',default='');p.add_argument('--inputs',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    if a.variant is None:a.variant={'ja':'g4_think768','en':'g4_en2vi',None:'roles'}[a.lang]
    if a.model is None:
        try:a.model=find_model()
        except (OSError,ValueError,KeyError,TypeError) as e:p.error(str(e))
    if a.inputs:
        if not a.out:p.error('--inputs requires --out')
        evaluate(a.model,a.variant,a.inputs,a.out)
    else:
        with Engine(a.model,a.variant) as e:print(e.translate(sys.stdin.read(),a.glossary))
