"""Single-user, offline llama.cpp subprocess. No HTTP beyond the child on loopback."""
import json, os, re, secrets, shutil, socket, subprocess, threading, time
import urllib.error, urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASENAME='gemma-4-26B-A4B-it-UD-Q4_K_M.gguf'

def find_model():
    override=os.getenv('JVR_MODEL')
    config=ROOT/'release/default.json'
    if override:
        options=[Path(override).expanduser()]
    elif config.is_file():
        settings=json.loads(config.read_text('utf-8-sig'))
        options=[ROOT/Path(settings['model']).expanduser(),ROOT/'models'/BASENAME]
    else:
        options=[ROOT/'models'/BASENAME]
    for path in options:
        if path.is_file():return path.resolve()
    raise FileNotFoundError(f'Không thấy {BASENAME}. Đặt tệp trong thư mục models hoặc đặt biến JVR_MODEL.')

def find_server():
    options=[os.getenv('JVR_LLAMA_SERVER'),shutil.which('llama-server'),ROOT/'llama-server.exe',ROOT/'llama-server']
    for p in options:
        if p and Path(p).is_file():return str(Path(p).resolve())
    raise FileNotFoundError('Chưa tìm thấy llama-server.exe của llama.cpp.')

def dumps(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'))

class Local:
    def __init__(self,model=None,*,adapter=None,safe_kv=False):
        self.model=Path(model) if model else find_model()
        self.adapter=Path(adapter).resolve(strict=True) if adapter else None
        self.safe_kv = safe_kv or bool(self.adapter)
        self.exe=find_server()
        self.lock=threading.Lock(); self.stop=threading.Event()
        self.proc=None; self.key=secrets.token_urlsafe(32)
        self.http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.calls=[]

    def start(self):
        if self.stop.is_set():raise RuntimeError('Đã hủy phiên dịch.')
        if self.proc and self.proc.poll() is None:return
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        with socket.socket() as s:
            s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
        self.url=f'http://127.0.0.1:{port}'
        devices=subprocess.run([self.exe,'--list-devices'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=25,creationflags=flags).stdout.decode('utf8','replace')
        gpu=re.search(r'^\s*((?:CUDA|Vulkan)\d+):[^\n]*NVIDIA',devices,re.M|re.I)
        preferred=['--device',gpu[1],'-sm','none'] if gpu else []
        large=self.model.stat().st_size>7*1024**3
        if large and not gpu:raise RuntimeError('Không tìm thấy GPU NVIDIA qua llama.cpp.')
        moe=['--cpu-moe','-t','10'] if large else []
        # Qwen Mini/Vulkan: match the CPU reference with Flash Attention off.
        flash,cache=('off','f16') if self.safe_kv else ('on','q8_0')
        adapter_args=['--lora',str(self.adapter)] if self.adapter else []
        cmd=[self.exe,'-m',str(self.model),*preferred,*moe,'-ngl','99','-c','4096' if large else '8192','-np','1','-b','512','-ub','256',
             '--flash-attn',flash,'-ctk',cache,'-ctv',cache,*adapter_args,'--offline','--no-webui','--no-warmup',
             '--host','127.0.0.1','--port',str(port),'--api-key',self.key,'--cors-origins','localhost',
             '--cache-ram','0','--alias','JVR','--jinja']
        with self.lock:
            if self.stop.is_set():raise RuntimeError('Đã hủy phiên dịch.')
            self.proc=proc=subprocess.Popen(cmd,creationflags=flags,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
        until=time.monotonic()+(180 if large else 120)
        while time.monotonic()<until and proc.poll() is None and not self.stop.is_set():
            try:
                if self.request('/health').get('status')=='ok':return
            except (OSError,ValueError):pass
            self.stop.wait(.25)
        self.close()
        raise RuntimeError('Không nạp được model. Kiểm tra VRAM, tệp GGUF và phiên bản llama.cpp.')

    def request(self,path,data=None):
        req=urllib.request.Request(self.url+path,data=dumps(data).encode() if data else None,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        try:
            with self.http.open(req,timeout=240 if data else 2) as r:return json.load(r)
        except urllib.error.HTTPError as e:
            if data is None:raise
            raise RuntimeError(f'LLM HTTP {e.code}: '+e.read(450).decode('utf8','replace')) from None

    def generate(self,messages,keys,*,budget=0,seed=4126,temperature=0.0):
        self.start()
        schema={'type':'object','properties':{k:{'type':'string','minLength':1} for k in keys},'required':keys,'additionalProperties':False}
        payload=dict(model='JVR',messages=messages,temperature=temperature,seed=seed,stream=False,
                     max_tokens=min(2780,320+90*len(keys))+budget,chat_template_kwargs={'enable_thinking':bool(budget)},
                     response_format={'type':'json_schema','json_schema':{'name':'localized','schema':schema,'strict':True}})
        if budget:payload['reasoning_budget_tokens']=budget
        response=self.request('/v1/chat/completions',payload)
        self.calls.append(response['usage'])
        result=response['choices'][0];raw=result['message'].get('content') or ''
        if result.get('finish_reason')!='stop':raise ValueError('Model chưa trả đủ nội dung.')
        data=json.loads(raw)
        if not isinstance(data,dict) or set(data)!=set(keys) or any(not isinstance(x,str) or not x.strip() for x in data.values()):
            raise ValueError('Không khớp số bóng thoại.')
        return {k:' '.join(data[k].split()) for k in keys}

    def close(self):
        self.stop.set()
        with self.lock:proc=self.proc;self.proc=None
        if proc and proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=6)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
