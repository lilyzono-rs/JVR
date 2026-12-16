"""Small desktop for the same evaluated offline runner; no network or editor integrations."""
import os,queue,threading,tkinter as tk
from tkinter import messagebox,filedialog,ttk
from pathlib import Path
from runner import Engine,ROOT,read
from local_llm import find_model
from mini_mt import MiniMT, model_path

LANGUAGES=('Nhật → Việt','Anh → Việt')


def load_config():
    local=ROOT/'release/default.json'
    if os.getenv('JVR_MODEL') or not local.is_file():
        try:
            model = find_model()
        except FileNotFoundError:
            return dict(model=str(model_path()),variant='mini_mt',label='Mini MT · 1,91 GB · Dịch nháp')
        return dict(model=str(model),variant='g4_think768',label='JVR 7 · Gemma 4 · Ngoại tuyến')
    return read(local)

class App:
    def __init__(self,root,config):
        self.root=root;self.config=config;self.active=None;self.work=None;self.closing=False;self.results=queue.Queue()
        root.title('JVR • Dịch manga ngoại tuyến');root.geometry('1080x680');root.minsize(820,480)
        self.options = [config]
        if config['variant'] == 'g4_think768':
            self.options.append(dict(config, variant='g4_fast',label='JVR 7 · Dịch nhanh · Gemma 4'))
        try:
            mini = model_path()
        except FileNotFoundError:
            mini = None
        if mini and Path(config['model']).name != mini.name:
            self.options.append(dict(model=str(mini),variant='mini_mt',label='Mini MT · Hy-MT3 1.8B · 1,91 GB · Dịch nháp'))
        shell=ttk.Frame(root,padding=16);shell.pack(fill='both',expand=True)
        heading=ttk.Frame(shell);heading.pack(fill='x')
        ttk.Label(heading,text='JVR  |  Dịch manga ngoại tuyến',font=('Segoe UI Semibold',19)).pack(side='left')
        self.profile=ttk.Combobox(heading,values=[x['label'] for x in self.options],state='readonly',width=44)
        self.profile.current(0);self.profile.pack(side='right')
        self.profile.bind('<<ComboboxSelected>>',lambda _:self.status.set(self.options[self.profile.current()]['label']))
        ttk.Label(shell,text='Một bóng mỗi dòng · Cách cảnh bằng dòng trống · Có thể dùng [em/anh] trước câu thoại').pack(anchor='w',pady=(0,12))
        panes=ttk.PanedWindow(shell,orient='horizontal');panes.pack(fill='both',expand=True)
        editors=[]
        for title in ('Nguyên văn','Bản dịch — kiểm tra lại trước khi dùng'):
            p=ttk.LabelFrame(panes,text=title,padding=6);panes.add(p,weight=1)
            textbox=tk.Text(p,undo=True,wrap='word',font=('Segoe UI',13));textbox.pack(side='left',fill='both',expand=True)
            sc=ttk.Scrollbar(p,command=textbox.yview);sc.pack(side='right',fill='y');textbox.configure(yscrollcommand=sc.set);editors.append(textbox)
        self.src,self.dst=editors
        opts=ttk.Frame(shell);opts.pack(fill='x',pady=8)
        self.language=ttk.Combobox(opts,values=LANGUAGES,state='readonly',width=15)
        self.language.current(0);self.language.pack(side='left',padx=(0,12))
        ttk.Label(opts,text='Bảng tên (tên gốc=Tên dịch):').pack(side='left')
        self.names=ttk.Entry(opts);self.names.pack(side='left',fill='x',expand=True,padx=(8,0))
        bar=ttk.Frame(shell);bar.pack(fill='x')
        self.go=ttk.Button(bar,text='Dịch ngoại tuyến',command=self.translate);self.go.pack(side='left')
        ttk.Button(bar,text='Mở văn bản…',command=self.load).pack(side='left',padx=8)
        ttk.Button(bar,text='Sao chép',command=self.copy).pack(side='left')
        ttk.Button(bar,text='Lưu bản dịch…',command=self.save).pack(side='left',padx=8)
        self.status=tk.StringVar(value=config['label']);ttk.Label(shell,textvariable=self.status).pack(anchor='w',pady=(8,0))
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(90,self.tick)
    def load(self):
        p=filedialog.askopenfilename(filetypes=[('Văn bản UTF-8','*.txt'),('Tất cả','*.*')]);
        if not p:return
        try:s=Path(p).read_text('utf-8-sig')
        except (OSError,ValueError) as e:messagebox.showerror('Không mở được',str(e));return
        if self.src.get('1.0','end-1c').strip() and not messagebox.askokcancel('Thay nguyên văn?','Nội dung trong ô nguyên văn sẽ được thay.'):return
        self.src.delete('1.0','end');self.src.insert('1.0',s)
    def copy(self):
        self.root.clipboard_clear();self.root.clipboard_append(self.dst.get('1.0','end-1c'))
    def save(self):
        p=filedialog.asksaveasfilename(defaultextension='.txt');
        if not p:return
        try:Path(p).write_text(self.dst.get('1.0','end-1c'),'utf8')
        except OSError as e:messagebox.showerror('Không lưu được',str(e))
    def translate(self):
        src=self.src.get('1.0','end-1c');names=self.names.get()
        if not src.strip() or self.work:return
        if self.dst.get('1.0','end-1c').strip() and not messagebox.askokcancel('Thay bản dịch?','Dịch xong sẽ thay nội dung hiện tại.'):return
        self.status.set('Đang nạp mô hình…');self.go.configure(state='disabled')
        self.profile.configure(state='disabled');self.language.configure(state='disabled')
        config=self.options[self.profile.current()]
        lang='en' if self.language.current()==1 else 'ja'
        self.work=threading.Thread(target=self.job,args=(src,names,config,lang),daemon=True);self.work.start()
    def job(self,src,names,config,lang):
        try:
            path=ROOT/config['model']
            if config['variant']=='mini_mt':
                engine=MiniMT(path,lang=lang)
            else:
                mode = config['variant']
                if lang == 'en':
                    mode = 'g4_en2vi_fast' if mode == 'g4_fast' else 'g4_en2vi'
                engine=Engine(path,mode)
            with engine as e:
                self.active=e
                if self.closing:return
                text=e.translate(src,names,lambda msg:self.results.put(('progress',msg)))
                self.results.put(('text',text))
        except Exception as e:self.results.put(('error',str(e)))
        finally:self.active=None;self.results.put(('end',None))
    def tick(self):
        while not self.results.empty():
            key,x=self.results.get_nowait()
            if self.closing:
                if key=='end':self.root.destroy();return
                continue
            if key=='progress':self.status.set(x)
            elif key=='text':self.dst.delete('1.0','end');self.dst.insert('1.0',x);self.status.set('Xong. Hãy đối chiếu trước khi dùng.')
            elif key=='error':self.status.set('Lượt dịch chưa hoàn tất.');messagebox.showerror('Không dịch được',x)
            elif key=='end':
                self.work=None;self.go.configure(state='normal')
                self.profile.configure(state='readonly');self.language.configure(state='readonly')
        self.root.after(90,self.tick)
    def close(self):
        if self.closing:return
        if self.work:
            if not messagebox.askokcancel('Đóng ứng dụng?','Lượt dịch đang chạy sẽ bị hủy.'):return
            self.closing=True;self.root.withdraw()
            if self.active:threading.Thread(target=self.active.close,daemon=True).start()
        else:self.root.destroy()

if __name__=='__main__':
    root=tk.Tk()
    try:App(root,load_config())
    except (OSError,ValueError,KeyError,TypeError) as e:messagebox.showerror('JVR 7 chưa sẵn sàng',str(e));root.destroy()
    else:root.mainloop()
