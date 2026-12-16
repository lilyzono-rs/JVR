"""Small offline multilingual sentence encoders, pinned weights and tokenizer bytes."""
from pathlib import Path
import hashlib

HUB = Path.home()/'.cache/huggingface/hub'
FILES = (
    ('Xenova/multilingual-e5-small', '761b726dd34fb83930e26aab4e9ac3899aa1fa78',
     ('onnx/model_int8.onnx',118054593,'4d24e2bc01a447951524466ef533e52944bf48509e6552810bcee1a2711cb02c'),
     ('tokenizer.json',17082730,'0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39')),
    ('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42',
     ('onnx/model_quint8_avx2.onnx',118453870,'98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f'),
     ('tokenizer.json',9081518,'2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8')),
)
NBYTES = sum(f[1] for spec in FILES for f in spec[2:])


def paths(spec, root=HUB):
    repo, revision, *items = spec
    folder = root/('models--'+repo.replace('/','--'))/'snapshots'/revision
    results = []
    for name, size, digest in items:
        p = folder/name
        with p.open('rb') as f:
            if p.stat().st_size != size or hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Bad embedding resource: '+name)
        results.append(p)
    return results


class Encoder:
    def __init__(self, spec, prefix):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        model, tokenizer = paths(spec)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id('<pad>') or 0, pad_token='<pad>')
        self.prefix = prefix

    def encode(self, texts):
        import numpy as np
        batches = []
        for a in range(0,len(texts),24):
            seq = self.tokenizer.encode_batch([self.prefix+s for s in texts[a:a+24]])
            x = np.asarray([s.ids for s in seq],dtype=np.int64)
            mask = np.asarray([s.attention_mask for s in seq],dtype=np.int64)
            args = dict(input_ids=x,attention_mask=mask,token_type_ids=np.zeros_like(x))
            y = self.session.run(None,{p.name:args[p.name] for p in self.session.get_inputs()})[0]
            if y.ndim==3:
                y = (y*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1,keepdims=True)
            batches.append(y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-8))
        return np.concatenate(batches)


class Match:
    def __init__(self):
        self.models = [Encoder(FILES[0],'query: '),Encoder(FILES[1],'')]

    def similarities(self, texts):
        # Sentence embeddings only compare candidate meanings, not grammar or the benchmark grades.
        unique = list(dict.fromkeys(texts))
        e5, mini = [m.encode(unique) for m in self.models]
        index = {s:i for i,s in enumerate(unique)}
        scores = (e5 @ e5.T)*2.5 + (mini @ mini.T)*.5
        return lambda a,b: float(scores[index[a],index[b]])
