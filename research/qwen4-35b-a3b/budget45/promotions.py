"""Fetch only requested Q8 expert slices and publish reusable Q3_K / Q4_K blocks."""
import ctypes as ct
import fcntl
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
from gg import GGUF
from fetch import D, U

ROOT = Path(__file__).resolve().parent/'packs'
REV = '3260a77d6f04ad2a5b227b1915b6a1d148140fad'
SOURCE = U.replace('/main/', f'/{REV}/') + 'Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
BANK = ROOT/'experts.bin'
INDEX = ROOT/'index.json'
ROLES = ('gate','up','down')
SIZE = {2:330*4096,3:432*4096}

def index():
    if not INDEX.exists(): return {}
    data=json.loads(INDEX.read_text())
    if data['source']!=SOURCE: raise ValueError('wrong Q8 revision')
    return data['blocks']

def locate(levels):
    offsets=np.full((40,256),-1,np.int64)
    blocks=index()
    if not BANK.is_file(): raise ValueError('Run generate with --prepare for missing expert packs.')
    with BANK.open('rb') as f:
        if os.getenv('BUDGET45_RAM')=='1':
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_RANDOM)
        for l,e in zip(*np.where(levels>=2)):
            q=int(levels[l,e])
            key=f'{l}.{e}.{q}'
            if key not in blocks: raise ValueError(f'{key} missing. Run generate with --prepare for this prompt.')
            off,sha=blocks[key]
            f.seek(off)
            if hashlib.sha256(f.read(SIZE[q])).hexdigest()!=sha:
                raise ValueError(f'invalid block {key}')
            offsets[l,e]=off
    return offsets

def pack(folder):
    from lab import base, dequant
    base.ggml_quantize_chunk.restype=ct.c_size_t
    base.ggml_quantize_chunk.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]+[ct.c_int64]*3+[ct.c_void_p]
    ROOT.mkdir(exist_ok=True)
    with BANK.open('ab',buffering=0) as out, ThreadPoolExecutor(8) as net, ThreadPoolExecutor(2) as cpu:
        fcntl.flock(out,fcntl.LOCK_EX|fcntl.LOCK_NB)
        blocks=index()
        levels=np.stack([np.load(path)['levels'] for path in sorted(folder.glob('plan*.npz'))])
        assert levels.shape[1:]==(40,256) and levels.min()>=0 and levels.max()<=3
        jobs=[(l,e,q) for l in range(40) for e in range(256) for q in (2,3)
              if q in levels[:,l,e] and f'{l}.{e}.{q}' not in blocks]
        step=34*32768
        print('pending',len(jobs),'max payload',len(jobs)*step*3)
        if not jobs: return
        gg=GGUF(SOURCE)
        start=time.monotonic()
        fetched=0
        for l in range(40):
            wanted=[(e,q) for layer,e,q in jobs if l==layer]
            if not wanted: continue
            im=np.load(D+f'imat{l}.npz')
            im={r:im[r] for r in ROLES}
            def fetch(e,role):
                name=f'blk.{l}.ffn_{role}_exps.weight'
                assert gg.t[name][:2]==(8,[512,2048,256] if role=='down' else [2048,512,256])
                for attempt in range(4):
                    try: return gg.raw(name,(e,256))
                    except Exception as err:
                        if attempt==3: raise
                        print('retry',l,e,role,type(err).__name__)
                        time.sleep(2**attempt)
            pending={(e,r):net.submit(fetch,e,r) for e in sorted({e for e,q in wanted}) for r in ROLES}
            def convert(job):
                e,q=job
                result=[]
                for r in ROLES:
                    shape=(2048,512) if r=='down' else (512,2048)
                    x=dequant(pending[e,r].result(),8,shape)
                    h=im[r][e]
                    h=np.ascontiguousarray(h/max(h.mean(),1e-30)+1e-4,np.float32)
                    assert np.isfinite(x).all() and np.isfinite(h).all() and len(h)==shape[1]
                    y=np.empty(SIZE[q]//3,np.uint8)
                    n=base.ggml_quantize_chunk(9+q,x.ctypes.data,y.ctypes.data,0,*shape,h.ctypes.data)
                    if n!=len(y): raise ValueError('quantized size')
                    result.append(y.tobytes())
                return b''.join(result)
            for (e,q),buf in zip(wanted,cpu.map(convert,wanted)):
                pos=out.tell()
                if out.write(buf)!=len(buf): raise OSError('short write')
                blocks[f'{l}.{e}.{q}']=[pos,hashlib.sha256(buf).hexdigest()]
            fetched+=step*len(pending)
            os.fsync(out.fileno())
            os.posix_fadvise(out.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            tmp=INDEX.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(source=SOURCE,blocks=blocks)))
            tmp.replace(INDEX)
            print('layer',l,'packed',len(blocks),'bytes',out.tell(),'fetched',fetched,'seconds',round(time.monotonic()-start,2))
