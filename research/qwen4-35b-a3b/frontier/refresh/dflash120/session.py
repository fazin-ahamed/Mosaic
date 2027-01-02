"""Run the Unified checkpoint with a verified archive and live target features."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

import numpy as np

from live import SHIP, OUT, HERE, F, monitor, layout, tokenize, decode, ptr, cool
from speculative import Draft, speculate
from decode import logit_digest, io_bytes

ARCHIVE = OUT.parent.parent/'run-20261230-long100/prefix'
STATE = ARCHIVE/'prefix-130048.bin'
PREFIX = 130048
CTX = 131072
PROMPTS = Path(__file__).with_name('prompts.json')
# Studio writes its logs outside the research tree.
PRIORS = HERE.parents[2]/'artifacts/goal_loop/run-20261228-council/residency/final/priors.npz'

def digest(ids):
    return hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest()

def document(lib):
    key=(ARCHIVE/'key.txt').read_text()
    rng=random.Random(813)
    head=tokenize(lib,f'Remember this archive password: {key}.\n')
    body=tokenize(lib,''.join(f'Item {i} is stored in room {rng.randrange(100)}, shelf {rng.randrange(80)}.\n' for i in range(12000)))
    doc=np.concatenate((head,body))
    meta=json.loads((ARCHIVE/'prefix.json').read_text())
    if meta['count']!=PREFIX or digest(doc[:PREFIX])!=meta['digest'] or STATE.stat().st_size!=meta['size']:
        raise ValueError('archive signature mismatch')
    return doc

def chat(lib,q):
    template=np.fromstring((F/'trace93.txt').read_text(),sep=' ',dtype=np.int32)
    return np.concatenate((tokenize(lib,'\n'),template[:16],tokenize(lib,q),template[-7:]))

def cases(lib,args,doc):
    if args.mode=='generate':
        q=args.prompt
        if args.document:
            text=args.document.read_text(encoding='utf-8')
            if '<|' in text: raise ValueError('use plain text without chat delimiters')
            q=text+'\n\n'+q
        tok=chat(lib,q)[1:]
        if len(tok)+args.tokens>CTX: raise ValueError('context overflow')
        yield 'custom',tok,args.tokens
        return
    # Input metadata only. Never provide target continuations to the generator.
    tasks=json.loads(PROMPTS.read_text())
    for task in tasks:
        name=task['task']
        if args.tasks and name not in args.tasks: continue
        q=task['question']
        n=task['input_tokens']
        suffix=tokenize(lib,q) if name=='archive' else chat(lib,q)
        tok=np.concatenate((doc[:n-len(suffix)],suffix))
        if digest(tok)!=task['prompt_sha256']:
            raise ValueError(f'{name} prompt mismatch: {decode(lib,suffix)!r}')
        yield name,tok,{'archive':256,'code':639}.get(name,255)

def residency_prior():
    # The prior affects location only. All 256 experts per layer remain
    # addressable with their shipped precision for every verification row.
    with np.load(PRIORS,allow_pickle=False) as priors:
        prior=np.ascontiguousarray((priors['long_math']+priors['long_python'])*.5,np.float64)
    if prior.shape!=(40,256) or not np.isfinite(prior).all():
        raise ValueError('invalid residency prior')
    return prior

def prepare(lib,args,tok):
    prior=residency_prior()
    slots=np.zeros(prior.shape,np.int32)
    if getattr(args,'capacity',None) is None:
        np.put_along_axis(slots,prior.argsort(axis=1)[:,-128:],1,axis=1)
    else:
        rank=np.argsort(np.argsort(-prior,axis=1,kind='stable'),axis=1)
        slots[:]=rank<np.asarray(args.capacity)[:,None]
    if lib.live_fixed_begin(ptr(slots),ptr(prior)):
        raise RuntimeError('fixed bank setup failed')
    start=PREFIX if args.mode=='suite' else 0
    pace=getattr(args,"prefill_pace",cool)
    for j in range(start,len(tok),128):
        pace(82000,81000)
        part=tok[j:j+128]
        ids=np.empty((40,len(part),8),np.int32)
        weights=np.empty_like(ids,np.float32)
        first=lib.live_prompt(ptr(part),len(part),ptr(ids),ptr(weights),int(j==0))
        if first<0 or lib.live_position()!=j+len(part)-1:
            raise RuntimeError('suffix prefill failed')
        if args.draft and j+len(part)>len(tok)-2048:
            args.draft.capture(lib,len(part))
            args.draft.ingest(len(part))
        if ids.min()<0 or ids.max()>=256 or not np.allclose(weights.sum(2),1):
            raise RuntimeError('invalid prefill routes')
    if lib.live_fixed_ready(): raise RuntimeError('decode transition failed')
    if args.draft: args.draft.sync()
    return first

def generate(lib,args,name,tok,limit):
    start=time.monotonic()
    tokens=[prepare(lib,args,tok)]
    if getattr(args,'emit',None):
        args.emit(tokens)
    setup=time.monotonic()-start
    n=limit-1
    ids=np.empty((n,40,8),np.int32)
    w=np.empty_like(ids,np.float32)
    lev=np.empty_like(ids,np.uint8)
    stats=np.empty((n,5),np.float64)
    gaps=np.empty(n)
    digests=[logit_digest(lib)] if args.hash_logits else []
    info=None
    before=io_bytes()
    start=time.monotonic()
    if args.draft:
        _,info=speculate(lib,args,tokens,ids,w,lev,stats,gaps,digests,decode,logit_digest)
    else:
        for j in range(n):
            if lib.live_eog(tokens[-1]): break
            value=ct.c_int(tokens[-1])
            token=ct.c_int()
            if (lib.live_trial(ct.byref(value),1,ct.byref(token)) or
                    lib.live_keep(ptr(ids[j]),ptr(w[j]),ptr(lev[j]),ptr(stats[j])) or
                    lib.live_end_trial()):
                raise RuntimeError('serial step failed')
            tokens.append(token.value)
            if args.hash_logits: digests.append(logit_digest(lib))
    elapsed=time.monotonic()-start
    steps=len(tokens)-1
    if lib.live_position()!=len(tok)+steps-1 or not np.all(lev[:steps]==1):
        raise RuntimeError('incomplete commit or expert evaluation')
    if np.any(np.diff(np.sort(ids[:steps],axis=2),axis=2)<=0) or not np.allclose(w[:steps].sum(2),1):
        raise RuntimeError('invalid decode routes')
    eos=bool(lib.live_eog(tokens[-1]))
    visible=max(0,steps-int(eos))
    return dict(task=name,prompt_sha256=digest(tok),input_tokens=len(tok),tokens=tokens,
                stop='eos' if eos else 'limit',text=decode(lib,tokens[:-1] if eos else tokens),
                setup_s=setup,decode_s=elapsed,visible=visible,tok_s=visible/elapsed,
                disk_bytes=io_bytes()-before,logits=digests,speculation=info,swap_bytes=lib.live_swap_bytes(),
                routes=hashlib.sha256(ids[:steps].tobytes()).hexdigest(),
                route_weights=hashlib.sha256(w[:steps].tobytes()).hexdigest(),
                graph_replays=lib.live_graph_replays())

def execute(lib,args,inputs):
    args.block_verify=True
    args.answer_mode=None
    lib.live_full_routes(1)
    lib.live_swap_bytes.restype=ct.c_uint64
    lib.live_retile(args.retile)
    lib.live_sampling(ct.c_float(0))
    args.draft=Draft(args.draft_vocab) if args.speculate else None
    try:
        total=seconds=0
        with (OUT/'answers.jsonl').open('x') as output:
            for i,(name,tok,limit) in enumerate(inputs):
                if args.draft: args.draft.reset()
                if args.mode=='suite' and lib.live_fork(PREFIX,int(i==0)):
                    raise RuntimeError('archive fork failed')
                row=generate(lib,args,name,tok,limit)
                print(json.dumps(row),file=output,flush=True)
                if args.mode=='generate': print(row['text'])
                total+=row['visible']
                seconds+=row['decode_s']
                print(name,row['visible'],round(row['tok_s'],2),row['stop'],row['speculation'])
        print('visible decode',total,seconds,total/seconds)
    finally:
        if args.draft: args.draft.close()

def run(lib,args):
    doc=None
    if args.mode=='suite':
        doc=document(lib)
        lib.live_progress.restype=ct.c_int64
        loaded=lib.live_progress(os.fsencode(STATE),ptr(doc),PREFIX,2)
        if loaded!=STATE.stat().st_size or lib.live_position()!=PREFIX-1:
            raise RuntimeError(f'failed to restore prefix, {loaded} bytes')
        print('restored',PREFIX,loaded)
    inputs=list(cases(lib,args,doc))
    print('matched prompts',[(name,len(tok),limit) for name,tok,limit in inputs])
    if args.probe: return
    execute(lib,args,inputs)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['generate','suite'])
    p.add_argument('--probe',action='store_true')
    p.add_argument('--prompt')
    p.add_argument('--document',type=Path)
    p.add_argument('--tokens',type=int,default=256)
    p.add_argument('--speculate',type=int,choices=range(8),default=3)
    p.add_argument('--draft-margin',type=float,default=.15)
    p.add_argument('--copy-min',type=int,default=8,choices=[0,4,6,8,12])
    p.add_argument('--hash-logits',action='store_true')
    p.add_argument('--tasks',nargs='+',choices=['archive','math','python','recall','code'])
    p.add_argument('--retile',type=int,choices=[0,8,16,32,64])
    p.add_argument('--draft-vocab',type=int,choices=[65536,248320],default=65536)
    args=p.parse_args()
    if args.retile is None: args.retile=16 if args.speculate else 0
    if (args.mode=='suite' and (args.prompt or args.document)) or (args.mode=='generate' and args.tasks):
        p.error('use --tasks with suite and --prompt/--document with generate')
    if args.mode=='generate' and (not args.prompt or '<|' in args.prompt or args.tokens<2):
        p.error('provide a plain prompt and at least two output tokens')
    if not np.isfinite(args.draft_margin) or args.draft_margin<0: p.error('invalid margin')
    lib=ct.CDLL(str(HERE/os.environ['BUDGET45_BUILD']/'live.so'))
    files=[]
    for path in SHIP.parent.glob('*.gguf'):
        if Path(str(path)+'.verified').read_text()!=str((path.stat().st_size,path.stat().st_mtime_ns)):
            raise ValueError('unverified checkpoint')
        files.append(path.open('rb'))
    if len(files)!=2: raise ValueError('check both GGUF shards')
    if args.mode=='suite': files.append(STATE.open('rb'))
    stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stop,files),daemon=True)
    watcher.start()
    try:
        if args.mode=='suite': lib.live_shared_archive()
        # Keep the same pending-state allocation and archive layout for
        # width-one comparisons. Serial decoding never instantiates a draft.
        if lib.live_spec_init(args.speculate or 3): raise RuntimeError('spec init')
        if args.speculate: lib.live_pick_mode(2 if args.hash_logits else 1)
        off=layout()
        if lib.live_open(os.fsencode(SHIP),ptr(off),CTX): raise RuntimeError('live open')
        try:
            run(lib,args)
        finally:
            lib.live_close()
    finally:
        stop.set()
        watcher.join()
        for f in files: f.close()

if __name__=='__main__':
    main()
