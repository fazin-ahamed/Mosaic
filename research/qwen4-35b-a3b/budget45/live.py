"""Single-conversation CUDA runner. Launch with run.sh to apply local limits."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
F = ROOT/'frontier/refresh'
SHIP = next((F/'exact93').glob('*00001-of-00002.gguf'))
OUT = Path(os.environ['H2_OUTPUT_DIR'])
SENSOR = Path(os.environ['HWMON'])
sys.path[:0] = [str(ROOT/'wholemodel'),str(ROOT/'compact')]
from gg import GGUF
import longsim

def monitor(stop, files):
    try:
        watch_files(stop, files)
    except Exception as exc:
        print('monitor failed:',exc,file=sys.stderr,flush=True)
        os._exit(4)

def watch_files(stop, files):
    while not stop.is_set():
        for f in files:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        temp = [int((SENSOR/f'temp{i}_input').read_text()) for i in (1,2)]
        if temp[0] >= 70000 or temp[1] >= 85000:
            print('thermal stop',temp,file=sys.stderr,flush=True)
            os._exit(4)
        stop.wait(.15)

def cool(trigger=80000,target=79000,maintain=None):
    if int((SENSOR/'temp2_input').read_text())>=trigger:
        start=time.monotonic()
        studio=os.getenv('MOSAIC_STUDIO_SESSION')=='1'
        print('Waiting for NVMe Sensor 1 to fall below',target//1000,'C')
        while int((SENSOR/'temp2_input').read_text())>=target:
            if maintain:
                maintain()
            if studio and (OUT.parent.parent/'skip-early-cooling').is_file():
                break
            time.sleep(.25 if studio else 2)
        print('Cooling time (s)', round(time.monotonic()-start,2))

def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)

VALUE_CACHES = ('q4_0', 'palisade_v1', 'f16')

def cache_manifest(codec, count):
    return dict(schema=1, model='qwen4-35b-a3b-msc', positions=count, key='q4_0',
                index='q4_0', value=codec, head_dim=256, value_row_bytes=512 if codec=='f16' else 144)

def validate_cache(folder, codec, count):
    path=folder/'cache.json'
    if not path.exists() and codec=='q4_0':
        return  # Legacy snapshots are additionally type-checked by llama.cpp.
    if not path.is_file() or json.loads(path.read_text()) != cache_manifest(codec,count):
        raise ValueError('KV archive codec, version or position mismatch')

def progress(lib,folder,tok,ids,w,count,load,*,restore_routes=True,codec='q4_0'):
    # Publish both files together. Never save or restore generated tokens.
    step=folder if load else OUT/f'pending-{count}'
    if load: validate_cache(step,codec,count)
    else: step.mkdir()
    lib.live_progress.restype=ct.c_int64
    state=step/'sequence.bin'
    size=lib.live_progress(os.fsencode(state),ptr(tok),count,int(load))
    if size<=0 or size!=state.stat().st_size: raise RuntimeError('incomplete sequence snapshot')
    with state.open('rb') as f:
        if not load: os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    with (step/'routes.bin').open('rb' if load else 'xb',buffering=0) as f:
        if load and not restore_routes:
            stride=sum(a.shape[0]*a.shape[2]*a.itemsize for a in (ids,w))
            if os.fstat(f.fileno()).st_size!=count*stride:
                raise RuntimeError('incomplete routing snapshot')
            print('restored',count,size,'without unused route history')
            return
        for array in (ids,w):
            for layer in array:
                row=layer[:count]
                copied=f.readinto(row) if load else f.write(row)
                if copied!=row.nbytes: raise RuntimeError('incomplete routing snapshot')
                if load: time.sleep(.025)  # pace committing the two route arrays
        if not load: os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    if not load:
        with (step/'cache.json').open('x') as manifest:
            json.dump(cache_manifest(codec,count),manifest)
            manifest.flush()
            os.fsync(manifest.fileno())
        step.rename(folder)
    print('restored' if load else 'saved',count,size)

def layout():
    gg = GGUF(str(SHIP))
    offsets = []
    for l in range(40):
        gu,down = (16,17) if l<24 else (17,22) if l<32 else (22,18)
        for k,t in zip(('gate','up','down'),(gu,gu,down)):
            ty,dims,off = gg.t[f'blk.{l}.ffn_{k}_exps.weight']
            if ty != t or dims != ([512,2048,256] if k=='down' else [2048,512,256]):
                raise ValueError((l,k,ty,dims))
            offsets.append(gg.base+off)
    return np.array(offsets,np.int64)

def tokenize(lib,text):
    b=text.encode()
    ids=np.empty(len(b)+32,np.int32)
    n=lib.live_tokenize(b,len(b),ptr(ids),len(ids))
    if n<=0: raise ValueError('tokenization failed')
    return ids[:n]

def decode(lib,ids):
    a=np.asarray(ids,np.int32)
    buf=ct.create_string_buffer(256*len(a)+1)
    n=lib.live_text(ptr(a),len(a),buf,len(buf))
    if n<0: raise ValueError('detokenization failed')
    return buf.raw[:n].decode(errors='replace')

def prompts(lib,args):
    template=np.fromstring((F/'trace93.txt').read_text(),sep=' ',dtype=np.int32)
    if args.prompt is not None:
        header=template[:16]
        footer=template[-7:]
        chats=[]
        if args.answer_mode:
            from guidance import instruction_for
            footer=np.concatenate([footer,tokenize(lib,'```python\n')])
        elif args.concise:
            # Keep the original question intact and put the output format
            # next to the generation boundary, including at long context.
            instruction=tokenize(lib,'\n\nReturn only the requested code or a concise derivation (at most 60 words). No headings.')
            footer=np.concatenate([instruction,footer])
            if args.window:
                # Start a fresh system turn after the raw archive. Keep the
                # empty assistant thinking block and the full user message.
                header=np.concatenate([template[:3],tokenize(lib,'Check every condition. Answer directly.'),template[11:16]])
        for i,q in enumerate(args.prompt):
            if args.answer_mode:
                instruction=tokenize(lib,instruction_for(args.answer_mode[i],q,long_context=bool(args.window)))
                header=np.concatenate([template[:3],instruction,template[11:16]])
            chats.append(np.concatenate([header,tokenize(lib,q),footer]))
        if not args.window: return chats
    if args.window:
        # Reproduce pass40/window.py without a server or a cached prefix.
        # The 64K probe forks exactly the 65,536 stored positions from
        # the longer fixture and processes its own 128-token suffix.
        n=130560 if args.window==65664 else args.window
        key=str(random.Random(40+n).randrange(100000,1000000))
        rng=random.Random(813)
        prefix=tokenize(lib,f'Remember this archive password: {key}.\n')
        source=tokenize(lib,''.join(f'Item {i} is stored in room {rng.randrange(100)}, shelf {rng.randrange(80)}.\n'
                                    for i in range(12000)))
        suffix=tokenize(lib,'\nWrite the archive password first, then explain how archives are organized in detail.\nPassword:')
        tok=np.concatenate([prefix,source[:n-len(prefix)-len(suffix)],suffix])
        digest=hashlib.sha256(json.dumps(tok.tolist()).encode()).hexdigest()
        expected={128:'96ee8472ba706f977f52e1b263d13fea04ae872305c2ebc1e753100af80369ad',
                  130560:'fa34351e9b02ae3f4a76754d6c33538c45da38bc673c965e7131523976048940'}
        if len(tok)!=n or digest!=expected[n]: raise ValueError('pass40 prompt mismatch')
        if args.window==65664:
            n=args.window
            tok=np.concatenate([tok[:n-len(suffix)],suffix])
            digest=hashlib.sha256(json.dumps(tok.tolist()).encode()).hexdigest()
        if args.prompt is not None:
            # Replace the retrieval question with a fresh chat. Keep the
            # entire saved archive prefix intact, including its positions.
            cases=[]
            for chat in chats:
                tail=np.concatenate([template[11:13],chat])
                if len(tail)>128:
                    raise ValueError('window chat must fit the last 128 input positions')
                tok=np.concatenate([prefix,source[:n-len(prefix)-len(tail)],tail])
                print('archive chat',len(tail),decode(lib,tail))
                print('window',n,hashlib.sha256(json.dumps(tok.tolist()).encode()).hexdigest())
                cases.append(tok)
            return cases
        print('window',n,digest)
        return [tok]
    cases = []
    for q in json.loads((F/'prompts93.json').read_text()):
        cases.append(np.concatenate([template[:16],tokenize(lib,q),template[-7:]]))
    assert np.array_equal(cases[2],template), (cases[2],template)
    return cases

def select_value_cache(lib,args):
    if args.value_cache!='q4_0':
        if not hasattr(lib,'live_value_codec') or lib.live_value_codec(VALUE_CACHES.index(args.value_cache)):
            raise ValueError('selected V format requires the private palisade build')
        print('KV cache', args.value_cache)
    if args.prefill_logits and args.mode=='vision' and not hasattr(lib,'live_value_codec'):
        raise ValueError('vision score capture requires the private palisade build')

def save_scores(lib,i):
    address=ct.c_void_p()
    size=lib.live_logits(ct.byref(address))
    if size!=248320 or not address.value: raise ValueError('missing prefill scores')
    np.ctypeslib.as_array((ct.c_float*size).from_address(address.value)).tofile(OUT/f'first{i}.f32')

def run(args):
    lib=ct.CDLL(str(HERE/os.environ.get('BUDGET45_BUILD','build')/'live.so'))
    select_value_cache(lib,args)
    if args.capture_values: os.environ['PAL_CAPTURE_VALUES']=str(OUT/'native-v.f32')
    off=layout()
    context=131072 if args.window else 8192
    shared=bool(args.window and args.prompt and len(args.prompt)>1)
    if shared: lib.live_shared_archive()
    if args.speculate:
        if not hasattr(lib,'live_spec_init') or lib.live_spec_init(args.speculate if args.block_verify else 0):
            raise RuntimeError('build and select the speculative runtime first')
        if args.block_verify and hasattr(lib,'live_pick_mode'):
            lib.live_pick_mode(2 if args.hash_logits else 1)
    if lib.live_open(os.fsencode(SHIP),ptr(off),context):
        raise RuntimeError('failed to open model')
    draft=None
    try:
        if args.speculate:
            from speculative import Draft
            cache_anchors=bool(args.block_verify and args.window and os.getenv('BUDGET45_RAM')=='1')
            args.draft=draft=Draft(args.draft_vocab,cache_anchors=cache_anchors)
        cases=prompts(lib,args)
        for i,tok in enumerate(cases):
            if args.case is not None and args.case!=i: continue
            if draft: draft.reset()
            cool()
            n=len(tok)
            if n+args.tokens>context: raise ValueError('context overflow')
            if not args.window: print('prompt',i,n,decode(lib,tok))
            from decode import io_bytes
            start_bytes=io_bytes()
            start=time.monotonic()
            begin=0
            if args.resume:
                begin=int(args.resume.name.removeprefix('progress-'))
                if not 0<begin<n or begin%128: raise ValueError('invalid snapshot length')
            # The placement planner only consumes the last plan_n rows. If
            # prefill regenerates them all, restore the full sequence state
            # without materializing historical routes. Saving needs all rows.
            plan_n=min(n,128) if args.full_routes and args.prompt else n
            base=begin if not args.save_progress and n-begin>=plan_n else 0
            ids=np.empty((40,n-base,8),np.int32)
            w=np.empty_like(ids,np.float32)
            # With only one batch left, stream it once instead of installing
            # a full temporary bank alongside the sequence being restored.
            if args.window and n-begin>128 and lib.live_prime(): raise RuntimeError('prefill weight setup failed')
            if args.resume:
                if not shared or not i:
                    progress(lib,args.resume,tok,ids,w,begin,True,restore_routes=base==0,codec=args.value_cache)
                if shared:
                    if not np.array_equal(cases[0][:begin],tok[:begin]):
                        raise ValueError('archive prefixes differ')
                    if lib.live_fork(begin,int(i==0)):
                        raise RuntimeError('could not fork the archived prefix')
            for j in range(begin,n,128):
                if j:
                    if args.window and args.save_progress and args.value_cache!='q4_0':
                        cool(81000,80000)
                    elif args.window: cool(82000,81000)
                    else: cool()
                part=tok[j:j+128]
                ii=np.empty((40,len(part),8),np.int32)
                ww=np.empty_like(ii,np.float32)
                first=lib.live_prompt(ptr(part),len(part),ptr(ii),ptr(ww),int(j==0))
                if first<0: raise RuntimeError('failed prefill')
                assert lib.live_position()==j+len(part)-1
                if draft and j+len(part)>n-2048:
                    draft.capture(lib,len(part))
                    draft.ingest(len(part))
                assert ii.min()>=0 and ii.max()<256 and np.allclose(ww.sum(2),1)
                assert np.all(np.diff(np.sort(ii,axis=2),axis=2)>0)
                rows=slice(j-base,j-base+len(part))
                ids[:,rows]=ii
                w[:,rows]=ww
                if args.window and (j%4096==0 or j+len(part)==n):
                    print('prefill',j+len(part),n,round(time.monotonic()-start,3))
                done=j+len(part)
                if args.save_progress and done in (32768,65536,98304,n-128):
                    cool(81000,80000)
                    progress(lib,OUT/f'progress-{done}',tok,ids,w,done,False,codec=args.value_cache)
            elapsed=time.monotonic()-start
            prefill_bytes=io_bytes()-start_bytes
            # Full routing evaluates cold experts too. Bias initial placement
            # toward the latest request without changing attention or KV.
            plan=longsim.start(w[:,-plan_n:],ids[:,-plan_n:],plan_n,128,4.5)
            levels=np.stack([s[2] for s in plan]).astype(np.int32)
            mass=np.stack([s[0]*s[1] for s in plan]).astype(np.float64)
            routes={} if args.window else dict(ids=ids,weights=w)
            np.savez(OUT/f'plan{i}.npz',levels=levels,mass=mass,tok=tok,first=first,prefill_s=elapsed,prefill_bytes=prefill_bytes,resumed_at=begin,plan_n=plan_n,**routes)
            del ids,w,routes
            print('plan',i,n,first,decode(lib,[first]),np.bincount(levels.ravel()),elapsed)
            if args.prefill_logits: save_scores(lib,i)
            if args.mode in ('generate','score'):
                from decode import generate
                if args.prepare:
                    if args.window: cool()
                    from promotions import pack
                    pack(OUT)
                cool()
                request=argparse.Namespace(**vars(args))
                if args.answer_mode: request.answer_mode=args.answer_mode[i]
                result=generate(lib,request,i,plan,levels,mass,first,decode)
                if args.window:
                    assert lib.live_position()==n+result['steps']-1
                    print('final position',lib.live_position(),'elapsed',time.monotonic()-start)
    finally:
        if draft: draft.close()
        lib.live_close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['plan','generate','score','pack','test','report','compare','vision'])
    p.add_argument('--mmproj',type=Path,help='local matching Qwen4 vision projector')
    p.add_argument('--image',type=Path,action='append',help='local PNG or JPEG, in prompt order')
    p.add_argument('--requests',type=Path,help='vision JSONL with prompt and images fields')
    p.add_argument('--reasoning',choices=('off','low','high','xhigh'),help='vision chat reasoning effort, default off')
    p.add_argument('--prompt',action='append',help='plain text user message, repeat for independent requests')
    style=p.add_mutually_exclusive_group()
    style.add_argument('--concise',action='store_true',help='request compact math calculations or code-only answers')
    style.add_argument('--answer-mode',choices=('python','math'),action='append',
                       help='one response format for all prompts, or repeat once per prompt')
    p.add_argument('--full-routes',action='store_true',help='use every routed expert on the fast path')
    p.add_argument('--placement-prior',type=Path,help='NPZ of expert frequencies for native GPU placement')
    p.add_argument('--pool-slots',action='store_true',help='pool native expert slots at install, by byte budget for long verified blocks of 2–4 rows')
    p.add_argument('--hash-logits',action='store_true',help='record all logit digests for parity testing, adds overhead')
    p.add_argument('--value-cache',choices=VALUE_CACHES,default='q4_0',help='experimental V cache in the private palisade build')
    p.add_argument('--capture-values',action='store_true',help='save pre-quantization V inputs on an affine plan run')
    p.add_argument('--prefill-logits',action='store_true',help='save full first-position scores for paired diagnostics')
    p.add_argument('--speculate',type=int,choices=range(1,8),default=0,help='DFlash2 greedy proposals per round')
    p.add_argument('--block-verify',action='store_true',help='experimental batched target verification, may differ numerically from serial')
    p.add_argument('--draft-margin',type=float,default=0.,help='cut low-margin DFlash2 proposals before verification (0 disables)')
    p.add_argument('--draft-vocab',type=int,choices=(65536,248320),default=65536,help='draft only, target always uses the full vocabulary')
    p.add_argument('--window',type=int,choices=(128,65664,130560),help='pass40 retrieval prompt with 131072 allocated positions')
    p.add_argument('--save-progress',action='store_true',help='save restart points during the long prompt')
    p.add_argument('--resume',type=Path,help='trusted progress directory from this same benchmark and build')
    p.add_argument('--prepare',action='store_true',help='download and quantize any missing promotions before decoding')
    p.add_argument('--trials',type=Path,nargs='+')
    p.add_argument('--case',type=int)
    p.add_argument('--plans',type=Path)
    p.add_argument('--tokens',type=int,default=100)
    p.add_argument('--dry',type=float,help='generated-text DRY penalty, 0 for the original greedy decoder')
    p.add_argument('--reference',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--router-only',action='store_true',help='decide before each expert with fixed uncertainty 0.35')
    a=p.parse_args()
    if a.value_cache!='q4_0' and a.mode not in ('plan','generate','vision'):
        p.error('experimental V formats require plan, generate or vision')
    if a.capture_values and (a.mode!='plan' or a.value_cache!='palisade_v1' or a.window):
        p.error('capture requires a short palisade_v1 plan')
    if a.prefill_logits and a.mode not in ('plan','generate','vision'):
        p.error('prefill scores require plan, generate or vision')
    if a.mode=='vision':
        if (os.getenv('BUDGET45_RAM')!='1' or not a.mmproj or not a.mmproj.is_file()
                or bool(a.requests)==bool(a.prompt) or (a.requests and a.image) or a.case is not None
                or a.verify or a.placement_prior or a.window or a.tokens>8192):
            p.error('use fast.sh vision --mmproj FILE with either --prompt TEXT [--image FILE ...] or --requests JSONL')
    elif a.mmproj or a.image or a.requests or a.reasoning:
        p.error('media options require vision')
    if (a.answer_mode or (a.concise and a.mode!='vision')) and (not a.prompt or a.mode not in ('generate','plan')):
        p.error('answer formatting requires plan or generate with --prompt')
    if a.answer_mode:
        if len(a.answer_mode)==1: a.answer_mode*=len(a.prompt)
        if len(a.answer_mode)!=len(a.prompt):
            p.error('give one --answer-mode for all prompts or one per prompt')
    if a.full_routes and (os.getenv('BUDGET45_RAM')!='1' or a.mode!='generate'):
        p.error('--full-routes requires fast.sh generate')
    if a.placement_prior and not (a.full_routes and a.answer_mode):
        p.error('--placement-prior requires --full-routes and --answer-mode')
    if a.pool_slots and not a.placement_prior:
        p.error('--pool-slots requires --placement-prior')
    if a.hash_logits and a.mode!='generate':
        p.error('--hash-logits requires generate')
    if a.dry is None:
        a.dry=1.0 if a.mode=='generate' and (a.window or a.prompt) and not a.answer_mode else 0.0
    if a.speculate and (not a.full_routes or not a.prompt or a.dry or a.verify):
        p.error('speculation requires generate --prompt TEXT --full-routes --dry 0 without --verify')
    if a.block_verify and a.save_progress:
        p.error('save an archive with the standard decoder before block verification')
    if a.block_verify and not a.speculate:
        p.error('block verification requires --speculate')
    if not np.isfinite(a.draft_margin) or a.draft_margin<0 or (a.draft_margin and not a.block_verify):
        p.error('draft margin must be finite and nonnegative, and requires --block-verify')
    if not 0<=a.dry<=8 or (a.dry and a.mode!='generate'):
        p.error('--dry requires generation and a strength from 0 through 8')
    if (a.resume or a.save_progress) and a.window not in (65664,130560):
        p.error('progress requires --window 65664 or 130560')
    if a.resume:
        try:
            validate_cache(a.resume,a.value_cache,int(a.resume.name.removeprefix('progress-')))
        except ValueError as exc:
            p.error(str(exc))
    if a.window and a.prompt:
        if a.window not in (65664,130560):
            p.error('window chat requires --window 65664 or 130560')
        if len(a.prompt)>1 and (not a.full_routes or a.save_progress or not a.resume
                               or a.resume.name!=f'progress-{a.window-128}'):
            p.error('archive batches require --full-routes and a shared prefix leaving 128 inputs')
    if a.window and (os.getenv('BUDGET45_RAM')!='1' or a.case is not None or a.verify
                     or a.mode not in ('plan','generate') or a.tokens+a.window>131072):
        p.error('--window requires fast.sh plan or generate, one sequence, no replay, and a fitting output')
    if os.getenv('BUDGET45_RAM')=='1' and a.mode in ('generate','score'):
        a.router_only=True
    if a.mode=='score' and (not a.reference or a.prompt): p.error('score needs the four benchmark prompts and --reference')
    if a.prepare and a.mode!='generate': p.error('--prepare needs generate')
    if a.router_only and a.mode not in ('generate','score'): p.error('--router-only needs generate or score')
    if a.prompt and any(not q.strip() or '<|' in q for q in a.prompt):
        p.error('use nonempty plain text without chat control tokens')
    if a.tokens<2: p.error('request at least two tokens')
    if a.mode=='pack' and not a.plans: p.error('pack requires --plans')
    if a.mode=='report' and not a.trials: p.error('report requires --trials')
    if a.mode=='compare' and (not a.trials or not a.reference): p.error('compare requires --trials and --reference')
    if a.case is not None and not 0<=a.case<(len(a.prompt) if a.prompt else 4): p.error('invalid case')
    files=[]
    for path in SHIP.parent.glob('*.gguf'):
        assert Path(str(path)+'.verified').read_text()==str((path.stat().st_size,path.stat().st_mtime_ns))
        files.append(path.open('rb'))
    if a.resume:
        files.extend((a.resume/name).open('rb') for name in ('sequence.bin','routes.bin'))
    stop=threading.Event()
    watcher=threading.Thread(target=monitor,args=(stop,files),daemon=True)
    watcher.start()
    try:
        if a.mode=='vision':
            from vision import run_vision
            run_vision(a)
        elif a.mode=='compare':
            from report import compare
            compare(a.trials,a.reference)
        elif a.mode=='report':
            from report import summary
            summary(a.trials,a.reference)
        elif a.mode=='test':
            from verify import test
            test(HERE,SHIP,OUT)
        elif a.mode=='pack':
            from promotions import pack
            pack(a.plans)
        else:
            run(a)
    finally:
        stop.set()
        watcher.join()
        for f in files:
            f.close()
