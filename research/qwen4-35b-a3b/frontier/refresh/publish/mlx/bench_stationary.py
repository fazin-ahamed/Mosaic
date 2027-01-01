"""Synchronized one-layer benchmark with trained Apple Q4 weights and embeddings."""
from pathlib import Path
import argparse,hashlib,json,os,time,random,urllib.request
import mlx.core as mx
import numpy as np
from experts import Routed
from engine import Engine
from stationary import Stationary
from mlx_lm.layers.moe import SwitchGLU

if not __debug__:
    raise SystemExit("Benchmark checks require Python without -O")
root=Path(__file__).resolve().with_name("stationary_fixture")
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cache",type=Path,default=root/".cache")
parser.add_argument("--m4",action="store_true",help="Run the block cache parity and timing probe")
args=parser.parse_args()
cache=args.cache
cache.mkdir(parents=True,exist_ok=True)
out=Path(os.environ.get('H2_OUTPUT_DIR','.'))
def fetch(t,start,n,digest):
    end=start+n-1
    url=f"https://huggingface.co/{t['model']}/resolve/{t['rev']}/{t['shard']}?download=true&start={start}"
    request=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
    with urllib.request.urlopen(request,timeout=30) as response:
        if response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
            raise IOError("Server did not return the requested expert range")
        data=response.read(n+1)
    if len(data)!=n or hashlib.sha256(data).hexdigest()!=digest:
        raise IOError("Bad expert range")
    return data

data={}
for t in json.loads((root/'manifest.json').read_text()):
    p,k=t['name'].split('.')[-2:]
    pieces=[]
    for i,(f,digest) in enumerate(zip(t['parts'],t['hashes'],strict=True)):
        path=cache/f
        assert path.parent==cache
        if not path.exists():
            offset=i*1048576
            path.write_bytes(fetch(t,t['fileoffset']+offset,min(1048576,t['span_bytes']-offset),digest))
        packet=path.read_bytes()
        assert hashlib.sha256(packet).hexdigest()==digest
        pieces.append(packet)
    data[p,k]=np.frombuffer(b''.join(pieces),dtype='<u4' if k=='weight' else '<u2').reshape(t['shape'])
arrays={p:[data[p,k] for k in ('weight','scales','biases')] for p in ('up_proj','gate_proj','down_proj')}
with np.load(root/'trained_embed.npz',allow_pickle=False) as a:
    def embed(k):
        v=mx.array(a[k])
        return v if k=='weight' else v.view(mx.bfloat16)
    e=mx.dequantize(*[embed(k) for k in ('weight','scales','biases')],group_size=64,bits=4)
mx.eval(e)
act=SwitchGLU(128,64,8).activation
if args.m4:
    from m4_probe import measure
    measure(act,arrays,e,out)
    raise SystemExit(0)
models={'routed':Routed(act,arrays),'repack':Engine(act,arrays,8,False),
        'stationary':Stationary(act,arrays,8,14155776),'resident':Engine(act,arrays,8,False)}
models['resident'].slots=True
rng=random.Random(42)
def case(i):
    seq=list(range(8))
    rng.shuffle(seq)
    if i>=16:seq[-1]=seq[2]
    return e[i%16].reshape(1,1,-1),mx.array([[seq]],dtype=mx.uint32)
cases=[case(i) for i in range(24)]
mx.eval(*[item for pair in cases for item in pair])
def bits(y):
    return np.asarray(y.view(mx.uint16)).tobytes()
def launch(model,pair):
    y=model(*pair)
    mx.eval(y)
    return y
for i,pair in enumerate(cases):
    expected=bits(launch(models['routed'],pair))
    for name in ('repack','stationary','resident'):
        check=launch(models[name],pair)
        assert bits(check)==expected,(i,name)
        del check
assert models['stationary'].calls==len(cases),vars(models['stationary'])
print('Exact outputs',len(cases),'x',8*2048,'BF16',flush=True)
stats={}
for name in models:
    mx.synchronize()
    mx.clear_cache()
    base=mx.get_active_memory()
    mx.reset_peak_memory()
    output=launch(models[name],cases[0])
    mx.synchronize()
    stats[name]=dict(peak_extra=mx.get_peak_memory()-base,base=base,times_ms=[])
    del output
for i,pair in enumerate(cases[:16]):
    for name in rng.sample(list(models),len(models)):
        mx.synchronize()
        start=time.perf_counter_ns()
        output=launch(models[name],pair)
        mx.synchronize()
        stats[name]['times_ms'].append((time.perf_counter_ns()-start)/1e6)
        del output
for name,v in stats.items():
    v['median_ms']=float(np.median(v['times_ms']))
    v['p95_ms']=float(np.percentile(v['times_ms'],95))
    print(name,v['peak_extra'],v['median_ms'],v['p95_ms'])
report=dict(mlx=mx.__version__,device=str(mx.default_device()),stats=stats,compared_cases=len(cases),
            revision=t['rev'],weights='layer 0, experts 0-7',backing='host RAM')

# Remove cached IDs before each run to isolate lookup and admission. The
# underlying trained planes stay in host RAM. This is not NVMe cold-start time.
cold={}
for misses in (1,4,8):
    timed={n:[] for n in ('repack','stationary')}
    for i in range(10):
        pair=cases[i]
        evict=rng.sample(range(8),misses)
        for name in rng.sample(list(timed),2):
            mod=models[name]
            for key in evict:mod._cache.pop(key)
            mx.synchronize()
            start=time.perf_counter_ns()
            vec=launch(mod,pair)
            mx.synchronize()
            timed[name].append((time.perf_counter_ns()-start)/1e6)
            assert bits(vec)==bits(launch(models['routed'],pair))
            del vec
    cold[misses]={n:float(np.median(v)) for n,v in timed.items()}
    print('misses',misses,cold[misses])
report['evicted_medians_ms']=cold
(out/'bench.json').write_text(json.dumps(report,indent=2)+'\n')
