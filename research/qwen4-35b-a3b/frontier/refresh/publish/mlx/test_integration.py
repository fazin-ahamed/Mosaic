"""Exercise real Qwen4 layers with synthetic Q4 experts, including live router changes."""
import os
from test_qwen_cache import cfg,ModelArgs,Model,mx,Tok,compact
from engine import Engine
from experts import Routed
from verified import generate
from mlx_lm.generate import generate_step
import mlx.nn as nn
import numpy as np
mx.random.seed(17)
m=Model(ModelArgs('qwen4_moe',cfg))
m.set_dtype(mx.bfloat16)
m.eval()
engines=[]
for layer in m.model.layers:
    old=layer.mlp.switch_mlp
    nn.quantize(old,bits=4,group_size=64)
    arrays={}
    for proj in ('up_proj','gate_proj','down_proj'):
        p=getattr(old,proj)
        arrays[proj]=[np.asarray(p.weight),np.asarray(p.scales.view(mx.uint16)),np.asarray(p.biases.view(mx.uint16))]
    layer.mlp.switch_mlp=Routed(old.activation,arrays)
    e=Engine(old.activation,arrays,4,False)
    e.slots=True
    e.max_rows=32
    engines.append(e)
prompt=list(range(23))
reference=[int(t) for t,_ in generate_step(mx.array(prompt),m,stream=mx.default_stream(mx.cpu),max_tokens=48,prefill_step_size=16)]
compact(m)
for layer,e in zip(m.model.layers,engines):layer.mlp.switch_mlp=e
tokens,stats=generate(m,Tok,prompt,48,32,True)
assert tokens==reference,(tokens,reference)
assert all(e.hits for e in engines)
print('Integrated greedy parity',len(tokens),stats['packets'])

print("Suffix serial reasons",stats['serial'])
assert sum(stats['serial'].values())==stats['packets'][1]
class Forced:
    def reset(self,prompt_length):self.pos=0
    def commit(self):self.pos+=self.rows
    def propose(self,anchor,limit):
        i=self.pos-len(prompt)
        assert reference[i]==anchor
        guesses=reference[i+1:i+1+limit]
        if guesses:guesses[i%len(guesses)]=(guesses[i%len(guesses)]+1)%64
        return guesses
forced=Forced()
class Target:
    def make_cache(self):return m.make_cache()
    def __call__(self,x,cache):
        forced.rows=x.shape[1]
        return m(x,cache=cache)
tokens,stats=generate(Target(),Tok,prompt,48,8,False,forced)
assert tokens==reference and stats['replays']>0
print("Draft boundary parity",stats['packets'])
from apple import answer
from hyperstream import enable_repair,repair
enable_repair(m)
class Partial(Forced):
    append_only_kv=True
    def repair(self,base,trial,prefix):
        repair(m,base,trial,prefix)
        self.rows=len(prefix)
forced=Partial()
out,stats=answer(Target(),Tok,prompt,48,forced)
assert out==reference and stats['repairs']>0 and not stats['replays'],(out,stats)
print('Single generation',stats['packets'],'repairs',stats['repairs'])
if os.getenv('MOSAIC_TEST')=='direct8':
    from direct import Direct
    # Explicit CPU copies isolate grouped projection and KV repair from Metal import.
    for layer,e in zip(m.model.layers,engines):
        layer.mlp.switch_mlp=Direct(e.activation,e._arrays,False,load=mx.array)
    out,stats=generate(Target(),Tok,prompt,48,8,False,forced)
    assert out==reference and stats['repairs'] and not stats['replays']
    print('Direct Q4 verification matched',len(out),'tokens')
# Exercise every rejection position, including a KV allocation boundary.
from verified import fork
reuse=os.getenv('MOSAIC_REPAIR_ROWS')=='1'
enable_repair(m,reuse=reuse)
for length in (15,254):
    for keep in range(1,8):
        base=m.make_cache()
        m(mx.array([[j%64 for j in range(length)]]),cache=base)
        mx.eval([c.state for c in base])
        control=[fork(c) for c in base]
        trial=[fork(c,True) for c in base]
        assert base[1][0].keys is None and base[1][1].values is None
        assert base[1][0].offset==length and trial[1][0].keys is not None
        packet=list(range(8))
        mx.eval(m(mx.array([packet]),cache=trial))
        repair(m,base,trial,packet[:keep])
        if reuse:assert m.model.layers[0].linear_attn.layer.in_proj_qkv.take==0
        mx.eval(m(mx.array([packet[:keep]]),cache=control))
        assert all(mx.array_equal(a,b).item() for a,b in zip(base[0].cache,control[0].cache))
        assert mx.array_equal(base[1][1].keys,control[1][1].keys).item()
        token=mx.array([[42]])
        left=m(token,cache=base)
        right=m(token,cache=control)
        assert mx.array_equal(left,right).item(),(length,keep)
print('14 rejection positions, recurrent and index states and next logits matched')
# Check the draft feature boundary as well as the target cache boundary.
from dflash import Drafter,Tap
from types import SimpleNamespace
tap=Tap(m.model.layers[1].attn_hyper_connection)
m.model.layers[1].attn_hyper_connection=tap
base=m.make_cache()
mx.eval(m(mx.array([prompt]),cache=base))
trial=[fork(c) for c in base]
mx.eval(m(mx.array([packet]),cache=trial))
expected_tap=tap.last[:,:3]
Drafter.repair(SimpleNamespace(target=m,taps=[tap]),base,trial,packet[:3])
assert mx.array_equal(tap.last,expected_tap).item() and tap.last.shape[1]==3
print("Rejected draft features discarded")

from dflash import WINDOW,with_trial
draft=Drafter.__new__(Drafter)
draft.layers=[None]
draft.taps=[SimpleNamespace(last=mx.zeros((1,16,1)))]
draft.reset(WINDOW+19)
draft.commit()
assert draft.offset==16 and draft.kv==[[]]
parts=draft.kv[0]
def pair(start,count):
    k=mx.arange(start,start+count).reshape(1,1,count,1)
    return k,-k
for j in range(16,WINDOW+16,16):
    parts.append(pair(j,16))
end=WINDOW+16
for keep in (3,1,8,2,7,4):
    parts.append(pair(end,keep))
    end+=keep
    joined=with_trial(parts,pair(10000,8),WINDOW)
    for a,b,c in zip(joined,parts[0],pair(end-WINDOW,WINDOW)):
        assert mx.array_equal(a[:,:,:WINDOW],c).item()
        assert mx.array_equal(b,c).item()
print("Draft window excludes trial rows across commits")
draft.defer=True
draft.reset(WINDOW+64)
projected=[]
draft._project=lambda x,start:projected.append((start,x[:,0].tolist()))
for pos in range(0,WINDOW+96,16):
    draft.taps[0].last=mx.arange(pos,pos+16).reshape(1,16,1)
    draft.commit()
assert not projected and draft.queued==WINDOW and draft.propose(0,0)==[]
draft._flush()
assert not draft.pending and draft.queued==0
assert [s for s,_ in projected]==list(range(96,WINDOW+96,64))
assert sum((v for _,v in projected),[])==list(range(96,WINDOW+96))
draft.commit()
draft.reset()
assert not draft.pending and draft.queued==draft.offset==0

# Exercise asynchronous draft handoff, expiration and partial tail with a CPU stub.
from concurrent.futures import Future
from unittest.mock import patch
from window import prompt_step
with patch.dict(os.environ,MOSAIC_MLX='direct',MOSAIC_PREFILL_STEP='128',MOSAIC_DESKTOP='0'):
    assert prompt_step()==128
    os.environ['MOSAIC_MLX']='window'
    try:prompt_step()
    except ValueError:pass
    else:raise AssertionError('Window cannot use large direct tiles')

class Fake:
    def submit(self,x):
        f=Future()
        f.set_result(x)
        return f

probe=Drafter.__new__(Drafter)
probe.layers=[]
probe.w={'fc.weight':mx.eye(2),'hidden_norm.weight':mx.ones(2)}
probe.taps=[SimpleNamespace(last=None)]
probe.defer=True
probe.projector=Fake()
probe.reset(WINDOW+67)
for start in range(0,WINDOW+67,64):
    probe.taps[0].last=mx.ones((1,min(64,WINDOW+67-start),2))
    probe.commit()
assert probe.queued==WINDOW+3 and len(probe.offloads)==32
probe._flush()
assert not probe.offloads and probe.coreml_rows==WINDOW
probe.reset()
assert probe.coreml_rows==0
print('Direct step bounds and Core ML handoff passed')

from dflash import Tap
from verified import striped_prefill
probe.taps=[]
for layer in m.model.layers:
    layer.attn_hyper_connection=Tap(layer.attn_hyper_connection)
    probe.taps.append(layer.attn_hyper_connection)
probe.projector=None
probe.stripe=64
for skip in (0,64,83):
    seq=[i%59 for i in range(149)]
    results=[]
    for striped in (False,True):
        cache=m.make_cache()
        probe.reset(len(seq))
        probe.discard_before=skip
        if striped:striped_prefill(m,cache,seq[:-1],16,probe)
        else:
            for j in range(0,len(seq)-1,16):
                m(mx.array([seq[j:min(j+16,len(seq)-1)]]),cache=cache)
                mx.eval([c.state for c in cache])
                probe.commit()
        logits=m(mx.array([seq[-1:]]),cache=cache)
        probe.commit()
        results.append((logits,mx.concatenate(probe.pending,axis=0)))
    assert all(mx.array_equal(a,b).item() for a,b in zip(*results)),skip
print('Three stripes, trailing rows, draft offsets and final logits matched')

from dflash import proposal_logits
head=nn.Linear(256,512,bias=False)
head.set_dtype(mx.bfloat16)
for linear in (head,nn.QuantizedLinear.from_linear(head,bits=4,group_size=64)):
    for size in (1,3,7):
        x=mx.random.normal((size,256)).astype(mx.bfloat16)
        expected=linear(x)
        assert mx.array_equal(proposal_logits(linear,x,128),expected[:,:128]).item()
        assert mx.array_equal(proposal_logits(linear,x,0),expected).item()
print('Draft-only head prefix and full vocabulary matched')

# Run actual top-eight switching across recurrent and attention layers. Capture
# full logits, since equal greedy tokens alone can hide a changed reduction.
from stationary import Stationary
mx.random.seed(25)
model8=Model(ModelArgs('qwen4_moe',dict(cfg,num_experts=12,num_experts_per_tok=8)))
model8.set_dtype(mx.bfloat16)
model8.eval()
pairs=[]
for layer in model8.model.layers:
    mlp=layer.mlp
    old=mlp.switch_mlp
    nn.quantize(old,bits=4,group_size=64)
    arrays={}
    for proj in ('up_proj','gate_proj','down_proj'):
        p=getattr(old,proj)
        arrays[proj]=[np.asarray(p.weight),np.asarray(p.scales.view(mx.uint16)),np.asarray(p.biases.view(mx.uint16))]
    mlp.switch_mlp=Routed(old.activation,arrays)
    pairs.append((mlp,Stationary(old.activation,arrays,8,1<<20)))

def decode8():
    cache=model8.make_cache()
    x=mx.array([list(range(16))])
    results=[]
    for _ in range(49):
        logits=model8(x,cache=cache)[:,-1,:]
        x=mx.argmax(logits,axis=-1,keepdims=True)
        results.append(np.asarray(logits.view(mx.uint16)).tobytes())
    return results

full=decode8()
for mlp,mode in pairs:
    mlp.switch_mlp=mode
assert decode8()==full
for _,mode in pairs:
    assert mode.calls==48 and mode.checked and mode.fallbacks==1
    assert mode.hits>0 and mode.requests-mode.hits>8
print("Stationary Q4 matched all 49 logit vectors with top-eight routing and eviction")
