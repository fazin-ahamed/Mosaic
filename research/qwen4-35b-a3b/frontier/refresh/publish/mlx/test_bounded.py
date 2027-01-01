import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.layers.moe import SwitchGLU
from bounded import Bounded
from experts import Routed,DesktopRouted

mx.random.seed(401)
model=SwitchGLU(2048,512,16)
model.set_dtype(mx.bfloat16)
nn.quantize(model,bits=4,group_size=64)
arrays={}
for name in ('up_proj','gate_proj','down_proj'):
    p=getattr(model,name)
    arrays[name]=tuple(np.asarray(a) for a in (p.weight,p.scales.view(mx.uint16),p.biases.view(mx.uint16)))
ref=Routed(model.activation,arrays)
desktop=DesktopRouted(model.activation,arrays)
pending=[]
for shift in (0,5,11):
    x=mx.random.normal((1,8,2048)).astype(mx.bfloat16)
    ids=mx.array([[[int((i+j+shift)%16) for j in range(8)] for i in range(8)]],mx.uint32)
    pending.append((ref(x,ids),desktop(x,ids)))
for expected,got in pending:
    assert mx.array_equal(expected.view(mx.uint16),got.view(mx.uint16)).item()
metal=mx.metal.is_available()
cache=Bounded(model.activation,arrays,8,cpu_test=not metal)
pairs=[]
for route in [range(8),range(8),[8,9,0,1,2,3,4,5],range(8,16),[3,3,4,5,6,7,8,9],range(8)]:
    x=mx.random.normal((1,1,2048)).astype(mx.bfloat16)
    ids=mx.array([[list(route)]],mx.uint32)
    pairs.append((ref(x,ids),cache(x,ids)))
    assert len(cache._cache)<=8
if metal:
    assert all(s.dtype==b.dtype==mx.bfloat16 for _,s,b in cache._device.values())
assert cache.hits>=14 and cache.requests==47
assert sum(a.nbytes for p in cache._host.values() for a in p)==8*1769472
for a,b in pairs:
    if not mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item():raise RuntimeError('Cache parity failed')
before=list(cache._cache)
x=mx.random.normal((1,8,2048)).astype(mx.bfloat16)
ids=mx.array([[list(range(8))]*8],mx.uint32)
assert mx.array_equal(ref(x,ids),cache(x,ids)).item() and before==list(cache._cache)
print('Bounded cache eviction, repeated routes, deferred reads and prefill passed. Metal:',metal)

from unittest.mock import patch
from compare import swap_mib,guarded
from pathlib import Path
import sys,tempfile
with patch('compare.subprocess.check_output',return_value='total = 3072.00M  used = 41.50M free = 3030.50M'):
    assert swap_mib()==41.5
with tempfile.TemporaryDirectory() as tmp,patch('compare.swap_mib',side_effect=[7,2055]):
    try:guarded([sys.executable,'-c','import time;time.sleep(30)'],{},Path(tmp)/'swap')
    except RuntimeError as err:assert 'Swap grew' in str(err)
    else:raise AssertionError('Swap guard failed')
print('Swap guard passed')

import os
if os.getenv('MOSAIC_TEST') in ('cache4','pipeline','duplex4'):
    fast=Bounded(model.activation,arrays,8,cpu_test=not metal,parallel=True)
    pending=[]
    for n,start in [(1,0),(4,0),(4,4),(2,8),(1,0)]:
        x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
        ids=mx.array([[[start+(i+j)%8 for j in range(8)] for i in range(n)]],mx.uint32)
        pending.append((ref(x,ids),fast(x,ids)))
    for a,b in pending:assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
    assert fast.hits==16 and fast.requests==40
    try:fast._copy([(0,0),(1,0)])
    except ValueError:pass
    else:raise AssertionError('Duplicate destination')
    print('Native miss copies and multi-row parity passed')
    pipe=Bounded(model.activation,arrays,12,cpu_test=not metal,pipeline=True)
    for step in range(40):
        n=1+step%4
        x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
        ids=mx.array([[[(step+row+j)%16 for j in range(8)] for row in range(n)]],mx.uint32)
        a,b=ref(x,ids),pipe(x,ids)
        assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
        assert len({v[0] for v in pipe._cache.values()})==len(pipe._cache)<=12
    assert pipe.clock==40 and pipe.hits>0
    ids=mx.array([[list(range(8)),list(range(8,16))]],mx.uint32)
    assert mx.array_equal(ref(x[:,:2],ids),pipe(x[:,:2],ids)).item() and pipe.overflow==1
    assert pipe.streamed==0 and pipe.clock==42
    print('Pipelined projections, eviction, aging and overflow passed')
    duo=Bounded(model.activation,arrays,12,cpu_test=not metal,duplex=True)
    assert sum(a.nbytes for parts in duo._host.values() for a in parts)==12*1769472
    pending=[]
    for n,start in [(1,0),(4,0),(2,6),(1,7),(4,5),(3,1)]:
        x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
        ids=mx.array([[[(start+i+j)%16 for j in range(8)] for i in range(n)]],mx.uint32)
        pending.append((ref(x,ids),duo(x,ids)))
        for expert,(slot,_) in duo._cache.items():
            for plane,buf in enumerate(duo._host['up_proj']):
                for part,name in zip(np.split(buf[slot],2),('up_proj','gate_proj')):
                    assert np.array_equal(part,arrays[name][plane][expert])
                assert np.array_equal(duo._host['down_proj'][plane][slot],arrays['down_proj'][plane][expert])
    for a,b in pending:assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
    x=mx.random.normal((1,4,2048)).astype(mx.bfloat16)
    ids=mx.array([[list(range(8)),list(range(4,12)),list(range(8,16)),list(range(8,16))]],mx.uint32)
    before=duo.clock
    out=duo(x,ids)
    mx.eval(duo(x[:,:1],ids[:,:1]))
    assert duo.overflow==1 and duo.streamed==0 and duo.clock==before+3
    assert mx.array_equal(ref(x,ids).view(mx.uint16),out.view(mx.uint16)).item()
    # Below the sorted-gather boundary, a seven-token suffix can fit in eight slots.
    suffix=Bounded(model.activation,arrays,8,cpu_test=not metal,pipeline=True)
    z=mx.random.normal((1,8,2048)).astype(mx.bfloat16)
    repeated=mx.array([[list(range(8))]*8],mx.uint32)
    for length in (7,8):
        want=ref(z[:,:length],repeated[:,:length])
        got=suffix(z[:,:length],repeated[:,:length])
        assert mx.array_equal(want.view(mx.uint16),got.view(mx.uint16)).item()
        assert suffix.streamed==(0 if length==7 else 8)
    for invalid in (-1,16):
        try:suffix._gather(arrays['up_proj'][0],np.array([invalid]))
        except ValueError:pass
        else:raise AssertionError('Streamed route out of range')
    # Prioritize exact next uses over old counts in a 12-slot bank.
    look=Bounded(model.activation,arrays,12,cpu_test=not metal,pipeline=True)
    seed=mx.array([[list(range(8)),list(range(4,12))]],mx.uint32)
    mx.eval(look(x[:,:2],seed))
    look._freq[4:8]=[100]*4
    ids=mx.array([[list(range(8,16)),[0,1,2,3,4,8,9,10]]],mx.uint32)
    before=look.hits
    assert mx.array_equal(look(x[:,:2],ids),ref(x[:,:2],ids)).item()
    assert look.hits-before==11
    # Defer four hit-only reads, then force a drain and immediate slot reuse.
    lazy=Bounded(model.activation,arrays,8,cpu_test=not metal,duplex=True)
    one=mx.array([[list(range(8))]],mx.uint32)
    pending=[lazy(x[:,i:i+1],one) for i in range(4)]
    assert lazy.reader_fences==0 and len(lazy._pending)==4
    lazy(x[:,:1],one)
    assert lazy.reader_fences==1
    lazy(x[:,:1],one+8)
    assert lazy.reader_fences==2 and len(lazy._pending)==1
    for i,out in enumerate(pending):
        assert mx.array_equal(out.view(mx.uint16),ref(x[:,i:i+1],one).view(mx.uint16)).item()
    # Evict experts 0..3 while keeping the second packet lazy.
    selective=Bounded(model.activation,arrays,12,cpu_test=not metal,pipeline=True)
    packets=[one,one+4,one+8]
    outputs=[selective(x[:,:1],route) for route in packets]
    assert selective.reader_fences==1 and len(selective._pending)==2
    assert selective._pending[0][1] is outputs[1]
    for route,out in zip(packets,outputs):
        assert mx.array_equal(out.view(mx.uint16),ref(x[:,:1],route).view(mx.uint16)).item()
    print('Duplex slot contents and mixed-width token projections passed')

if os.getenv('MOSAIC_TEST') in ('pipeline','duplex4'):
    from fill import row_reader
    from mlx_rows import FIELDS
    tables={(i,k):np.arange(258*n,dtype=d).reshape(258,n)+i for i in range(16)
            for k,(_,d,n) in FIELDS.items()}
    read=row_reader(tables)
    ids=np.broadcast_to(np.array([0,1,1,257,1,257,129,257,0])[:,None],(9,16))
    for k,a in zip(FIELDS,read(ids)):
        assert np.array_equal(a,np.stack([tables[i,k][ids[:,i]] for i in range(16)],axis=1))
    for bad in (-1,258):
        try:read(np.full((1,16),bad))
        except ValueError:pass
        else:raise AssertionError('Invalid row accepted')

if os.getenv('MOSAIC_TEST')=='window':
    from window import Arena,Window,prompt_step
    with patch.dict(os.environ,MOSAIC_DESKTOP='0',MOSAIC_PREFILL_STEP='32'):
        assert prompt_step()==32
        os.environ['MOSAIC_DESKTOP']='1'
        assert prompt_step()==8
    queued=os.getenv('MOSAIC_ASYNC_ROUTES')=='1'
    scratch=Arena(arrays,272 if queued else 32,cpu_test=not metal,queued=queued)
    assert sum(a.nbytes for p in scratch.host.values() for a in p)==scratch.capacity*1769472
    assert ('gate_proj' not in scratch.host)==scratch.paired
    layers=[Window(model.activation,arrays,8,scratch,cpu_test=not metal) for _ in range(2)]
    pending=[]
    for shift,n in enumerate((1,8,16,3,8,1,32,16,1,8)):
        x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
        ids=mx.array([[[(i+j+shift)%16 for j in range(8)] for i in range(n)]],mx.uint32)
        layer=layers[shift%2]
        before=dict(layer._cache)
        pending.append((ref(x,ids),layer(x,ids)))
        if queued:continue
        for e in before.keys() & layer._cache.keys():
            assert before[e][0]==layer._cache[e][0]
        owned=[v[0] for l in layers for v in l._cache.values()]
        assert sorted(owned+scratch.free)==list(range(scratch.capacity))
        assert len({v[0] for v in layer._cache.values()})==len(layer._cache)<=8
    if queued:mx.eval([got for _,got in reversed(pending)])
    for expected,got in pending:
        assert mx.array_equal(expected.view(mx.uint16),got.view(mx.uint16)).item()
    if queued:
        assert all(0<l._route.hits<l._route.requests and l.reader_fences==0 for l in layers)
        if scratch.split:
            for start in (0,0,8,0):
                x=mx.ones((1,1,2048),mx.bfloat16)
                ids=mx.array([[list(range(start,start+8))]],mx.uint32)
                assert mx.array_equal(ref(x,ids),layers[0](x,ids)).item()
        if os.getenv('MOSAIC_LEND')=='1':
            # Warm two sets of eight, reclaim every loan, then revisit the second set.
            for n,start in ((1,0),(1,8),(1,0),(32,0),(1,8)):
                x=mx.ones((1,n,2048),mx.bfloat16)
                ids=mx.array([[list(range(start,start+8))]*n],mx.uint32)
                assert mx.array_equal(ref(x,ids),layers[0](x,ids)).item()
    else:assert all(layer.hits and layer.admissions for layer in layers)
    # No private cache. The same scratch must survive repeated reuse across layers.
    arena=Arena(arrays,64,cpu_test=not metal,queued=queued)
    pair=[Window(model.activation,arrays,0,arena,cpu_test=not metal) for _ in range(2)]
    pending=[]
    for i,n in enumerate((1,8,2,8,1)):
        x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
        ids=mx.array([[[(i+j+k)%16 for k in range(8)] for j in range(n)]],mx.uint32)
        pending.append((ref(x,ids),pair[i%2](x,ids)))
    for a,b in reversed(pending):
        assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
    if not queued:assert len(arena.free)==64 and not any(l._cache for l in pair)
