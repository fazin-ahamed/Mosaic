"""Run the same tests on Linux MLX CPU or Apple silicon."""
import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.layers.moe import SwitchGLU
from engine import Engine, pair
from experts import Routed

def check(hidden,ffn):
    ref=SwitchGLU(hidden,ffn,8)
    ref.set_dtype(mx.bfloat16)
    nn.quantize(ref,bits=4,group_size=64)
    arrays={}
    for name in ('up_proj','gate_proj','down_proj'):
        p=getattr(ref,name)
        arrays[name]=[np.asarray(p.weight),np.asarray(p.scales.view(mx.uint16)),
                      np.asarray(p.biases.view(mx.uint16))]
    use_metal=mx.metal.is_available()
    if use_metal:
        inputs=[[mx.array(a[:3]) for a in arrays[k]] for k in ('up_proj','gate_proj')]
        for x,y in zip(pair(*inputs,True),pair(*inputs,False)):
            assert mx.array_equal(x,y).item()
    control=Routed(ref.activation,arrays)
    engine=Engine(ref.activation,arrays,4,use_metal)
    for n,route in [(1,[6,2,6,1]),(1,[2,1,6,2]),(1,[7,4,3,5]),(1,[1,6,2,3]),(4,[1,2,3,4])]:
        x=mx.random.normal((1,n,hidden)).astype(mx.bfloat16)
        ids=mx.array([[route]*n],dtype=mx.uint32)
        a=control(x,ids)
        b=engine(x,ids)
        assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item(),float(mx.max(mx.abs(a-b)).item())
        assert len(engine._cache)<=4
    assert engine.hits>=3 and engine.requests==14
    for capacity in (0,2,96):
        cached=Engine(ref.activation,arrays,capacity,use_metal)
        for route in ([6,7],[0,6,7],[0,6,7]):
            ids=mx.array([[route]],dtype=mx.uint32)
            a,b=control(x[:,:1],ids),cached(x[:,:1],ids)
            assert mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item()
            assert len(cached._cache)<=capacity
        assert cached.hits=={0:0,2:4,96:5}[capacity]
        cached.max_rows=4
        ids=mx.array([[[6,7],[2,6],[5,2],[7,6]]],dtype=mx.uint32)
        before=cached.requests
        assert mx.array_equal(control(x,ids).view(mx.uint16),cached(x,ids).view(mx.uint16)).item()
        assert cached.requests-before==4
    for capacity in (2,4,8):
        slots=Engine(ref.activation,arrays,capacity,use_metal)
        slots.slots=True
        slots.max_rows=32
        pairs=[]
        for n in (1,2,4,8,16,32,1):
            data=mx.random.normal((1,n,hidden)).astype(mx.bfloat16)
            ids=mx.array([[[(j+n)%8,(j+n+1)%8] for j in range(n)]],dtype=mx.uint32)
            pairs.append((control(data,ids),slots(data,ids)))
            assert len(slots._cache)<=capacity
        assert all(mx.array_equal(a.view(mx.uint16),b.view(mx.uint16)).item() for a,b in pairs)
        assert bool(slots.overflow)==(capacity<8)
    print(json.dumps(dict(metal=use_metal,shape=[hidden,ffn],hits=engine.hits,
                          requests=engine.requests,bit_mismatches=0)))

if __name__=='__main__':
    mx.random.seed(17)
    check(128,64)
    check(2048,512)
