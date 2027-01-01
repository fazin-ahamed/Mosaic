"""CPU checks use explicit copies. The Metal run requires true no-copy imports."""
import os,sys,tempfile,time,statistics
from unittest.mock import patch
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.moe import SwitchGLU
import numpy as np
from direct import Direct,page_view,mapped,project_pair
from experts import Routed

def check(metal):
    if metal and not mx.metal.is_available():raise RuntimeError('Metal required')
    mx.random.seed(2026)
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,MOSAIC_DIRECT_CACHE=tmp+'/cache',MOSAIC_RANDOM_READ='1'):
        path=Path(tmp)/'planes'
        model=SwitchGLU(2048,512,8)
        model.set_dtype(mx.bfloat16)
        nn.quantize(model,bits=4,group_size=64)
        arrays={}
        with path.open('wb') as f:
            f.write(bytes(186))
            for name in ('up_proj','gate_proj','down_proj'):
                p=getattr(model,name)
                arrays[name]=[]
                for a in (p.weight,p.scales.view(mx.uint16),p.biases.view(mx.uint16)):
                    arr=np.asarray(a)
                    offset=f.tell()
                    f.write(arr.tobytes())
                    f.flush()
                    arrays[name].append(np.memmap(path,arr.dtype,'r',offset,arr.shape))
            f.write(bytes((-f.tell())%16384))
        for parts in arrays.values():
            for a in parts:
                data,offset=page_view(a)
                assert data.mode=="r" and not data.flags.writeable
                assert np.array_equal(data[offset:offset+a.size].reshape(a.shape),a)
        assert len(list((Path(tmp)/'cache').iterdir()))==3
        load=mapped if metal else mx.array
        serial=Routed(model.activation,arrays)
        direct=Direct(model.activation,arrays,False,load)
        fused=Direct(model.activation,arrays,True,load) if metal else None
        for n in (1,2,4,7,8,16,64,128,256):
            x=mx.random.normal((1,n,2048)).astype(mx.bfloat16)
            # Include width four with uneven expert multiplicities.
            ids=mx.array([[[((j*3+i)%8) for j in range(4 if n==16 else 8)] for i in range(n)]],mx.uint32)
            ref=serial(x,ids)
            y=direct(x,ids)
            assert mx.array_equal(ref.view(mx.uint16),y.view(mx.uint16)).item(),('direct',n)
            if not metal or os.getenv("MOSAIC_TEST")=="direct8":continue
            if n<8:
                parts=[direct._weights[k] for k in ('up_proj','gate_proj')]
                pair=project_pair(x,ids,*parts)
                for i,plane in enumerate(parts):
                    native=mx.gather_qmm(mx.expand_dims(x,(-2,-3)),*plane,rhs_indices=ids,
                            transpose=True,group_size=64,bits=4)
                    diff=int(mx.sum(native.view(mx.uint16)!=pair[i].view(mx.uint16)).item())
                    if diff:raise RuntimeError(f'Projection {i}, rows {n}, {diff} BF16 mismatches')
            assert mx.array_equal(ref.view(mx.uint16),fused(x,ids).view(mx.uint16)).item(),('fused',n)
            for name,fn in [('direct',direct),('fused',fused)]:
                samples=[]
                for _ in range(11):
                    t=time.perf_counter()
                    mx.eval(fn(x,ids))
                    samples.append((time.perf_counter()-t)*1000)
                print(n,name,'median ms',statistics.median(samples[1:]),flush=True)
        if metal and os.getenv("MOSAIC_TEST")!="direct8":assert fused.fused_calls>0
        print('Direct routing and output checks passed. Metal tested:',metal)
if __name__=='__main__':check('--metal' in sys.argv)
