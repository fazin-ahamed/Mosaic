"""Run the same affine 4-bit expert matrices with a compacted expert axis."""
import json, os
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn


class Routed(nn.Module):
    streamed = 0

    def __init__(self, activation, arrays):
        super().__init__()
        self.activation = activation
        self._arrays = arrays

    def _gather(self, a, ids):
        return mx.array(a[ids])

    def _planes(self, name, ids):
        return tuple(self._gather(a,ids) for a in self._arrays[name])

    def _routes(self, raw):
        return np.unique(raw, return_inverse=True)

    def __call__(self, x, indices):
        # One route synchronization shared by all three projections.
        ids, inverse = self._routes(np.asarray(indices))
        self.streamed += len(ids)
        local = mx.array(inverse.reshape(indices.shape).astype(np.uint32))
        # Match the pinned SwitchGLU dispatch, including the 64-route boundary.
        x = mx.expand_dims(x, (-2,-3))
        ordered = indices.size >= 64
        if ordered:
            from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
            x, local, undo = _gather_sort(x, local)
        def project(name, z):
            w,s,b = self._planes(name,ids)
            return mx.gather_qmm(z,w,s.view(mx.bfloat16),b.view(mx.bfloat16),
                                 rhs_indices=local,transpose=True,group_size=64,bits=4,sorted_indices=ordered)
        h = self.activation(project("up_proj",x),project("gate_proj",x))
        y = project("down_proj",h)
        if ordered:
            y = _scatter_unsort(y, undo, indices.shape)
        return y.squeeze(-2)


class DesktopRouted(Routed):
    """One immutable, page-backed Q4 packet per projection during prefill."""
    def _planes(self, name, ids):
        import mmap
        # Small decode gathers keep the stock path. np.unique sorted the IDs.
        if len(ids)<=8:
            return super()._planes(name,ids)
        planes=self._arrays[name]
        if ids[0]<0 or any(ids[-1]>=len(a) for a in planes):
            raise ValueError("Invalid expert index")
        sizes=[len(ids)*a[0].nbytes for a in planes]
        page=mmap.PAGESIZE
        size=(sum(sizes)+page-1)//page*page
        buf=mmap.mmap(-1,size)
        offsets=[]
        start=0
        for a,n in zip(planes,sizes,strict=True):
            shape=(len(ids),*a.shape[1:])
            rows=np.ndarray(shape,a.dtype,buffer=buf,offset=start)
            # Bounds checked above. mode=raise would stage a second full copy.
            np.take(a,ids,axis=0,out=rows,mode="clip")
            offsets.append((start,start+n,shape))
            start+=n
        # MLX owns the view until the last lazy reader finishes. Never refill it.
        view=np.ndarray((size,),np.uint8,buffer=buf)
        packet=mx.from_dlpack(view,copy=False) if mx.metal.is_available() else mx.array(view)
        return tuple(packet[lo:hi].view(dtype).reshape(shape)
                     for (lo,hi,shape),dtype in zip(offsets,(mx.uint32,mx.uint16,mx.uint16),strict=True))


def stream(model, root, count):
    if count == 0:
        return
    files = {}
    for f in Path(root).glob('model*.safetensors'):
        with f.open('rb') as src:
            n = int.from_bytes(src.read(8),'little')
            if not 0 < n < 100_000_000:
                raise ValueError("Invalid header")
            for name, v in json.loads(src.read(n)).items():
                if '.switch_mlp.' in name:
                    files[name] = f,n+8,v
    layers = [(i,l.mlp) for i,l in enumerate(model.model.layers)
              if hasattr(l.mlp,'switch_mlp')]
    if count < 0 or count > len(layers):
        raise ValueError(f"EXPERT_LAYERS must be 0..{len(layers)}")
    scratch=None
    for i,moe in layers[:count]:
        old = moe.switch_mlp
        arrays = {}
        for proj in ('up_proj','gate_proj','down_proj'):
            p = getattr(old,proj)
            if (p.bits,p.group_size,p.mode) != (4,64,'affine') or 'bias' in p:
                raise ValueError("Unsupported expert quantization")
            arrays[proj] = []
            for field in ('weight','scales','biases'):
                f,base,v = files[f'model.layers.{i}.mlp.switch_mlp.{proj}.{field}']
                kind,dtype = ('U32',np.uint32) if field=='weight' else ('BF16',np.uint16)
                start,end = v['data_offsets']
                shape = getattr(p,field).shape
                if (kind != v['dtype'] or tuple(v['shape']) != shape or start<0 or
                    end-start != np.prod(shape)*np.dtype(dtype).itemsize or base+end>f.stat().st_size):
                    raise ValueError("Unexpected expert layout")
                arrays[proj].append(np.memmap(f,dtype,'r',base+start,shape))
        mode=os.getenv("MOSAIC_MLX","stock")
        if mode=="window":
            from window import Arena,Window,prompt_step
            desktop=os.getenv("MOSAIC_DESKTOP")=="1"
            slots=int(os.getenv("MOSAIC_SLOTS","8" if desktop else "16"))
            if not 0<=slots<=(16 if desktop else 48):raise ValueError("Window slot budget exceeded")
            if scratch is None:
                if os.getenv('MOSAIC_ASYNC_ROUTES','0') not in ('0','1'):
                    raise ValueError('Use MOSAIC_ASYNC_ROUTES=0 or 1')
                if os.getenv('MOSAIC_LEND','0') not in ('0','1') or (
                        os.getenv('MOSAIC_LEND')=='1' and os.getenv('MOSAIC_ASYNC_ROUTES')!='1'):
                    raise ValueError('MOSAIC_LEND=1 requires MOSAIC_ASYNC_ROUTES=1')
                if os.getenv('MOSAIC_DOWN_AHEAD','0') not in ('0','1') or (
                        os.getenv('MOSAIC_DOWN_AHEAD')=='1' and os.getenv('MOSAIC_ASYNC_ROUTES')!='1'):
                    raise ValueError('MOSAIC_DOWN_AHEAD=1 requires MOSAIC_ASYNC_ROUTES=1')
                scratch=Arena(arrays,count*slots+8*prompt_step(),queued=os.getenv('MOSAIC_ASYNC_ROUTES')=='1')
            moe.switch_mlp=Window(old.activation,arrays,slots,scratch)
        elif mode=="stock":
            cls=DesktopRouted if os.getenv("MOSAIC_DESKTOP")=="1" else Routed
            moe.switch_mlp=cls(old.activation,arrays)
        elif mode in ("bounded","parallel","pipeline","duplex"):
            from bounded import Bounded
            moe.switch_mlp=Bounded(old.activation,arrays,int(os.getenv("MOSAIC_SLOTS","32")),parallel=mode=="parallel",pipeline=mode=="pipeline",duplex=mode=="duplex")
        elif mode in ("direct","fused"):
            if not mx.metal.is_available():raise RuntimeError("Direct mapping requires Apple Metal")
            from direct import Direct
            moe.switch_mlp=Direct(old.activation,arrays,mode=="fused")
        elif mode=="stationary":
            from stationary import Stationary, budget
            moe.switch_mlp=Stationary(old.activation, arrays, int(os.getenv("MOSAIC_SLOTS","8")), budget(count))
        elif mode in ("paired","metal"):
            from engine import Engine
            moe.switch_mlp=Engine(old.activation,arrays,int(os.getenv("MOSAIC_SLOTS","4")),mode=="metal")
        else:
            raise ValueError("MOSAIC_MLX must be stock, window, stationary, paired, metal, bounded, parallel, pipeline, duplex, direct or fused")
    print(f"Streaming {count}/{len(layers)} expert layers")
