"""Single-stream affine Q4 expert engine. Keep original MLX reductions."""
from collections import OrderedDict
from functools import lru_cache
import numpy as np
import mlx.core as mx
from experts import Routed

@lru_cache(maxsize=1)
def metal_pack():
    if not mx.metal.is_available():
        raise RuntimeError("MOSAIC_MLX=metal requires Apple silicon")
    # One launch for all three packed planes. No floating point conversions.
    return mx.fast.metal_kernel(
        name="mosaic_pair_q4",
        input_names=["uw","us","ub","gw","gs","gb"],
        output_names=["w","s","b"],
        source="""
            uint i = thread_position_in_grid.x;
            uint plane = i / N;
            uint j = (plane >> 1) * N + i % N;
            bool gate = (plane & 1u) != 0;
            w[i] = gate ? gw[j] : uw[j];
            if ((i & 7u) == 0) {
                s[i >> 3] = gate ? gs[j >> 3] : us[j >> 3];
                b[i >> 3] = gate ? gb[j >> 3] : ub[j >> 3];
            }
        """)

def pair(up, gate, metal):
    if not metal:
        return tuple(mx.concatenate([a,b],axis=1) for a,b in zip(up,gate))
    e,r,k=up[0].shape
    assert k%8==0 and all(a.shape==b.shape for a,b in zip(up,gate))
    sizes=[(e,2*r,k),(e,2*r,k//8),(e,2*r,k//8)]
    return metal_pack()(inputs=[*up,*gate],template=[("N",r*k)],
        grid=(2*e*r*k,1,1),threadgroup=(min(256,2*e*r*k),1,1),
        output_shapes=sizes,output_dtypes=[mx.uint32,mx.uint16,mx.uint16])

class Engine(Routed):
    max_rows=1
    slots=False
    overflow=0
    def __init__(self,activation,arrays,capacity,metal):
        super().__init__(activation,arrays)
        if not 0<=capacity<=128:
            raise ValueError("MOSAIC_SLOTS must be 0..128 per streamed layer")
        self.capacity=capacity
        self.metal=metal
        object.__setattr__(self,"_cache",OrderedDict())
        self.hits=self.requests=0

    def _load(self,i):
        # Cache a complete pair per expert. Views into batch allocations
        # would pin evicted neighbours while a single hot expert survives.
        up,gate,down=(tuple(mx.array(a[i:i+1]) for a in self._arrays[p])
                      for p in ("up_proj","gate_proj","down_proj"))
        return pair(up,gate,self.metal),down

    def _expert(self,i):
        self.requests+=1
        row=self._cache.pop(i,None)
        if row is None:
            row=self._load(i)
        else:
            self.hits+=1
        if self.capacity:
            self._cache[i]=row
            if len(self._cache)>self.capacity:
                self._cache.popitem(last=False)
        return row

    def __call__(self,x,indices):
        if indices.size>=64 or x.size>self.max_rows*x.shape[-1]:
            return super().__call__(x,indices)
        ids,inverse=np.unique(np.asarray(indices),return_inverse=True)
        if not len(ids) or ids[0]<0 or ids[-1]>=len(self._arrays["up_proj"][0]):
            raise ValueError("Bad expert route")
        if self.slots and len(ids)>self.capacity:
            self.overflow+=1
            return super().__call__(x,indices)
        if self.slots:
            both_weights,down,slots=self._resident(ids)
            inverse=slots[inverse]
        else:
            # Process hits first so misses cannot evict an expert needed this step.
            order=sorted(range(len(ids)),key=lambda j:int(ids[j]) not in self._cache)
            rows=[None]*len(ids)
            for j in order:
                rows[j]=self._expert(int(ids[j]))
            both_weights,down=[tuple(mx.concatenate(a,axis=0) for a in zip(*parts))
                               for parts in zip(*rows)]
        local=mx.array(inverse.reshape(indices.shape).astype(np.uint32))
        def project(z,parts):
            w,s,b=parts
            return mx.gather_qmm(z,w,s.view(mx.bfloat16),b.view(mx.bfloat16),
                rhs_indices=local,transpose=True,group_size=64,bits=4)
        both=project(mx.expand_dims(x,(-2,-3)),both_weights)
        a,b=mx.split(both,2,axis=-1)
        return project(self.activation(a,b),down).squeeze(-2)

    def _resident(self,ids):
        # MLX functional updates preserve outstanding readers. No mutable raw pointers.
        if not hasattr(self,'_bank'):
            if self._cache:raise RuntimeError("Enable slots before first use")
            object.__setattr__(self,'_bank',[])
        cache=self._cache
        missing=[]
        self.requests+=len(ids)
        for i in ids.tolist():
            if i in cache:
                cache.move_to_end(i)
                self.hits+=1
            else:missing.append(i)
        if missing:
            for i in missing:
                slot=len(cache) if len(cache)<self.capacity else cache.popitem(last=False)[1]
                cache[i]=slot
            up,gate,down=(tuple(mx.array(a[missing]) for a in self._arrays[p])
                          for p in ("up_proj","gate_proj","down_proj"))
            planes=(*pair(up,gate,self.metal),*down)
            if not self._bank:
                self._bank.extend(mx.zeros((self.capacity,*a.shape[1:]),a.dtype) for a in planes)
            dst=mx.array([cache[i] for i in missing],dtype=mx.uint32)
            for bank,rows in zip(self._bank,planes):bank[dst]=rows
        return self._bank[:3],self._bank[3:],np.array([cache[i] for i in ids],np.uint32)
