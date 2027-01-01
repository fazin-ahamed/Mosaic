"""Single-sequence MLX Q4. One bounded arena with private tags and reusable overflow slots."""
import mmap
import os
import time
from collections import Counter
import mlx.core as mx
import numpy as np
from engine import Engine
from fill import copier


def prompt_step():
    if os.getenv('MOSAIC_DESKTOP')=='1':return 8
    step=int(os.getenv('MOSAIC_PREFILL_STEP','16'))
    # Direct never allocates an eight-experts-per-row staging arena.
    direct=os.getenv('MOSAIC_MLX')=='direct'
    if direct and step in (64,128,256):return step
    if step not in (8,16,32):raise ValueError('Use 8/16/32 or 64/128/256 for direct MLX only')
    return step


class Arena:
    def __init__(self,arrays,capacity,cpu_test=False,queued=False):
        self.capacity=capacity
        self.free=list(reversed(range(capacity)))
        self.reader=None
        self.host={}
        self.device={}
        if os.getenv('MOSAIC_PAIR_Q4','0') not in ('0','1'):
            raise ValueError('Use MOSAIC_PAIR_Q4=0 or 1')
        self.paired=os.getenv('MOSAIC_PAIR_Q4')=='1'
        for name,parts in arrays.items():
            if self.paired and name=='gate_proj':continue
            factor=2 if self.paired and name=='up_proj' else 1
            block=[]
            for a in parts:
                n=capacity*factor*a[0].nbytes
                size=((n+mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE
                block.append(np.ndarray((capacity,factor*a.shape[1],a.shape[2]),a.dtype,buffer=mmap.mmap(-1,size)))
            self.host[name]=tuple(block)
            if not cpu_test:
                w,s,b=(mx.from_dlpack(v,copy=False) for v in block)
                self.device[name]=(w,s.view(mx.bfloat16),b.view(mx.bfloat16))
        self.pool=None
        self.split=os.getenv('MOSAIC_DOWN_AHEAD')=='1'
        if queued:
            if cpu_test or not mx.metal.is_available():raise RuntimeError('Queued routes require Metal')
            try:import mosaic_route
            except ImportError as exc:raise RuntimeError('Run bash mlx/build_routes.sh after MLX setup') from exc
            self.pool=mosaic_route.Pool(planes(self.host,self.paired),capacity,os.getenv('MOSAIC_LEND')=='1')

    def acquire(self):
        if self.reader is None:return False
        mx.eval(self.reader)
        self.reader=None
        return True


def planes(arrays,paired=False):
    names=('up_proj','down_proj') if paired else ('up_proj','gate_proj','down_proj')
    return [a for name in names for a in arrays[name]]


class Window(Engine):
    def __init__(self,activation,arrays,slots,arena,cpu_test=False):
        if not 0<=slots<=48:raise ValueError('Expected 0..48 private slots')
        super().__init__(activation,arrays,slots,False)
        self.cpu_test=cpu_test
        object.__setattr__(self,'_arena',arena)
        route=None
        if arena.pool is None:
            object.__setattr__(self,'_cold',copier(arrays,arena.host,arena.capacity,paired=arena.paired))
        else:
            import mosaic_route
            route=mosaic_route.Layer(arena.pool,planes(arrays),slots)
        object.__setattr__(self,'_route',route)
        object.__setattr__(self,'_freq',Counter())
        self.clock=self.reader_fences=self.admissions=0
        self.route_time=self.fill_time=0.

    def _keep(self,freq):
        cache,heat=self._cache,self._freq
        self.clock+=1
        wide=sum(freq.values())>=64 or len(freq)>self.capacity
        if wide or self.clock%32==0:
            for e in list(heat):
                heat[e]//=2
                if not heat[e]:del heat[e]
        heat.update(freq)
        if wide:
            return dict.fromkeys(sorted(freq.keys()|cache.keys(),key=lambda i:(-heat[i],i not in cache,i))[:self.capacity])
        # Match the narrow pipeline's reuse and recency policy.
        keep=set(cache).union(freq)
        if len(keep)>self.capacity:
            stale=sorted((e for e in cache if e not in freq),key=lambda e:cache[e][1]+8*heat[e])
            keep.difference_update(stale[:len(keep)-self.capacity])
        return keep

    def __call__(self,x,indices):
        if x.ndim!=3 or x.shape[0]!=1 or indices.shape!=(1,x.shape[1],8):
            raise ValueError('Window requires single-sequence top-8 routing')
        bank=self._arena
        if self._route is not None:
            ids=mx.contiguous(indices.astype(mx.uint32))
            k,ready=self._route.enqueue(ids,bank.reader if bank.reader is not None else ids,bank.split)
            return self._project(x,k,None,ready)
        start=time.perf_counter()
        ids=np.asarray(indices).reshape(-1).tolist()
        self.route_time+=time.perf_counter()-start
        freq=Counter(ids)
        if not freq or min(freq)<0 or max(freq)>=len(self._arrays['up_proj'][0]):
            raise ValueError('Invalid route')
        cache=self._cache
        keep=self._keep(freq)
        missing=[e for e in freq if e not in cache]
        if len(missing)>len(bank.free):raise ValueError('Prompt exceeds the MLX arena budget')
        # The previous layer can still read released slots until its lazy output is evaluated.
        self.reader_fences+=int(bank.acquire())
        local={e:cache[e][0] for e in freq if e in cache}
        new=[(e,bank.free[-i-1]) for i,e in enumerate(missing)]
        local.update(new)
        self.requests+=len(freq)
        self.hits+=len(freq)-len(new)
        self.admissions+=sum(e in keep for e in missing)
        k=mx.array([local[i] for i in ids],dtype=mx.uint32).reshape(indices.shape)
        y=self._project(x,k,new)
        # Retention moves ownership of a slot, never its packed bytes.
        if new:del bank.free[-len(new):]
        for e in list(cache):
            if e not in keep:
                slot,_=cache.pop(e)
                if e not in freq:bank.free.append(slot)
        narrow=len(ids)<64 and len(freq)<=self.capacity
        for e,slot in local.items():
            if e not in keep:bank.free.append(slot)
        for e in (freq if narrow else keep):
            if narrow or e not in cache:
                cache[e]=(local[e],self.clock)
                cache.move_to_end(e)
        return y

    def _project(self,x,k,new,ready=None):
        bank=self._arena
        z=mx.expand_dims(x,(-2,-3))
        shape=k.shape
        ordered=k.size>=64
        if ordered:
            from mlx_lm.layers.moe import _gather_sort,_scatter_unsort
            z,k,undo=_gather_sort(z,k)
        def project(name,z):
            if self.cpu_test:
                w,s,b=map(mx.array,bank.host[name])
                s,b=s.view(mx.bfloat16),b.view(mx.bfloat16)
            else:w,s,b=bank.device[name]
            return mx.gather_qmm(z,w,s,b,rhs_indices=k,transpose=True,group_size=64,
                                 bits=4,sorted_indices=ordered)
        # All addresses touched by Metal are bounded anonymous buffers. Up/gate
        # readers and the concurrent down fill refer to separate allocations.
        if new:
            start=time.perf_counter()
            finish_down=self._cold(new,0,2,defer_down=True)
            self.fill_time+=time.perf_counter()-start
        if bank.paired:
            up,gate=mx.split(project('up_proj',z),2,axis=-1)
            h=self.activation(up,gate)
        else:
            h=self.activation(project('up_proj',z),project('gate_proj',z))
        if ready is not None:h=mx.depends(h,ready)
        if new:
            mx.async_eval(h)
            start=time.perf_counter()
            finish_down()
            self.fill_time+=time.perf_counter()-start
        y=project('down_proj',h)
        if ordered:y=_scatter_unsort(y,undo,shape)
        y=y.squeeze(-2)
        bank.reader=y
        return y
