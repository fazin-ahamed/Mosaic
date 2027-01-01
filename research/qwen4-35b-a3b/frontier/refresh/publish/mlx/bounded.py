"""Single sequence inference. Only a fixed anonymous staging bank reaches Metal."""
import mmap,os,time
import numpy as np
import mlx.core as mx
from engine import Engine
from experts import Routed

class Bounded(Engine):
    def __init__(self,activation,arrays,capacity,*,cpu_test=False,parallel=False,pipeline=False,duplex=False):
        if not 8<=capacity<=48:raise ValueError('Use 8..48 expert slots per layer')
        if not cpu_test and not mx.metal.is_available():raise RuntimeError('Metal required')
        super().__init__(activation,arrays,capacity,False)
        self.cpu_test=cpu_test
        object.__setattr__(self,'_pending',[])
        self.reader_fences=0
        self.duplex=duplex
        self.reuse=duplex and not cpu_test and os.getenv("MOSAIC_MLX_ROUTE4")=="1"
        self.shared_packets=self.saved_rows=0
        if duplex:
            pipeline=True
            if any(a.shape!=b.shape or a.dtype!=b.dtype for a,b in
                   zip(arrays['up_proj'],arrays['gate_proj'],strict=True)):
                raise ValueError('Up and gate layouts must match')
        def allocate(a,dual):
            rows=a.shape[1]*(2 if dual else 1)
            size=capacity*rows*a[0,0].nbytes
            page=mmap.PAGESIZE
            buf=mmap.mmap(-1,((size+page-1)//page)*page)
            return np.ndarray((capacity,rows,*a.shape[2:]),a.dtype,buffer=buf)
        object.__setattr__(self,'_host',{
            k:tuple(allocate(a,duplex and k=='up_proj') for a in parts)
            for k,parts in arrays.items() if not (duplex and k=='gate_proj')})
        # Slot contents change, but each Metal buffer and its BF16 views stay fixed.
        device={}
        if not cpu_test:
            for name,parts in self._host.items():
                w,s,b=(mx.from_dlpack(a,copy=False) for a in parts)
                device[name]=(w,s.view(mx.bfloat16),b.view(mx.bfloat16))
        object.__setattr__(self,'_device',device)

        self.fill_time=self.route_time=0.
        self.pipeline=pipeline
        if pipeline:
            parallel=True
            self.clock=0
            object.__setattr__(self,'_freq',[0]*len(arrays['up_proj'][0]))
        self.max_rows=7 if pipeline else 4 if parallel else 1
        if parallel:
            from fill import copier
            object.__setattr__(self,'_copy',copier(arrays,self._host,capacity,paired=duplex))
        else:object.__setattr__(self,'_copy',None)

    def _gather(self,a,ids):
        if not self.pipeline:return super()._gather(a,ids)
        # np.take with mode=raise buffers the entire output. Validate sorted IDs first.
        if not len(ids) or ids[0]<0 or ids[-1]>=len(a):raise ValueError('Invalid streamed route')
        size=len(ids)*a[0].nbytes
        mem=mmap.mmap(-1,((size+mmap.PAGESIZE-1)//mmap.PAGESIZE)*mmap.PAGESIZE)
        rows=np.ndarray((len(ids),*a.shape[1:]),a.dtype,buffer=mem)
        np.take(a,ids,axis=0,out=rows,mode='clip')
        return mx.array(rows) if self.cpu_test else mx.from_dlpack(rows,copy=False)

    def __call__(self,x,indices):
        # Stream large batches without flushing hot slots.
        if indices.size>=64 or x.size>self.max_rows*x.shape[-1]:
            return Routed.__call__(self,x,indices)
        start=time.perf_counter()
        ids=np.asarray(indices).reshape(-1).tolist()
        self.route_time+=time.perf_counter()-start
        if not ids or min(ids)<0 or max(ids)>=len(self._arrays['up_proj'][0]):
            raise ValueError('Invalid route')
        unique=list(dict.fromkeys(ids))
        if len(unique)>self.capacity:
            self.overflow+=1
            if self.pipeline and x.ndim==3 and x.shape[1]<=4 and x.shape[0]==1 and indices.shape==(1,x.shape[1],8):
                # Fit whole tokens into the existing bank. Read the route tensor only once.
                parts=[]
                start=0
                while start<x.shape[1]:
                    end=x.shape[1]
                    while len(set(ids[start*8:end*8]))>self.capacity:end-=1
                    group=ids[start*8:end*8]
                    parts.append(self._packet(x[:,start:end],(1,end-start,8),group,list(dict.fromkeys(group)),ids[end*8:]))
                    start=end
                return mx.concatenate(parts,axis=1)
            return Routed.__call__(self,x,indices)
        return self._packet(x,indices.shape,ids,unique)

    def _packet(self,x,shape,ids,unique,future=()):
        cache=self._cache
        if self.pipeline:
            self.clock+=1
            if self.clock%32==0:
                self._freq[:]=[v//2 for v in self._freq]
            for i in ids:self._freq[i]+=1
        missing=[]
        for i in unique:
            if i in cache:
                cache.move_to_end(i)
                if self.pipeline:cache[i]=(cache[i][0],self.clock)
            else:missing.append(i)
        self.requests+=len(unique)
        self.hits+=len(unique)-len(missing)
        victims=[]
        need=len(cache)+len(missing)-self.capacity
        if self.pipeline and need>0:
            active=set(unique)
            next_use={future[j]:j//8 for j in reversed(range(len(future)))}
            victims=sorted((k for k in cache if k not in active),
                           key=lambda k:(-next_use.get(k,4),cache[k][1]+8*self._freq[k]))[:need]
        # An expert owns the same physical slot until its eviction fence completes.
        if self._pending:
            drain=not self.pipeline or len(self._pending)>=4
            if drain or victims:
                wait=[y for readers,y in self._pending if drain or not readers.isdisjoint(victims)]
                if wait:
                    mx.eval(*wait)
                    self._pending[:]=[r for r in self._pending if not drain and r[0].isdisjoint(victims)]
                    self.reader_fences+=1
        if missing:
            start=time.perf_counter()
            jobs=[]
            if self.pipeline:
                victims=iter(victims)
                for i in missing:
                    slot=len(cache) if len(cache)<self.capacity else cache.pop(next(victims))[0]
                    jobs.append((i,slot))
                    cache[i]=(slot,self.clock)
                finish_down=self._copy(jobs,0,2,defer_down=True)
            else:
                for i in missing:
                    slot=len(cache) if len(cache)<self.capacity else cache.popitem(last=False)[1]
                    jobs.append((i,slot))
                    cache[i]=slot
                if self._copy:self._copy(jobs)
                else:
                    for i,slot in jobs:
                        for name,parts in self._arrays.items():
                            for a,dst in zip(parts,self._host[name]):
                                np.copyto(dst[slot],a[i],casting='no')
            self.fill_time+=time.perf_counter()-start
        slots=[cache[i][0] if self.pipeline else cache[i] for i in ids]
        routes=None
        if (self.reuse and len(unique)<len(ids) and x.dtype==mx.bfloat16 and
                x.ndim==3 and 2<=x.shape[1]<=4 and x.shape==(1,x.shape[1],2048)
                and shape==(1,x.shape[1],8)):
            from route_tiles import project as grouped, tiles
            plan=tiles(slots,self.capacity)
            routes=mx.array(plan,dtype=mx.uint32)
            self.shared_packets+=1
            self.saved_rows+=len(slots)-len(plan)
        else:
            local=mx.array(slots,dtype=mx.uint32).reshape(shape)
        def project(name,z):
            if routes is not None:
                return grouped(z,routes,shape,self._device[name],1 if name=='down_proj' else 8)
            if self.cpu_test:
                w,s,b=map(mx.array,self._host[name])
                s,b=s.view(mx.bfloat16),b.view(mx.bfloat16)
            else:
                w,s,b=self._device[name]
            return mx.gather_qmm(z,w,s,b,
                rhs_indices=local,transpose=True,group_size=64,bits=4)
        z=mx.expand_dims(x,(-2,-3))
        if self.duplex:
            up,gate=mx.split(project('up_proj',z),2,axis=-1)
            h=self.activation(up,gate)
        else:
            h=self.activation(project('up_proj',z),project('gate_proj',z))
        if self.pipeline and missing:
            # Only the down planes are writable while Metal reads up and gate.
            mx.async_eval(h)
            start=time.perf_counter()
            finish_down()
            self.fill_time+=time.perf_counter()-start
        y=project('down_proj',h).squeeze(-2)
        self._pending.append((frozenset(unique) if self.pipeline else None,y))
        return y
