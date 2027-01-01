"""Experimental Apple GPU expert path. Native affine Q4, no host route readback."""
from functools import lru_cache
import hashlib,mmap,os,tempfile
from pathlib import Path
import mlx.core as mx
import numpy as np
from experts import Routed

def align_plane(a):
    # Some safetensors headers leave uint32 data at a two-byte offset.
    # Materialize just those planes once, never the entire shard in RAM.
    if a.offset%a.itemsize==0:return a
    path=Path(a.filename).resolve()
    stat=path.stat()
    key=hashlib.sha256(str((path,stat.st_size,stat.st_mtime_ns,a.offset,a.nbytes)).encode()).hexdigest()
    cache=Path(os.getenv('MOSAIC_DIRECT_CACHE',Path.home()/'Library/Caches/Mosaic/direct-v1'))
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    dest=cache/key
    size=(a.nbytes+mmap.PAGESIZE-1)//mmap.PAGESIZE*mmap.PAGESIZE
    if not dest.exists():
        with tempfile.NamedTemporaryFile(dir=cache,delete=False) as f:
            tmp=Path(f.name)
            try:
                view=memoryview(a).cast('B')
                for start in range(0,a.nbytes,4<<20):
                    f.write(view[start:start+(4<<20)])
                f.truncate(size)
                f.flush()
                os.fsync(f.fileno())
                os.replace(tmp,dest)
            finally:tmp.unlink(missing_ok=True)
    if dest.stat().st_size!=size:raise ValueError('Incomplete aligned plane')
    return np.memmap(dest,a.dtype,'r',shape=a.shape)

def page_view(a):
    # Metal wraps a page-aligned base. Slice only after importing that base.
    if not isinstance(a,np.memmap) or not a.flags.c_contiguous:
        raise ValueError('Expected aligned contiguous checkpoint plane')
    a=align_plane(a)
    page=mmap.PAGESIZE
    start=a.offset//page*page
    stop=min(os.path.getsize(a.filename),((a.offset+a.nbytes+page-1)//page)*page)
    if stop<a.offset+a.nbytes:raise ValueError('Truncated plane')
    view=np.memmap(a.filename,a.dtype,'r',offset=start,shape=((stop-start)//a.itemsize,))
    # Random routed accesses cross large gaps. Suppress unrelated page read-ahead.
    if os.getenv('MOSAIC_RANDOM_READ')=='1':
        view._mmap.madvise(mmap.MADV_RANDOM)
    return view,(a.offset-start)//a.itemsize

def mapped(a):
    data,offset=page_view(a)
    base=mx.from_dlpack(data,copy=False)
    return base[offset:offset+a.size].reshape(a.shape)

@lru_cache(maxsize=1)
def pair_kernel():
    # Two channels of both projections per SIMD group. Reuse one activation
    # fragment across four dot products without constructing a paired bank.
    return mx.fast.metal_kernel(name='mosaic_direct_pair4',
        input_names=['x','ids','uw','us','ub','gw','gs','gb'],
        output_names=['up','gate'],source="""
        uint lane = thread_position_in_grid.x & 31u;
        uint col = 2u * (thread_position_in_grid.x >> 5);
        uint route = thread_position_in_grid.y;
        uint expert = ids[route];
        if (expert >= E) return;
        uint ix = (route / F) * K + 16u * lane;
        uint row = expert * N + col;
        float4 acc = float4(0.0f);
        for (uint block=0; block<K; block+=512) {
            uint j = block + 16u * lane;
            uint q = (row*K + j)/8;
            uint z = (row*K + j)/64;
            uint4 lo = uint4(uw[q],gw[q],uw[q+K/8],gw[q+K/8]);
            uint4 hi = uint4(uw[q+1],gw[q+1],uw[q+K/8+1],gw[q+K/8+1]);
            float4 scale = float4(us[z],gs[z],us[z+K/64],gs[z+K/64]);
            float4 bias = float4(ub[z],gb[z],ub[z+K/64],gb[z+K/64]);
            float4 dot4 = float4(0.0f);
            float sum = 0.0f;
            for (uint group=0;group<4;group++){
                uint i=ix+block+group*4;
                float4 v=float4(x[i],x[i+1],x[i+2],x[i+3]);
                sum+=v.x+v.y+v.z+v.w;
                uint4 u=(group<2?lo:hi)>>((group&1u)*16u);
                dot4+=v.x*float4(u&15u)+(v.y/16.0f)*float4(u&240u)
                     +(v.z/256.0f)*float4(u&3840u)+(v.w/4096.0f)*float4(u&61440u);
            }
            acc+=scale*dot4+sum*bias;
        }
        float4 y=float4(simd_sum(acc.x),simd_sum(acc.y),simd_sum(acc.z),simd_sum(acc.w));
        if(lane==0) {
            uint out_i=route*N+col;
            up[out_i]=bfloat(y.x); gate[out_i]=bfloat(y.y);
            up[out_i+1]=bfloat(y.z); gate[out_i+1]=bfloat(y.w);
        }
        """)

def project_pair(x,ids,up,gate):
    e,n,k=up[0].shape
    k*=8
    if (x.dtype!=mx.bfloat16 or ids.dtype!=mx.uint32 or k%512 or n%4 or
        ids.shape[:-1]!=x.shape[:-1] or x.shape[-1]!=k or not ids.size):
        raise ValueError('Expected BF16 tokens and per-token uint32 routes')
    for w,s,b in (up,gate):
        if (w.shape!=(e,n,k//8) or w.dtype!=mx.uint32 or s.dtype!=mx.bfloat16 or
            b.dtype!=mx.bfloat16 or s.shape!=b.shape or s.shape!=(e,n,k//64)):
            raise ValueError('Expected affine Q4 group size 64')
    shape=(*ids.shape,1,n)
    return pair_kernel()(inputs=[x,ids,*up,*gate],template=[('K',k),('N',n),('E',e),('F',ids.shape[-1])],
        grid=(16*n,ids.size,1),threadgroup=(64,1,1),output_shapes=[shape,shape],
        output_dtypes=[mx.bfloat16,mx.bfloat16])

class Direct(Routed):
    calls=0
    fused_calls=0
    def __init__(self,activation,arrays,fused,load=mapped):
        super().__init__(activation,arrays)
        self.fused=fused
        def planes(parts):
            w,s,b=map(load,parts)
            return w,s.view(mx.bfloat16),b.view(mx.bfloat16)
        object.__setattr__(self,'_weights',{name:planes(parts) for name,parts in arrays.items()})

    def __call__(self,x,indices):
        self.calls+=1
        ids=indices.astype(mx.uint32)
        ordered=ids.size>=64
        z=mx.expand_dims(x,(-2,-3))
        if ordered:
            # order is a permutation even for repeated experts. Every output
            # index is written once, so no inverse argsort or atomics are needed.
            flat=ids.flatten()
            order=mx.argsort(flat)
            undo=mx.put_along_axis(mx.zeros_like(order),order,mx.arange(order.size,dtype=order.dtype),axis=0)
            z=z.flatten(0,-3)[order//ids.shape[-1]]
            ids=flat[order]
        def project(name,data):
            return mx.gather_qmm(data,*self._weights[name],rhs_indices=ids,
                transpose=True,group_size=64,bits=4,sorted_indices=ordered)
        if self.fused and not ordered and x.dtype==mx.bfloat16:
            self.fused_calls+=1
            u,g=project_pair(x,ids,self._weights['up_proj'],self._weights['gate_proj'])
        else:
            u,g=project('up_proj',z),project('gate_proj',z)
        y=project('down_proj',self.activation(u,g))
        if ordered:y=mx.unflatten(y[undo],0,indices.shape)
        return y.squeeze(-2)
