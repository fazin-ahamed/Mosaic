"""Experimental Q4 multicast. Benchmark separately until reduction parity is known."""
from functools import lru_cache
import mlx.core as mx
import numpy as np

@lru_cache(maxsize=1)
def kernel():
    return mx.fast.metal_kernel(name='hs3_register_q4',input_names=['x','w','s','b','tasks'],
        output_names=['y'],source="""
        uint lane=thread_position_in_grid.x%32;
        uint col=thread_position_in_grid.x/32;
        uint base=thread_position_in_grid.y*(M+1);
        uint expert=tasks[base];
        uint row=(expert*N+col)*(K/8);
        float acc[M];
        for (uint m=0;m<M;m++) acc[m]=0;
        for (uint j=lane;j<K/8;j+=32) {
            uint u=w[row+j];
            float scale=float(s[(row+j)/8]), bias=float(b[(row+j)/8]);
            for (uint h=0;h<8;h++) {
                float v=float(bfloat(float(u&15)*scale+bias));
                u>>=4;
                for (uint m=0;m<M;m++) {
                    uint r=tasks[base+1+m];
                    if (r!=0xffffffffu) acc[m]+=float(x[(r/F)*K+j*8+h])*v;
                }
            }
        }
        for (uint m=0;m<M;m++) {
            float sum=simd_sum(acc[m]);
            uint r=tasks[base+1+m];
            if (lane==0 && r!=0xffffffffu) y[r*N+col]=bfloat(sum);
        }
        """)

def plan(ids,width):
    if width not in (1,2,4,8,16,32):raise ValueError(width)
    flat=ids.reshape(-1)
    tasks=[]
    for expert in np.unique(flat):
        rows=np.flatnonzero(flat==expert).tolist()
        for start in range(0,len(rows),width):
            chunk=rows[start:start+width]
            tasks.append([int(expert),*chunk,*([0xffffffff]*(width-len(chunk)))])
    return np.asarray(tasks,np.uint32)

def project(x,w,s,b,ids,width,fan):
    e,n,k=w.shape
    if (ids.ndim!=1 or ids.dtype!=np.uint32 or not ids.size or ids.max()>=e or
        x.ndim!=2 or fan<1 or x.shape[0]*fan!=ids.size or x.shape[1]!=8*k or k%8 or
        w.dtype!=mx.uint32 or s.shape!=b.shape or s.shape!=(e,n,k//8) or
        any(a.dtype!=mx.bfloat16 for a in (x,s,b))):raise ValueError("Q4 layout")
    tasks=plan(ids,width)
    return kernel()(inputs=[x,w,s,b,mx.array(tasks)],
        template=[('M',width),('K',8*k),('N',n),('F',fan)],
        grid=(32*n,len(tasks),1),threadgroup=(32,1,1),
        output_shapes=[(ids.size,n)],output_dtypes=[mx.bfloat16])[0]

if __name__=='__main__':
    import json,time
    mx.random.seed(33)
    for fan,k,n in ((8,2048,1024),(1,512,2048)):
        ids=np.tile(np.arange(8,dtype=np.uint32),32)
        x=mx.random.normal((len(ids)//fan,k)).astype(mx.bfloat16)
        w,s,b=mx.quantize(mx.random.normal((8,n,k)).astype(mx.bfloat16),bits=4,group_size=64)
        for width in (1,2,4,8,16,32):
            tasks=plan(ids,width)
            rows=tasks[:,1:].ravel()
            assert np.array_equal(np.sort(rows[rows!=0xffffffff]),np.arange(len(ids)))
            assert np.all(ids[tasks[:,1:]]==tasks[:,:1])
            if not mx.metal.is_available():continue
            ref=mx.gather_qmm(x.reshape(-1,1,1,k),w,s,b,rhs_indices=mx.array(ids.reshape(-1,fan)),
                              transpose=True,group_size=64,bits=4).reshape(-1,n)
            mx.eval(ref)
            fn=lambda:project(x,w,s,b,ids,width,fan)
            y=fn()
            mx.eval(y)
            start=time.perf_counter()
            for _ in range(5):mx.eval(fn())
            ms=200*(time.perf_counter()-start)
            print(json.dumps(dict(fan=fan,width=width,ms=ms,
                  mismatches=int(mx.sum(y.view(mx.uint16)!=ref.view(mx.uint16)).item()))),flush=True)
    print("Route coverage passed, Metal available",mx.metal.is_available())
