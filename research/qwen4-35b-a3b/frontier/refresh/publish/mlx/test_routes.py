"""Check queued row ownership and bytes using the compiled MLX CPU primitive."""
import mlx.core as mx
import numpy as np
import mosaic_route

mx.set_default_device(mx.cpu)
def planes(n,paired=False):
    return [np.zeros((n,rows,cols//(64 if i else 8)),np.uint16 if i else np.uint32)
            for rows,cols in ([(1024,2048)] if paired else [(512,2048)]*2)+[(2048,512)]
            for i in range(3)]

src=planes(16)
for i,a in enumerate(src):a[:]=np.arange(16)[:,None,None]*10+i
for paired in (False,True):
    for cap in (0,4,8):
        dst=planes(64+cap,paired)
        pool=mosaic_route.Pool(dst,64+cap,True)
        layer=mosaic_route.Layer(pool,src,cap)
        for n in (1,2,8,1,8):
            ids=(np.arange(n*8,dtype=np.uint32)+n)%16
            x=mx.array(ids)
            index,ready=layer.enqueue(x,x,n!=2)
            mx.eval(index if ready is None else ready)
            where=np.asarray(index)
            assert len(set(where.tolist()))==len(set(ids.tolist()))
            for e,s in set(zip(ids.tolist(),where.tolist())):
                for i,a in enumerate(src):
                    row=dst[i-3 if paired and i>=3 else i][s]
                    if paired and i<6:row=row[:512] if i<3 else row[512:]
                    assert np.array_equal(a[e],row)
print('MLX CPU route queue and staged bytes passed')
