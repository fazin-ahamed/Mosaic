"""Native copies over disjoint projection ranges. The caller fences pending Metal readers."""
import ctypes as c
from pathlib import Path
import numpy as np

class Plane(c.Structure):
    _fields_=[('src',c.c_void_p),('dst',c.c_void_p),('stride',c.c_size_t),('dst_stride',c.c_size_t)]

def copier(arrays,bank,capacity,paired=False):
    planes=[]
    count=len(arrays['up_proj'][0])
    for name in ('up_proj','gate_proj','down_proj'):
        dual=paired and name!='down_proj'
        target=bank['up_proj'] if dual else bank[name]
        for a,b in zip(arrays[name],target,strict=True):
            rows=a.shape[1]
            expected=(capacity,rows*(2 if dual else 1),*a.shape[2:])
            if (not a.flags.c_contiguous or not b.flags.c_contiguous or
                not b.flags.writeable or a.dtype!=b.dtype or a.dtype not in (np.uint16,np.uint32)
                or len(a)!=count or b.shape!=expected or a.strides[0]!=a[0].nbytes):
                raise ValueError('Invalid expert bank')
            offset=a.strides[0] if dual and name=='gate_proj' else 0
            planes.append(Plane(a.ctypes.data,b.ctypes.data+offset,a.strides[0],b.strides[0]))
    if len(planes)!=9:raise ValueError('Missing expert planes')
    table=(Plane*9)(*planes)
    fn=c.CDLL(str(Path(__file__).with_name('fill.dylib'))).mosaic_fill_strided
    fn.argtypes=[c.POINTER(Plane),c.POINTER(c.c_uint32),c.c_size_t,c.c_size_t,c.c_size_t]
    fn.restype=None
    def fill(jobs,first=0,width=3,*,defer_down=False):
        if first<0 or width<1 or first+width>3:raise ValueError('Invalid projection range')
        if len({slot for _,slot in jobs})!=len(jobs) or any(
                not 0<=i<count or not 0<=slot<capacity for i,slot in jobs):
            raise ValueError('Invalid cache fill')
        args=(c.c_uint32*(2*len(jobs)))(*(v for pair in jobs for v in pair))
        n=len(jobs)
        if defer_down and (first,width)!=(0,2):raise ValueError('Invalid split fill')
        fn(table,args,n,first,width)
        if defer_down:return lambda:fn(table,args,n,2,1)
    return fill

def row_reader(tables):
    from threading import Lock
    class Head(c.Structure):
        _fields_=[('w',c.c_void_p),('s',c.c_void_p),('b',c.c_void_p),('rows',c.c_size_t)]
    heads=(Head*16)()
    for i in range(16):
        w,s,b=(tables[i,k] for k in ('weight','scales','biases'))
        for a,d,n in ((w,np.uint32,16),(s,np.uint16,2),(b,np.uint16,2)):
            if a.dtype!=d or a.shape!=(len(w),n) or not a.flags.c_contiguous:
                raise ValueError('Invalid Q4 embedding layout')
        heads[i]=Head(w.ctypes.data,s.ctypes.data,b.ctypes.data,len(w))
    heads.tables=tables  # Own the mappings for the lifetime of the native pointers.
    cache=np.zeros((16,256,10),dtype=np.int64)
    victims=np.zeros((16,128),dtype=np.uint8)
    lock=Lock()
    fn=c.CDLL(str(Path(__file__).with_name('fill.dylib'))).mosaic_lookup_lru
    fn.argtypes=[c.POINTER(Head),c.c_void_p,c.c_void_p,c.c_void_p,c.c_size_t,c.c_void_p,c.c_void_p,c.c_void_p]
    fn.restype=c.c_int
    def read(ids):
        if ids.shape[-1:]!=(16,) or ids.dtype.kind not in 'iu':
            raise ValueError('Invalid Q4 head indices')
        ids=np.ascontiguousarray(ids,dtype=np.int64)
        out=tuple(np.empty((*ids.shape,n),dtype=d) for n,d in ((16,np.uint32),(2,np.uint16),(2,np.uint16)))
        with lock:
            if fn(heads,cache.ctypes.data,victims.ctypes.data,ids.ctypes.data,ids.size,*(a.ctypes.data for a in out)):
                raise ValueError('Invalid Q4 embedding index')
        return out
    return read
