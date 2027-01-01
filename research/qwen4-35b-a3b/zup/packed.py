"""Differential test of the FP32 direct CUDA path on the supplied K shapes."""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import numpy as np

from audit import DEST, FIX, need, records, save, sha, verify

EXPERTS = (0,2,4,6,7)
PROJS = ("gate_proj","up_proj","down_proj")


def bf(words):
    return (words.astype("<u4")<<16).view("<f4")


def unpack(w):
    return np.stack((w&15,w>>4),axis=-1).reshape(*w.shape[:-1],-1)


def reference(w,s,b):
    return (unpack(w).reshape(*s.shape,64)*bf(s)[...,None]+bf(b)[...,None]).reshape(len(w),-1)


def pack(w,s,b):
    rows,groups = s.shape
    need(0<rows<=2048 and 0<groups<=32 and b.shape==s.shape and
         w.shape==(rows,32*groups) and w.dtype==np.uint8 and s.dtype==b.dtype==np.uint16,"shape")
    raw = w.tobytes()+s.tobytes()+b.tobytes()
    complete = rows-rows%2
    paired = np.empty_like(w)
    if complete:
        a = w[:complete:2]
        z = w[1:complete:2]
        tmp = paired[:complete].reshape(-1,groups*64)
        tmp[:,0::2] = (a&15)|(z<<4)
        tmp[:,1::2] = (a>>4)|(z&240)
        need(np.array_equal(tmp&15,unpack(a)) and np.array_equal(tmp>>4,unpack(z)), "pair round trip")
    if rows%2:
        paired[-1] = w[-1]
    words = (s.astype("<u4")|(b.astype("<u4")<<16)).ravel()
    table,ix = np.unique(words,return_inverse=True)
    ix = ix.ravel().astype("<u2")
    if len(table)>4096 or len(table)*4+(len(ix)*3+1)//2>=words.nbytes:
        return raw,paired.tobytes()+raw[w.size:],0,len(table)
    stream = np.zeros((len(ix)*3+1)//2,"u1")
    stream[::3] = ix[::2]
    stream[1::3] = ix[::2]>>8
    stream[1:len(ix)//2*3:3] |= (ix[1::2]<<4).astype("u1")
    stream[2::3] = ix[1::2]>>4
    i = np.arange(len(ix))
    pos = 3*i//2
    idx = ((stream[pos].astype("<u2")|(stream[pos+1].astype("<u2")<<8))>>(4*(i&1)))&4095
    need(np.array_equal(table[idx],words),"metadata round trip")
    return raw,paired.tobytes()+table.tobytes()+stream.tobytes(),len(table),len(table)


def inputs(source):
    data = {}
    for spec in source["q4_fixture"]:
        proj,field = spec["name"].split(".")[-2:]
        raw = b"".join((FIX/f).read_bytes() for f in spec["parts"])
        rows = 2048 if proj=="down_proj" else 512
        data[proj,field] = np.frombuffer(raw,"u1" if field=="weight" else "<u2").reshape(8,rows,-1)
    with np.load(FIX/"trained_embed.npz",allow_pickle=False) as e:
        emb = reference(e["weight"].view("u1"),e["scales"],e["biases"])
    def weights(p,i):
        return tuple(data[p,k][i] for k in ("weight","scales","biases"))
    acts = {}
    for i in EXPERTS:
        gate = emb@reference(*weights("gate_proj",i)).T
        up = emb@reference(*weights("up_proj",i)).T
        acts[i] = gate/(1+np.exp(-np.clip(gate,-80,80)))*up
    return weights,emb,acts


def main():
    verify(sys.argv[1])
    with ZipFile(sys.argv[1]) as z:
        rows = records(z,"kernels/cases.csv")
        source = json.loads(z.read("kernels/SOURCES.json"))
    weights,emb,acts = inputs(source)
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,driver_version",
                                   "--format=csv,noheader"],text=True).strip()
    need(", 8.6," in gpu,"this build targets sm_86")
    work = DEST/"work"
    work.mkdir()
    code = Path(__file__).with_name("paired.cu")
    lib = work/"paired.so"
    flags = ["-O3","-std=c++17","-arch=sm_86","-Xcompiler","-fPIC","-shared"]
    subprocess.run(["/usr/local/cuda/bin/nvcc",*flags,code,"-o",lib],check=True)
    dll = ct.CDLL(str(lib))
    dll.check.argtypes = [ct.c_int]*4+[ct.c_void_p]*4+[ct.c_int]
    dll.bench.argtypes = [ct.c_int,ct.c_int,ct.c_void_p]
    complete = []
    errors = []
    words = packed_count = 0
    def test(p,i,w,s,b,x,case=None):
        nonlocal words,packed_count
        raw,alt,entries,unique = pack(w,s,b)
        n,g = s.shape
        if case:
            need((len(raw),len(alt),unique)==tuple(int(case[k]) for k in
                ("source_total_B","paired12_total_B","pair_dict_entries")),case["case"])
        x = np.ascontiguousarray(x,dtype="<f4")
        need(x.shape[1]==g*64 and 1<=len(x)<=8 and np.isfinite(x).all(),"FP32 input")
        out = np.full((3,len(x),n),np.nan,dtype="f4")
        rc = dll.check(n,g,len(x),entries,raw,alt,x.ctypes.data,out.ctypes.data,int(case is None))
        need(rc==0 and np.isfinite(out).all() and
             np.all(out.view("u4")==out[0].view("u4")),("CUDA parity",rc,p,i))
        expected = x.astype("d")@reference(w,s,b).astype("d").T
        error = np.max(np.abs(out[0]-expected))/max(1e-20,np.max(np.abs(expected)))
        need(error<2e-4,("FP64 oracle",error))
        if case:
            words += out[0].size
            packed_count += int(entries>0)
        else:
            complete.append(dict(proj=p,expert=i,rows=n,raw=len(raw),paired=len(alt),entries=entries,
                                 output_sha256=sha(out[0].tobytes())))
        errors.append(float(error))

    for case in rows:
        p,i = case["projection"],int(case["expert"])
        pi,ei = PROJS.index(p),EXPERTS.index(i)
        n,k,g,batch,off = (int(case[key]) for key in ("rows","k","groups","batch","row_offset"))
        w,s,b = weights(p,i)
        window = slice(off,off+n)
        x = np.zeros((batch,64*g),"f4")
        if case["input"]=="embedding_or_FFN":
            x[:,:k] = (acts[i] if pi==2 else emb)[(np.arange(batch)*3+ei*2+pi)%16,:k]
        else:
            need(case["input"]=="zero_busy_signed_stress","input kind")
            t,j = np.arange(k)[None,:],np.arange(batch)[:,None]
            x[:,:k] = np.where((3*t+17*j+pi+ei)%11<3,-128,np.where((t+5*j)%7<3,127,(t+j+13*i)%31-15))
            x[:,:k] *= (t//64+pi+ei)%3!=0
        test(p,i,w[window,:32*g],s[window,:g],b[window,:g],x,case)
    for p in PROJS:
        for i in EXPERTS:
            test(p,i,*weights(p,i),(acts[i] if p=="down_proj" else emb)[i:i+1])
    times = np.empty((12,3),dtype="f4")
    need(dll.bench(len(times),100,times.ctypes.data)==0,"CUDA event timing")
    times = times.astype("d")/100
    need(np.isfinite(times).all() and np.all(times>0),"events")
    totals = {key:sum(t[key] for t in complete) for key in ("raw","paired","rows")}
    need((totals["raw"],totals["rows"])==(8847360,15360),"coverage")
    result = dict(device=gpu,kernel=sha(code.read_bytes()),flags=flags,shape_cases=len(rows),
                  dictionary_cases=packed_count,raw_metadata_fallback=len(rows)-packed_count,
                  shape_words=words,differing_words=0,max_scaled_error_fp64=max(errors),
                  full=totals,projections=complete,times_ms=times.tolist(),
                  order=["raw","paired12","palette12"],median_ms=np.median(times,axis=0).tolist(),
                  paired_wins=int((times[:,1]<times[:,0]).sum()),palette_wins=int((times[:,2]<times[:,0]).sum()))
    save("packed.json",result)
    print({k:v for k,v in result.items() if k not in ("projections","times_ms")})


if __name__=="__main__":
    main()
