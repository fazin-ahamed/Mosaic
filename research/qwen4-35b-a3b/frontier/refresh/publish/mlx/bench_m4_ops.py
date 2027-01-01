"""Offline component tests against the unmodified 3501-4000 research archive."""
import ctypes as ct
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter_ns
import zipfile

import numpy as np

ARCHIVE = "26db41591f4e109540eaea36a1b8220c375d25e9b3784d995e4f6575e791e072"


def native(directory):
    lib = Path(directory)/"components.so"
    subprocess.run(["c++","-std=c++17","-O3","-ffp-contract=off","-fPIC",
                    "-dynamiclib" if sys.platform=="darwin" else "-shared",
                    str(Path(__file__).with_name("m4_ops.cpp")),"-o",str(lib)],check=True)
    op = ct.CDLL(str(lib))
    ptr,num = ct.c_void_p,ct.c_int
    op.screen.argtypes = [ptr,num,num,ptr,ptr]
    op.screen.restype = num
    op.packed.argtypes = [ptr]*6+[num]*3+[ptr,ptr]
    op.packed.restype = None
    return op


def fp32(v):
    return (v.astype("u4")<<16).view("f4")


def index(op,z):
    def read(f):
        return z.read("context/fixtures/qsa/"+f)
    def bf(name):
        return fp32(np.frombuffer(read(name+".bf16"),"<u2"))
    def norm(x):
        return x/np.sqrt((x*x).mean(-1,keepdims=True)+1e-6)
    def rope(x,pos):
        theta = pos[:,None]*np.power(1e7,-2*np.arange(32)/64)
        c,s = np.cos(theta).astype("f4"),np.sin(theta).astype("f4")
        if x.ndim==3:
            c,s = c[:,None],s[:,None]
        a,b = x[...,:32],x[...,32:64]
        y = np.concatenate([a*c-b*s,b*c+a*s,x[...,64:]],-1)
        v = y.view("u4")
        return fp32((v+0x7fff+((v>>16)&1))>>16)

    # Same embedding-derived proxy and projection as the supplied QSA experiment.
    emb = np.stack([bf("emb"+str(i)) for i in (256,4096,8192,24576)]).reshape(512,2048)
    proj = norm(emb) @ bf("weights").reshape(640,2048).T
    ids = np.frombuffer(read("codeA.u32")+read("codeB.u32"),"<u4")%512
    assert len(ids)==131072
    keys = rope(norm(proj[ids.reshape(-1,4),512:].mean(1))*bf("knorm"),np.arange(len(ids)//4)*4)
    hints = np.full(512,np.nan,"f4")
    counters = [0,0,0]
    elapsed = []
    def check(score, key, k):
        score = np.ascontiguousarray(score,dtype="f4")
        target = np.sort(np.argsort(-score,kind="stable")[:k])
        got = np.empty(k,"i4")
        start = perf_counter_ns()
        code = op.screen(score.ctypes.data,len(score),k,hints[key:].ctypes.data,got.ctypes.data)
        elapsed.append(perf_counter_ns()-start)
        assert code in (0,1,2) and np.array_equal(target,got)
        counters[code] += 1
    for end in (8192,40960,65536,131072):
        pos = np.arange(end-128,end)
        q = rope(norm(proj[ids[pos],:512].reshape(-1,4,128))*bf("qnorm"),pos)
        scores = np.maximum(q @ keys[:end//4].T,0).sum(1)
        for v,p in zip(scores,pos,strict=True):
            check(v[:p//4],ids[p],512)
    proxy = counters.copy()
    rng = np.random.default_rng(39)
    for j in range(16):
        hints[0] = 1e12
        check(rng.integers(0,5,32768),0,512)
        check(np.ones(32768),0,512)
        check(rng.random(32768),0,512)
    x = np.array([0,np.nan,1],"f4")
    assert op.screen(x.ctypes.data,3,1,hints.ctypes.data,np.empty(1,"i4").ctypes.data)==-1
    return dict(proxy_counts=proxy,incl_controls=counters,query_ns=elapsed)


def iq1(op,z):
    def read(f):
        return z.read("compression/fixtures/"+f)
    src = read("ggml-common.h").decode().split("iq1s_grid, NGRID_IQ1S)")[1].split("GGML_TABLE_END")[0]
    grid = np.array([int(x,16) for x in re.findall(r"0x[a-fA-F0-9]+",src)],"<u8").view("i1").reshape(2048,8)
    with np.load(io.BytesIO(read("trained_embed.npz")),allow_pickle=False) as a:
        q = (a["weight"][...,None] >> np.arange(0,32,4,dtype="u4"))&15
        emb = (q.reshape(16,32,64).astype("f4")*fp32(a["scales"])[...,None]+fp32(a["biases"])[...,None]).reshape(16,2048)
    results = []
    for rec in json.loads(read("sample_manifest.json"))["rows"]:
        if rec["tensor"]["typ"]!="IQ1_S":
            continue
        cols,rows,_ = rec["tensor"]["shape"]
        buf = read(rec["path"])
        assert hashlib.sha256(buf).hexdigest()==rec["sha256"]
        w = np.frombuffer(buf,"u1").reshape(rows,cols//256,50)
        scales = w[:,:,:2].copy().view("<f2").reshape(rows,-1).astype("f4")
        h = w[:,:,34:].copy().view("<u2")
        high = (h[...,None] >> (3*np.arange(4)))&7
        ids = 256*high+w[:,:,2:34].reshape(*high.shape)
        v = 8*grid[ids].astype("i4")+np.where(h&32768,-1,1)[...,None,None]
        theta = (v*(2*((h>>12)&7)+1)[...,None,None]).astype("i4").reshape(rows,-1,256)
        weights = (theta.astype("f4")*np.float32(.125)*scales[...,None]).reshape(rows,cols)
        for batch in (1,2,4,8):
            x = np.ascontiguousarray(emb[:batch,:cols])
            groups = x.reshape(batch,-1,256)
            xs = np.abs(groups).max(-1)/np.float32(127)
            xs[xs==0] = 1
            a = np.rint(groups/xs[...,None]).clip(-127,127).astype("i1")
            dots = np.empty((batch,rows,cols//256),"i4")
            y = np.empty((batch,rows),"f4")
            args = [w.ctypes.data,grid.ctypes.data,scales.ctypes.data,x.ctypes.data]
            ts = []
            for quant in (False,True):
                start = perf_counter_ns()
                op.packed(*args,a.ctypes.data if quant else None,xs.ctypes.data,rows,cols,batch,
                          dots.ctypes.data,y.ctypes.data)
                ts.append(perf_counter_ns()-start)
                if not quant:
                    ref = np.stack([np.cumsum(weights*t,axis=1)[:,-1] for t in x])
                    assert np.array_equal(y.view("u4"),ref.view("u4"))
                else:
                    expect = np.einsum("rbk,tbk->trb",theta,a,dtype="i4")
                    assert np.array_equal(dots,expect)
                    reduced = (scales[None]*xs[:,None]*expect.astype("f4"))*np.float32(.125)
                    assert np.array_equal(np.cumsum(reduced,axis=2)[:,:,-1],y)
            results.append(dict(source=rec["path"],batch=batch,ints=dots.size,floats=y.size,ns=ts,
                int8_rel_l2=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))))
    assert len(results)==24
    return results


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Checks require Python without -O")
    path = Path(sys.argv[1])
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE:
            raise ValueError("Expected unmodified M4 experiment archive")
    with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(path) as z:
        ops = native(d)
        result = dict(index=index(ops,z),iq1=iq1(ops,z))
        (Path(os.getenv("H2_OUTPUT_DIR","."))/"components.json").write_text(json.dumps(result,indent=2)+"\n")
        print("Exact index support",result["index"]["incl_controls"],"IQ1 cases",len(result["iq1"]))
