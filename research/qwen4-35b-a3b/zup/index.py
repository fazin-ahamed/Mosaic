"""Compact the immutable pooled-key plane and score the real saved Q8 keys."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import struct
import subprocess

import numpy as np

from audit import DEST, ROOT, need, save, sha
from context import ARCHIVE, N, SNAPSHOT, evict, regions, recipe, thermal

H = ROOT/"research/qwen4-35b-a3b/budget45"
WIDTH = 136
LAYERS = 10


def compact(rows):
    # A complete quartet always reserves its fourth physical cell. Do not
    # discard a spare scatter outside that set, even if it is never scored.
    if rows.dtype!=np.uint8 or rows.shape!=(N,2,WIDTH):
        return None
    present = rows[:,1].any(axis=1)
    present[3::4] = False
    extra = np.flatnonzero(present)
    if len(extra)>1:
        return None
    slot = int(extra[0]) if len(extra) else -1
    stray = rows[slot,1].tobytes() if slot>=0 else bytes(WIDTH)
    payload = (rows[:,0].tobytes()+rows[3::4,1].tobytes()+stray+struct.pack("<i4x",slot))
    return payload,slot


def selected_scorer(scorer):
    # Specialize only the key address. Keep arithmetic and mask order fixed.
    for old,new in [("template<ggml_type Type=", "template<int Pitch, ggml_type Type="),
                    ("budget_index4(", "selected_index4(const int *selection, "),
                    ("stride*min(row+i,rows-1)", "stride*Pitch*selection[min(row+i,rows-1)]")]:
        need(scorer.count(old)==1, "unexpected scorer source")
        scorer = scorer.replace(old,new)
    return scorer


def compile_probe():
    build = Path(os.environ.get("MSC_BUILD",Path.home()/"Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc"))
    ggml = build/"llama/ggml"
    work = DEST/"work"
    work.mkdir()
    src = Path(__file__).with_name("index.cu")
    gather = (H/"build/df120/gather.cu").read_text()
    start = gather.index("static __global__ void mosaic_pool_copy_q8(")
    kernel = gather[start:gather.index("\n}",start)+2]
    (work/"copy_q8.cuh").write_text(kernel+"\n")
    # Generate a private specialization. The pinned production header, mask
    # order, dequantizer and reduction stay identical across all three arms.
    scorer = (H/"index.cuh").read_text()
    indirect = selected_scorer(scorer)
    (work/"selected.cuh").write_text(indirect)
    binary = work/"index.so"
    command = ["/usr/local/cuda/bin/nvcc","-arch=sm_86","-std=c++17","-O3","-use_fast_math",
               "-extended-lambda","-Xcompiler=-fPIC","--shared","-DGGML_CUDA_USE_GRAPHS"]
    for inc in [work,H,ggml/"include",ggml/"src",ggml/"src/ggml-cuda","/usr/local/cuda/include/cccl"]:
        command.extend(["-I",inc])
    subprocess.run([*command,src,"-o",binary],check=True)
    dll = ct.CDLL(str(binary))
    dll.allocate_index.argtypes = [ct.c_void_p]
    dll.add_layer.argtypes = [ct.c_int,ct.c_void_p,ct.c_void_p]
    dll.scores.argtypes = [ct.c_int,ct.c_int]+[ct.c_void_p]*4
    dll.branches.argtypes = [ct.c_void_p]*4
    return dll,dict(source=sha(src.read_bytes()),gather=sha(kernel.encode()),
                    scorer=sha(scorer.encode()),indirect=sha(indirect.encode()),binary=sha(binary.read_bytes()))


def layers():
    digest = hashlib.sha256()
    with ARCHIVE.open("rb",buffering=0) as f:
        for name,n,_,expected in regions():
            thermal()
            raw = f.read(n)
            need(len(raw)==n and (expected is None or raw==expected),"snapshot fields")
            digest.update(raw)
            evict(f)
            if name=="positions":
                meta = np.frombuffer(raw,"<i4").reshape(N,6)
                need(np.array_equal(meta[:,0],np.arange(N)) and np.all(meta[:,1]==1)
                     and np.all(meta[:,5]==0),"require an ordered, single sequence")
            if name=="index":
                yield raw
        need(not f.read(1) and digest.hexdigest()==SNAPSHOT,"snapshot changed")


def test_branches(dll,rng):
    total = N//4+256
    ids = rng.integers(0,N//4,size=(2,256),dtype="i4")
    q = rng.standard_normal((2,4,4,128),dtype="f4")
    masks = np.zeros((2,4,total),dtype="f2")
    for b,valid in enumerate((96,192)):
        for step in range(4):
            masks[b,step,N//4+valid-int(step<3):] = -np.inf
    out = np.empty((2,3,LAYERS,4,total),dtype="f4")
    need(dll.branches(*(a.ctypes.data for a in (ids,q,masks,out)))==0,"branch test")
    need(np.all(out.view("u4")==out[:,:1].view("u4")),"split scores")
    need(np.all(np.isneginf(out)==np.isneginf(masks[:,None,None])) and
         np.all(np.isfinite(out)|np.isneginf(out)),"mask")
    return dict(readers=2,queries_per_reader=4,score_words=out[:,0].size,
                padded_tail_pools=256,tail_scratch_bytes=2*256*WIDTH,
                score_hash=sha(out[:,0].tobytes()),mismatches=0)


def main():
    key = recipe()
    device = subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,driver_version",
                                      "--format=csv,noheader"],text=True).strip()
    need(", 8.6," in device,"sm_86 required")
    dll,hashes = compile_probe()
    free = np.zeros(3,dtype=np.uint64)
    need(dll.allocate_index(free.ctypes.data)==0,"device allocation")
    identities = []
    sizes = [0,0]
    probes = []
    try:
        for l,raw in enumerate(layers()):
            a = np.frombuffer(raw,np.uint8).reshape(N,2,WIDTH)
            packed = compact(a)
            need(packed is not None,"unsupported layout, use original")
            payload,slot = packed
            need(len(payload)==(N+N//4+1)*WIDTH+8,"extent")
            need(dll.add_layer(l,raw,payload)==0,"device byte mismatch")
            identities.append(dict(layer=4*l+3,raw=sha(raw),split=sha(payload),exception=slot))
            sizes[0] += len(raw)
            sizes[1] += len(payload)
        need(len(identities)==LAYERS,"ten index planes")
        rng = np.random.default_rng(20270101)
        def compare(x,ids):
            batch,count = x.shape[1],len(ids)
            out = np.empty((3,LAYERS,batch,count),dtype="f4")
            times = np.empty((12,3),dtype="f4")
            rc = dll.scores(batch,count,ids.ctypes.data,x.ctypes.data,out.ctypes.data,times.ctypes.data)
            need(rc==0 and np.isfinite(out).all() and np.any(out>0) and
                 np.all(out.view("u4")==out[0].view("u4")),("scores",rc))
            times = times.astype("d")/16
            need(np.isfinite(times).all() and np.all(times>0),"events")
            med = np.median(times,axis=0)
            stats = dict(batch=batch,pools=count,words=out[0].size,hash=sha(out[0]),
                         median_ms=med.tolist(),wins=int((times[:,1]<times[:,0]).sum()),
                         reduction_pct=float(100*(1-med[1]/med[0])),times_ms=times.tolist())
            probes.append(stats)
            print(batch,count,stats["median_ms"],stats["wins"])

        for batch in (1,4):
            x = rng.standard_normal((LAYERS,batch,4,128),dtype=np.float32)
            compare(x,np.arange(N//4,dtype="i4"))
            compare(x,rng.choice(N//4,512,replace=False).astype("i4"))
        branches = test_branches(dll,rng)
        for count in (1,3,31,33,511,513,1025,4095):
            ids = rng.integers(0,N//4,count,dtype="i4")
            ids[::2] = N//4-1
            compare(x,ids)
    finally:
        need(dll.release_index()==0,"final fence")
    result = dict(recipe=key,device=device,hashes=hashes,positions=N,identities=identities,
                  payload_bytes=sizes,free_samples_bytes=free.tolist(),bytes_verified=sizes[0],
                  order=["gather","compact_direct","interleaved_direct"],
                  score_words=sum(p["words"] for p in probes),mismatches=0,probes=probes,
                  branches=branches)
    print(sizes,free.tolist(),result["score_words"])
    save("index.json",result)


if __name__=="__main__":
    main()
