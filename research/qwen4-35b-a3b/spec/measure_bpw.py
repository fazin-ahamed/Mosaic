"""Inventory the shipped GGUF payload and round-trip independently addressable expert packets."""
import contextlib
import json
import math
import subprocess
import threading

import numpy as np

from worker import OUT, SHIP, require, verify
from live import cool, monitor
from gg import GGUF, TYPES


def transform(data, width, mode, inverse=False):
    a=np.frombuffer(data,dtype=np.uint8)
    if mode=="columns":
        a=a.reshape(width,-1).T if inverse else a.reshape(-1,width).T
    elif mode=="planes":
        bits=np.unpackbits(a)
        a=np.packbits(bits.reshape(8*width,-1).T if inverse else bits.reshape(-1,8*width).T)
    return a.tobytes()


def screen(parts):
    raw=b"".join(data for data,_ in parts)
    # One seekable frame per expert. Block widths follow the GGUF types.
    sizes={"raw":len(raw)}
    for mode in ("plain","columns","planes"):
        buf=b"".join(transform(data,width,mode) for data,width in parts)
        def zstd(data,flag):
            return subprocess.run(["zstd","-q","--single-thread","-c",flag],
                                  input=data,stdout=subprocess.PIPE,check=True).stdout
        frame=zstd(buf,"-7")
        decoded=zstd(frame,"-d")
        require(len(decoded)==len(raw),"invalid packet length")
        offset=0
        for data,width in parts:
            block=decoded[offset:offset+len(data)]
            require(transform(block,width,mode,True)==data,"packet mismatch")
            offset+=len(data)
        sizes[mode]=len(frame)
    return sizes


def inventory(gg,names):
    n=sum(math.prod(gg.t[k][1]) for k in names)
    b=sum(gg.nbytes(k) for k in names)
    return dict(weights=n,bytes=b,bpw=8*b/n)


def measure(paths):
    gg,ple=[GGUF(str(path),head) for path,head in zip(paths,(11<<20,4096))]
    names=[[f"blk.{l}.ffn_{p}_exps.weight" for p in ("gate","up","down")] for l in range(40)]
    main=inventory(gg,gg.t)
    lookup=inventory(ple,ple.t)
    experts=inventory(gg,[k for layer in names for k in layer])
    for shard,info,path in zip((gg,ple),(main,lookup),paths):
        require(shard.base+info["bytes"]==path.stat().st_size,"unexpected payload or padding")
    report=dict(main=main,lookup=lookup,experts=experts,
                pair_bpw=8*(main["bytes"]+lookup["bytes"])/(main["weights"]+lookup["weights"]))
    fixed=main["bytes"]-experts["bytes"]
    report["expert_bpw_for_main_2"]=(2*main["weights"]-8*fixed)/experts["weights"]
    report["main_bpw_if_experts_2"]=(8*fixed+2*experts["weights"])/main["weights"]
    samples=[]
    for l,layer in enumerate(names):
        cool(82000,81000)
        for e in (7,83,149,229):
            parts=[(gg.raw(k,(e,256)),TYPES[gg.t[k][0]][2]) for k in layer]
            samples.append(dict(layer=l,expert=e,sizes=screen(parts)))
    # Four equally sized samples from every layer. Count a mode byte and a
    # 64-bit offset per expert plus a final end offset for the complete bank.
    def project(n):
        size=n*64+40*256*9+8
        return dict(bytes=size,expert_bpw=8*size/experts["weights"],
                    main_bpw=8*(fixed+size)/main["weights"])
    require(sum(s["sizes"]["raw"] for s in samples)*64==experts["bytes"],"sample coverage")
    report["projected"]={mode:project(sum(s["sizes"][mode] for s in samples))
                         for mode in ("plain","columns","planes")}
    report["projected"]["best_per_packet"]=project(sum(min(s["sizes"].values()) for s in samples))
    print(json.dumps(report,indent=2))
    (OUT/"density.json").write_text(json.dumps(dict(report,samples=samples),indent=2)+"\n")


if __name__=="__main__":
    _,paths=verify()
    require(paths[0]==SHIP,"unexpected pair")
    with contextlib.ExitStack() as stack:
        files=[stack.enter_context(f.open("rb")) for f in paths[:2]]
        stop=threading.Event()
        thread=threading.Thread(target=monitor,args=(stop,files),daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(stop.set)
        cool()
        measure(paths[:2])
