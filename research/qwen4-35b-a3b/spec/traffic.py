"""Packed bytes for a serialized target step. No timing or DRAM counter claims."""
from collections import Counter
import hashlib
import json
import sys
import threading
import numpy as np

from live import GGUF, OUT, SHIP, monitor, F
from gg import TYPES
from worker import verify
from placement import SIZES

sys.path.insert(0,str(F/"publish/mlx"))
from route_tiles import tiles


def replay():
    # Only committed rows are available. Group consecutive rows within
    # each prompt, ignoring rollback, cache misses and backend differences.
    root=OUT.parent.parent/"run-20261231-ora/routeControl"
    results={}
    for line in (root/"answers.jsonl").read_text().splitlines():
        row=json.loads(line)
        name=row["task"]
        ids=np.fromfile(root/f"{name}.routes.u8",np.uint8).reshape(-1,40,8)
        assert hashlib.sha256(ids.astype(np.int32).tobytes()).hexdigest()==row["routes"]
        sizes=Counter()
        for width in (1,2,4):
            for start in range(0,len(ids),width):
                for layer,rows in enumerate(ids[start:start+width].transpose(1,0,2)):
                    # Remap the expert IDs to the physical slots a 32-slot
                    # bank would use. The eviction order cannot affect reuse.
                    flat=rows.flatten().tolist()
                    slots={expert:i for i,expert in enumerate(dict.fromkeys(flat))}
                    plan=tiles([slots[e] for e in flat],32)
                    sizes[width]+=len(plan)*SIZES[layer]*4096
        results[name]=dict(rows=len(ids),packed_bytes=sizes)
    return results

_, files=verify()
stop=threading.Event()
with SHIP.open("rb") as fd:
    thread=threading.Thread(target=monitor,args=(stop,[fd]),daemon=True)
    thread.start()
    try:
        gg=GGUF(str(SHIP),11<<20)
    finally:
        stop.set()
        thread.join()

sizes=Counter()
layouts=Counter()
for name,(kind,dims,_) in gg.t.items():
    key=name
    if name.startswith("blk."):
        _,layer,key=name.split(".",2)
        if int(layer)>=40:continue # built-in draft
    if len(dims)<2:continue
    size=gg.nbytes(name)
    if "_exps." in name:
        assert dims[-1]==256
        layouts[TYPES[kind][0]]+=1
        size=size*8//256
    sizes[key]+=size
result={"matrix_bytes":dict(sizes),"expert_tensors":dict(layouts)}
# A traffic model only. Treat the token embedding as one lookup, omit
# recurrent vectors, caches, PLE, workspaces, draft and storage entirely.
active=sum(v for name,v in sizes.items() if name!="token_embd.weight")
result.update(serial_matrix_bytes=active, routed_bytes=sum(v for k,v in sizes.items() if "_exps." in k),
              at_100_GB_s=100*active/1e9, serial_at_120GB_s=120e9/active)
result["committed_replay"]=replay()
serial=sum(r["packed_bytes"][1] for r in result["committed_replay"].values())
shared=sum(r["packed_bytes"][4] for r in result["committed_replay"].values())
result["routed_saving_width4"]=1-shared/serial
print(json.dumps(result,indent=2))
(OUT/"traffic.json").write_text(json.dumps(result,indent=2)+"\n")
