import os
from promotions import BANK, SIZE, index
from gg import GGUF
from pathlib import Path
import ctypes as ct
import numpy as np
import json

def test(here,ship,out):
    lib=ct.CDLL(str(here/os.environ.get('BUDGET45_BUILD','build')/'check.so'))
    gg=GGUF(str(ship))
    samples=[]
    for l in (0,24,32):
        names=[f'blk.{l}.ffn_{r}_exps.weight' for r in ('gate','up','down')]
        samples.append((gg.t[names[0]][0],gg.t[names[2]][0],
                        b''.join(gg.raw(n,(0,256)) for n in names)))
    with BANK.open('rb') as f:
        for q in (2,3):
            off=next(v[0] for k,v in index().items() if k.endswith('.'+str(q)))
            f.seek(off)
            samples.append((9+q,9+q,f.read(SIZE[q])))
    rng=np.random.default_rng(401)
    checks=[]
    for gu,down,raw in samples:
        for rows in (1,4,54):
            x=rng.normal(size=(rows,2048)).astype(np.float32)
            result=np.empty(2,np.float64)
            assert not lib.compare_expert(gu,down,raw,ct.c_void_p(x.ctypes.data),rows,ct.c_void_p(result.ctypes.data))
            checks.append(dict(gu=gu,down=down,rows=rows,relative_l2=result[0],max_abs=result[1]))
            print(checks[-1])
    (out/'checks.json').write_text(json.dumps(checks,indent=2))
    assert all(v['relative_l2']<.01 for v in checks)
