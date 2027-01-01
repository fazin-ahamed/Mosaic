"""Exercise the resident lookup for all three packet sizes within a paged budget."""
from types import SimpleNamespace
from unittest.mock import patch

import worker
from placement import placement, SIZES


def mixed(*args):
    plan=placement(*args)
    gpu=plan["slots"]
    # Take one whole layer of each size. Pay for them by reducing the
    # remaining RAM allocations, including room for the largest prefill.
    full={max((l for l,s in enumerate(SIZES) if s==size),key=gpu.__getitem__)
          for size in set(SIZES)}
    for fraction in range(256,-1,-1):
        ram=[256-g if l in full else (256-g)*fraction//256 for l,g in enumerate(gpu)]
        spill=max((256-g-r)*s*4096 for g,r,s in zip(gpu,ram,SIZES))
        total=spill+sum(r*s*4096 for r,s in zip(ram,SIZES))
        if spill and total<=plan["host"]:
            return dict(plan,ram=ram,host=total,overflow=spill,audit_layers=sorted(full))
    raise ValueError("Insufficient space to exercise all packet sizes")


if __name__=="__main__":
    worker.require(worker.PAGED and worker.WINDOW==131072,"Use --paged 131072")
    with patch.object(worker,"placement",mixed):
        worker.bench(SimpleNamespace(count=1,archive=True,modes=["audit"],margin=.15,retile=16))
