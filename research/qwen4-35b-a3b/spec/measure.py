"""Estimate miss frequency on recorded committed rows only, without loading weights."""
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[3]/"artifacts/goal_loop"
with np.load(root/"run-20261228-council/residency/final/priors.npz") as z:
    print(z.files)
    prior=(z["long_math"]+z["long_python"])*.5
print(prior.max(),prior.sum(1)[:5], (prior==0).sum())
trace=np.concatenate([np.fromfile(f,dtype='u1').reshape(-1,40,8)
                      for f in (root/'run-20261231-ora/routeControl').glob('*.routes.u8')])
size=np.array([206]*24+[230]*8+[262]*8)[:,None]/256
counts=np.array([np.bincount(layer.ravel(),minlength=256) for layer in trace.transpose(1,0,2)])
for score in (prior/size,counts/size):
    order=np.argsort(score.ravel(),kind='stable')
    costs=np.broadcast_to(size,prior.shape).ravel()[order]
    for mb in (256,512,1024,1536,2048,2560,3072):
        mask=costs.cumsum()<=mb
        print(mb,mask.sum(),round(np.sum(counts.ravel()[order]*mask*costs)/len(trace),3),"MiB per token")
