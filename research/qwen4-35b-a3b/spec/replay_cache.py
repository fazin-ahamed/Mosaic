"""Development screen only. Counts bytes on committed rows, ignoring rollback and prefill."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from placement import SIZES, balance_host

out=Path(os.environ['H2_OUTPUT_DIR'])
root=out.parent.parent
plan=json.loads((out.parent/'overlap-control/storage.json').read_text())
with np.load(root/'run-20261228-council/residency/final/priors.npz') as priors:
    prior=(priors['long_math']+priors['long_python'])*.5
routes=root/'run-20261231-ora/routeControl'
data=[]
for line in (routes/'answers.jsonl').read_text().splitlines():
    row=json.loads(line)
    ids=np.fromfile(routes/(row["task"]+'.routes.u8'),np.uint8).reshape(-1,40,8)
    assert hashlib.sha256(ids.astype(np.int32).tobytes()).hexdigest()==row["routes"]
    data.append(ids)
size=np.array(SIZES)*4096
gpu=np.array(plan['slots'])
host=np.array(plan['ram'])
print('prior',prior.min(),prior.max(),prior.sum(1).min(),prior.sum(1).max(),(prior>0).sum(1).min())
print('bank',plan['host'], 'gpu',plan['device'])
# The scratch is omitted for both variants. Live decode can also borrow
# this space on actual misses. Neither GPU exchanges nor fills are timed.
def faults(counts,decay):
    result=np.zeros(40,np.int64)
    order=np.argsort(-prior,axis=1,kind='stable')
    occupancy=np.argsort(order,axis=1)<counts[:,None]
    for ids in data:
        recent=np.zeros_like(prior)
        heat=np.minimum(3.,12.*prior)
        bank=occupancy.copy()
        for start in range(0,len(ids),3):
            rows=ids[start:start+3]
            freq=np.zeros_like(prior)
            np.add.at(freq,(np.arange(40)[None,:,None],rows),1.)
            active=freq>0
            need=(active & ~bank).sum(1)
            result+=need
            cost=np.where(bank & ~active,heat+2*(recent>0),np.inf)
            ranked=np.argsort(cost,axis=1,kind='stable')
            i,j=np.nonzero(np.arange(int(need.max()))[None,:]<need[:,None])
            bank[i,ranked[i,j]]=False
            bank|=active
            heat=heat*decay+freq
            recent=np.where(active,4,recent-1)
    return result

results={}
for key,counts in [('old',gpu+host),('prior',gpu+balance_host(plan,prior)['ram'])]:
    for decay in [1,.94,.8]:
        misses=faults(counts,decay)
        results[key+str(decay)]=dict(slots=counts.tolist(),misses=misses.tolist(),bytes=int(size@misses))
        print(key,decay,int(size@misses),misses.tolist())
    print(counts.tolist())
(out/'replay.json').write_text(json.dumps(results,indent=2)+'\n')
