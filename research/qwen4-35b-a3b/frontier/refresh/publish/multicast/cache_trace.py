from pathlib import Path
from collections import OrderedDict
trace=Path(__file__).parent/'routes.tsv'
for cap in (4,32,64,96,128):
    layers=[OrderedDict() for _ in range(40)]
    hits=total=0
    for line in trace.read_text().splitlines():
        doc,t,l,ids=line.split()
        cache=layers[int(l.split('-')[-1])]
        ids=list(map(int,ids.split(',')))
        assert len(ids)==len(set(ids))==8
        for i in sorted(ids,key=lambda i:i not in cache):
            total+=1
            if i in cache:
                hits+=1
                cache.move_to_end(i)
            else:
                cache[i]=None
                if len(cache)>cap:cache.popitem(last=False)
    print(cap,total,hits,round(100*hits/total,2),round((total-hits)*1769472/96/1e6,2))
