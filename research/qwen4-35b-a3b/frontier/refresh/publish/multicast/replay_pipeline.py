"""Serial logical copies on a CUDA route trace. No Mac timing or speculative acceptance."""
from collections import Counter,OrderedDict
from pathlib import Path

trace=Path(__file__).with_name('routes.tsv').read_text().splitlines()
for doc in range(3):
    banks=[(OrderedDict(),OrderedDict(),Counter()) for _ in range(40)]
    requests=lru=weighted=0
    for line in trace:
        d,t,l,ids=line.split()
        if int(d)!=doc:continue
        clock=int(t)+1
        a,b,freq=banks[int(l.split('-')[-1])]
        ids=list(map(int,ids.split(',')))
        assert len(ids)==len(set(ids))==8
        if clock%32==0:
            for i in freq:freq[i]//=2
        freq.update(ids)
        for i in ids:
            requests+=1
            lru+=i not in a
            weighted+=i not in b
            for bank in (a,b):
                bank[i]=clock
                bank.move_to_end(i)
        while len(a)>32:a.popitem(last=False)
        while len(b)>32:
            del b[min((k for k in b if k not in ids),key=lambda k:b[k]+8*freq[k])]
    assert requests==10240
    print(doc,requests,lru,weighted)
