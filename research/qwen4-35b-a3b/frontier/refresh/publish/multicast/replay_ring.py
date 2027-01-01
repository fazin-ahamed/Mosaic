"""Historical traffic estimate only. No GPU, latency or acceptance model."""
from pathlib import Path

def misses(rows, capacity, rotate, priority=False, bypass=False,width=3,*,retain=False):
    favor=set()
    recent={}
    bank=[None]*capacity
    expires=[0]*capacity
    pos=total=0
    for start in range(0,len(rows)-width+1,width):
        routes=sum(rows[start:start+width],[])
        requested=dict.fromkeys(routes)
        free=[i for j in range(capacity) if bank[(i:=(pos+j)%capacity)] not in requested]
        if priority:
            now=start//width+1
            if retain:
                if capacity>64 or bypass:raise ValueError('Retention requires 16..64 slots without bypass')
                protected={e for e in bank if recent.get(e,0)>=now}
                free.sort(key=lambda i:bank[i] not in protected)
                strong={e for e in requested if routes.count(e)>1 or recent.get(e,-10)>=now-2}
                requested=sorted(requested,key=lambda e:e not in strong)
                for e in requested:recent[e]=now+2*int(e in bank or routes.count(e)>1)
            elif capacity>64:
                free.sort(key=lambda i:expires[i]<now)
            else:free.sort(key=lambda i:bank[i] not in favor)
            if not retain:
                strong={i for i in requested if i in rows[start] or routes.count(i)>1}
                protected=favor
                favor=strong.union(i for i in requested if i in bank)
                if bypass:requested=sorted(requested,key=lambda i:i not in strong)
        for expert in requested:
            if expert in bank:
                if priority and capacity>64:expires[bank.index(expert)]=now+4
                continue
            total+=1
            if not free:continue
            if priority and (bypass or retain) and expert not in strong:
                if capacity>64:
                    if expires[free[-1]]>=now:continue
                elif bank[free[-1]] in protected:continue
            slot=free.pop()
            bank[slot]=expert
            if priority and capacity>64:expires[slot]=now+int(expert in strong)
            if rotate:pos=slot
    return total

def load_routes():
    traces=[[[] for _ in range(40)] for _ in range(3)]
    for line in Path(__file__).with_name('routes.tsv').read_text().splitlines():
        d,t,l,ids=line.split()
        d,t,l=int(d),int(t),int(l.removeprefix('ffn_moe_topk-'))
        ids=list(map(int,ids.split(',')))
        if not (0<=d<3 and 0<=l<40 and t==len(traces[d][l])<32 and
                len(ids)==len(set(ids))==8 and min(ids)>=0 and max(ids)<256):
            raise ValueError('Invalid bundled route trace')
        traces[d][l].append(ids)
    if any(len(rows)!=32 for doc in traces for rows in doc):
        raise ValueError('Incomplete bundled route trace')
    return traces

if __name__=='__main__':
    traces=load_routes()
    for layers,slots,rotate,expected in [(17,18,False,5250),(17,32,False,5118),
                                        (17,32,True,4342),(21,64,True,4248)]:
        counts=[sum(misses(rows,slots,rotate) for rows in doc[:layers]) for doc in traces]
        print(layers,slots,rotate,counts,sum(counts))
        assert sum(counts)==expected

    for slots in (32,33,48,64):
        for priority,bypass in ((False,False),(True,False),(True,True)):
            counts=[sum(misses(rows,slots,True,priority,bypass) for rows in doc[:17]) for doc in traces]
            print("17 layers",slots,"bypass" if bypass else "priority" if priority else "ring",counts,sum(counts))
