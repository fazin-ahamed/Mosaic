"""Run before benchmarking on the pinned 3060 setup."""
from ring import plan,placement

for slots in (32,64):
    prev=0
    for ctx in (8192,16384,32768,65536,131072):
        n,kv,mirror,gpu,pinned=plan(11600,20000,ctx,slots)
        assert prev<=n<=24 and gpu+1920<=11600
        assert kv*131072==1278*ctx or 0<kv*131072-1278*ctx<131072
        assert pinned==206*n and mirror*256>=pinned*slots
        assert n==1 or gpu+1920+206-(206*slots//256)>11600
        prev=n
for inputs in [(9000,20000,131072,64),(11600,12000,131072,32),
               (11600,20000,4096,32),(11600,20000,8192,15),(12288,20000,8192,129)]:
    try:plan(*inputs)
    except ValueError:continue
    raise AssertionError(inputs)

assert plan(10600,20000,8192,48,20)==(20,80,773,8176,4120)
assert plan(10600,20000,131072,16,24)==(24,1278,309,8086,4944)
assert plan(10600,20000,131072,40,24,draft=False)==(24,1188,773,8175,4944)
assert plan(10600,20000,131072,41,24,draft=False)[3]>8192
assert plan(10600,20000,131072,40,24)[3]==8550
assert plan(10067,18612,131072,86,24,draft=False,extra=6)==(24,1188,2125,8147,6324)
for n,extra,draft,spill,free,host in [
    (23,1,False,0,11000,20000),(24,1,True,0,11000,20000),(24,1,False,1,11000,20000),
    (24,9,False,0,11000,20000),(24,-1,False,0,11000,20000),
    (24,6,False,0,10066,18612),(24,6,False,0,10067,18611)]:
    try:plan(free,host,131072,86,n,draft=draft,extra=extra,spill=spill)
    except ValueError:continue
    raise AssertionError('Invalid extended plan')
for ctx in (8192,16384,32768,65536,131072):
    serial=plan(11000,20000,ctx,32,24,draft=False)
    draft=plan(11000,20000,ctx,32,24)
    assert draft[3]-serial[3]==285+draft[1]-serial[1]
    assert serial[1]==(ctx*(10*720+2304)+1048575)//1048576
    slots,result=placement(11000,20000,ctx,'ring-auto',draft=False)
    assert result==plan(11000,20000,ctx,slots,draft=False)
    assert result[3]+1920<=11000
for free,host in ((10094,20000),(10600,17231)):
    try:plan(free,host,131072,40,24,draft=False)
    except ValueError:continue
    raise AssertionError('Serial placement consumed a reserve')
assert plan(8166,19072,131072,16,24,spill=8)==(24,1278,309,6246,6784)
for free,host,n,k in ((8165,19072,24,8),(8166,19071,24,8),(12000,20000,23,2),(12000,20000,24,9)):
    try:plan(free,host,131072,16,n,spill=k)
    except ValueError:continue
    raise AssertionError((free,host,n,k))
assert placement(10006,20000,131072,'ring-priority',window=True)==(16,(24,1278,309,8086,4944))
try:placement(10005,20000,131072,'ring-priority',window=True)
except ValueError:pass
else:raise AssertionError('Spent the graphics reserve')
for n in (0,1,25):
    try:plan(10600,20000,131072,16,n)
    except ValueError:continue
    raise AssertionError(n)

for free in range(10400,12289,17):
    for ctx in (8192,131072):
        slots,(n,kv,mirror,gpu,pinned)=placement(free,20000,ctx,'ring-auto')
        assert placement(free,20000,ctx,'ring-priority')==(slots,(n,kv,mirror,gpu,pinned))
        assert n==plan(free,20000,ctx,32)[0] and 32<=slots<=64
        assert gpu+1920<=free
        assert slots==64 or gpu-mirror+(206*n*(slots+1)+255)//256+1920>free

from ring import mapped_layers
from replay_ring import load_routes,misses
a=[9,2,1]+[10]*21
b=[7,2,3]+[10]*21
assert mapped_layers(2,[a,b])=='011'+'0'*21
assert mapped_layers(1,[a,[1,2,3]+[10]*21])=='1'+'0'*23
assert mapped_layers(24,[a,b])=='1'*24
for width in (2,3):
    assert misses([[i] for i in range(5)],32,True,True,width=width)==(4 if width==2 else 3)
assert len(load_routes())==3
seq=[list(range(k,k+8)) for k in (0,8,0,8,16,0,8)]
assert misses(seq,16,True,True,width=1,retain=True)==24

from ring import route_placement
traces=load_routes()
for free in (11000,11600,12288):
    cap,base,mask=route_placement(free,20000,131072,traces,False,False)
    larger,other,new=route_placement(free,20000,131072,traces,False,True)
    assert other[3]<=base[3] and other[4]+12288<=20000 and new.count('1')==other[0]
    assert larger>=cap
    wide,extra,selected=route_placement(free,20000,131072,traces,False,True,True)
    assert extra[3]<=base[3] and extra[4]+12288<=20000 and selected.count('1')==extra[0]
    assert larger<=wide<=128
    for doc in traces:
        for width in (2,3,4):
            def cost(c,m):
                return sum(misses(rows,c,True,True,False,width) for rows,bit in zip(doc,m) if bit=='1')
            assert cost(wide,selected)<=cost(larger,new)<=cost(cap,mask)
    assert route_placement(free,base[4]+12288,131072,traces,False,True)==(cap,base,mask)
