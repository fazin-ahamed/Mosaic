from verified import generate,ArraysCache,CacheList,KVCache,mx,choose_width,prefix_width
from dflash import best_prefix
class LongPrompt:
    eos_token_ids=set()
    def make_cache(self):
        self.kv=KVCache()
        return [CacheList(self.kv,KVCache())]
    def __call__(self,x,cache):
        k=x.reshape(1,1,-1,1)
        self.kv.update_and_fetch(k,k)
        return mx.ones((1,1,2))
    append_only_kv=True
    def reset(self,n):pass
    def commit(self):pass
    def repair(self):raise AssertionError
long=LongPrompt()
generate(long,long,list(range(4097)),1,8,drafter=long,prefill_step=32)
assert long.kv.keys.shape[2]==4352 and long.kv.step==256
assert long.kv.keys[0,0,:4097,0].tolist()==list(range(4097))
extra=mx.ones((1,1,256,1),mx.int32)
long.kv.update_and_fetch(extra,extra)
assert long.kv.offset==4353 and long.kv.keys.shape[2]==4353
prob=mx.array([[[.55,.45],[.55,.45]],[[.5,.5],[.01,.99]]])
picks,conf=best_prefix(prob)
assert picks.tolist()==[1,1] and mx.allclose(conf,mx.array([.45,.99])).item()
assert best_prefix(prob[:1])[0].tolist()==[0]
times={1:(2.,2),2:(3.,2),4:(4.,2)}
assert prefix_width([99,1,1],{},times,7)==2
assert prefix_width([99,99,99],{},times,7)==4
assert prefix_width([99,99,99],{(1,3):(0,50)},times,7)==1
assert prefix_width([1,1,1],{},times,16)==4
assert choose_width({},8)==1
assert choose_width({1:(2,.1,2),2:(3,.12,2),4:(4,.4,2)},4)==2
assert choose_width({1:(2,.1,2),2:(3,.12,2)},1)==1
assert choose_width({1:(2,.1,2),2:(1,.5,1)},8)==1
assert choose_width({1:(2,.1,2),2:(1,.11,1)},8)==4
assert choose_width({1:(31,1.55,31),2:(1,.5,1)},8)==2
class Toy:
    eos_token_ids={99}
    def make_cache(self):
        return [ArraysCache(4),CacheList(KVCache(),KVCache())]
    def __call__(self,x,cache):
        state,kv=cache
        i=state[0] or 0
        assert i==kv[0].offset==kv[1].offset
        n=x.shape[1]
        for layer in kv.caches:
            z=x.reshape(1,1,n,1)
            layer.update_and_fetch(z,z)
        state[0]=i+n
        ids=([1,2,3,4]*4+[1,2,3,7,1,2,3,8,99,1,1,1])[i:i+n]
        return (mx.array(ids)[None,:,None]==mx.arange(100)).astype(mx.float32)
t=Toy()
expected=[1,2,3,4]*4+[1,2,3,7,1,2,3,8,99]
for limit in (1,2,7,15,21,28):
    out,stats=generate(t,t,[0],limit)
    assert out==expected[:limit],out
assert stats['accepted']>0 and stats['replays']>0
print('Checked accepted, rejected, partial, EOS and truncated packets',stats)
from compare import score
rows=[dict(prompt=i,steps=400,seconds=2,sha256=str(i)) for i in range(1,7)]
assert score(rows,rows)['passed']
try:score([dict(rows[0],prompt_sha256='different'),*rows[1:]],rows)
except ValueError:pass
else:raise AssertionError('Unmatched prompts passed')
measured=[dict(r,prompt_tokens=64,prefill_tps=32,peak_GB=3,packets={4:100}) for r in rows]
summary=score(measured,measured)
assert summary['prefill_tps']==32 and summary['peak_mlx_GB']==3 and summary['ms_per_packet']==20
assert summary['committed_per_packet']==4 and summary['budget_ms_at_150']==4000/150
io=score([dict(r,decode_disk_bytes=200_000_000) for r in measured],measured)
assert io['process_MB_per_step']==.5 and io['process_MB_per_packet']==2
first=[]
generate(t,t,[0],4,on_first=lambda:first.append(1))
assert first==[1]
assert score(rows,rows)["passed150"] and not score([dict(rows[0],seconds=3),*rows[1:]],rows)["passed150"]
for change in (dict(seconds=2.01),dict(sha256='x'),dict(steps=100,seconds=.25)):
    assert not score([dict(rows[0],**change)]+rows[1:],rows)['passed']

out,stats=generate(t,t,[0],28,32,True)
assert out==expected and sum(stats['packets'].values())>0
class WrongDraft:
    def reset(self,n):self.calls=0
    def commit(self):pass
    def propose(self,anchor,limit):
        self.calls+=1
        assert limit>0
        return [98]*limit
wrong=WrongDraft()
out,stats=generate(t,t,[0],28,8,True,wrong)
assert out==expected and stats['serial']['scheduler']>=2
assert wrong.calls==sum(count for size,count in stats['packets'].items() if size>1)
class ScoredDraft(WrongDraft):
    confidence=[]
    def propose(self,anchor,limit):
        self.confidence=[1]*limit
        return super().propose(anchor,limit)
out,stats=generate(t,t,[0],28,8,True,ScoredDraft())
assert out==expected and sum(c[0] for c in stats['cycle_costs'].values())==len(out)-1
copy=ScoredDraft()
copy.copy_suffix=True
out,stats=generate(t,t,[0],28,4,False,copy)
assert out==expected and stats['copy_packets'] and stats['copy_accepted']
assert copy.calls+stats['copy_packets']==sum(n for k,n in stats['packets'].items() if k>1)
indexed=ScoredDraft()
indexed.continuation=True
out,stats=generate(t,t,[0],28,4,False,indexed)
assert out==expected and stats['continuation'] and stats['copy_packets'] and stats['copy_accepted']
assert indexed.calls+stats['copy_packets']==sum(n for k,n in stats['packets'].items() if k>1)
short=[dict(r,steps=120,seconds=.5) for r in rows]
assert not score(short,short)['passed']

half=[dict(r,seconds=4,token_ids=[1,2]) for r in rows]
assert score(half,half)['passed100'] and not score(half,half)['passed']
changed=score([dict(half[0],sha256='x',token_ids=[1,3])]+half[1:],half)
assert not changed['passed100'] and changed['first_difference']=={1:1}
