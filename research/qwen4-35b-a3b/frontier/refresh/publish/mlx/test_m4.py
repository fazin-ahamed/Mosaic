"""MLX CPU tests on small real Qwen4 layers. No checkpoint download."""
import numpy as np
import mlx.nn as nn
from test_qwen_cache import Model, ModelArgs, Tok, cfg, compact, mx
from experts import Routed
from m4_placement import frequencies, plan, next_cache, repeat_score, calibration
from m4_cache import BlockRouted, lease, LIMIT, ledger
from m4_prefill import Prefill, cache_only
from verified import generate, CacheList, KVCache


def rejects(fn):
    try:
        fn()
    except (ValueError,MemoryError):
        return
    raise AssertionError("Invalid request passed")


raw = np.array([[[1,2]],[[1,0]],[[2,1]],[[1,1]]])
assert np.array_equal(frequencies(raw,2,3), [[.5,1,1]])
assert np.allclose(repeat_score([raw],2,3),[[0,1/3,1/3]])
rejects(lambda:frequencies(raw,3,3))
rejects(lambda:frequencies(-raw,2,3))
assert next_cache((0,1),np.array([1,2]),3,None)==(0,1,2)
assert next_cache((0,1),np.array([0,2]),1,np.array([1,0,0]))==(0,)
f = np.array([[[1,.5],[.1,.5]],[[.1,.5],[1,.5]]])
mask,info = plan(f,np.array([[5,2],[5,2]]),4,slots=1)
assert mask.tolist()==[[False,True],[False,True]] and info["bytes"]==4
assert not plan(f,1,0)[0].any()
assert plan(f,1,1,cold=[[0,0],[2,0]])[0][1,0]
rejects(lambda:plan(f,0,4))
rejects(lambda:plan(f,np.array([[1,-2],[3,4]]),4))
rejects(lambda:plan(f,2,-1))
assert lease(100,LIMIT-60,10)==50
rejects(lambda:lease(0,LIMIT,1))
for w in (1,4,8):
    assert calibration(w).shape==(2,40,256)


def bits(cache):
    def leaf(c):
        if isinstance(c,CacheList):
            return tuple(leaf(k) for k in c.caches)
        if isinstance(c,KVCache):
            return c.offset, data(c.keys),data(c.values)
        return tuple(data(v) for v in c.cache)
    def data(v):
        return None if v is None else (v.shape,str(v.dtype),np.asarray(v.view(mx.uint8)).tobytes())
    return tuple(leaf(c) for c in cache)


for layers in (2,3):
    mx.random.seed(49)
    config = dict(cfg,num_hidden_layers=layers,ple_layer_ids=[1] if layers==2 else [1,3],
                  num_experts=12,num_experts_per_tok=8)
    model = Model(ModelArgs("qwen4_moe",config))
    model.set_dtype(mx.bfloat16)
    model.eval()
    compact(model)
    stream = []
    for layer in model.model.layers:
        old = layer.mlp.switch_mlp
        nn.quantize(old,bits=4,group_size=64)
        arrays = {}
        for name in ("up_proj","gate_proj","down_proj"):
            p = getattr(old,name)
            arrays[name] = [np.asarray(p.weight),np.asarray(p.scales.view(mx.uint16)),
                            np.asarray(p.biases.view(mx.uint16))]
        layer.mlp.switch_mlp = Routed(old.activation,arrays)
        stream.append(layer.mlp.switch_mlp)
    a,b = model.make_cache(),model.make_cache()
    for start,n in ((0,16),(16,16),(32,5)):
        ids = mx.array([list(range(start,start+n))])
        mx.eval(model(ids,cache=a))
        cache_only(model,ids,b)
        mx.eval([c.state for c in b])
        assert bits(a)==bits(b)
    for k in (41,39,27):
        ids = mx.array([[k]])
        y,z = [model(ids,cache=c) for c in (a,b)]
        assert mx.array_equal(y.view(mx.uint16),z.view(mx.uint16)).item()
        assert bits(a)==bits(b)
    prompt = list(range(32))+[1,2,3,1,2,3,1,2,3]
    gold,_ = generate(model,Tok,prompt,24,1)
    engines = []
    for layer,e in zip(model.model.layers,stream,strict=True):
        engine = BlockRouted(e.activation,e._arrays,5,score=np.arange(12)/12)
        layer.mlp.switch_mlp = engine
        engines.append(engine)
    def enable():
        for e in engines:
            e.enabled=True
    pf = Prefill(prefix_rows=32,identity="random-q4/text")
    for i,suffix in enumerate([prompt[32:],[27,31,3],prompt[32:]]):
        tokens = prompt[:32]+suffix
        result,stats = generate(model,Tok,tokens,24,1,prefill=pf,on_first=enable)
        assert stats["restored_rows"]==(32 if i else 0)
        if not i:
            frozen = bits(pf.saved)
        assert bits(pf.saved)==frozen
        expected = gold if i!=1 else generate(model,Tok,tokens,24,1)[0]
        assert result==expected
    rejects(lambda:generate(model,Tok,[7]+prompt[1:],3,1,prefill=pf))
    rejects(lambda:generate(model,Tok,prompt,3,1,prefill_step=8,prefill=pf))
    pf.identity = "another"
    rejects(lambda:generate(model,Tok,prompt,3,1,prefill=pf))
    assert ledger(engines)["hits"]>0
    assert all(len(e._hot)<=5 for e in engines)
    print("cache state, logits and cold/warm output bytes passed",layers,"layers")

from m4_bench import Trial, run_request, clock
# A faulty proposer deliberately forces both partial acceptance and rollback.
class Draft:
    def reset(self,n):
        self.pos = 1
    def commit(self):
        pass
    def propose(self,anchor,limit):
        return [(anchor+1)%64]*limit

trial = Trial(model,len(prompt),4,"stock",0,0,True)
row = run_request(model,Tok,prompt,trial,23,Draft(),Prefill(),clock())
assert row["output_ids"]==gold and row["verifier"]["replays"]>0
assert row["committed_after_first"]==23 and row["fresh_rows"]==len(prompt)
assert [e["ns"] for e in row["events"]]==sorted(e["ns"] for e in row["events"])
assert all(e.get("shadow",{}).get("nodes",0)<=3 for e in row["events"])
trial.before([1,2,3,4,5,1,2,3],[7,8,9],3)
trial.commit([7,8,9],[4])
assert trial.events[-1]["shadow"]==dict(depth=0,id=4,nodes=3,edge_hit=True,lost_primary=False)
assert not row["qualified"]
print("Target-only commit ledger and CPU shadow passed")

from types import SimpleNamespace as NS
from m4_cache import install, MAX_LEASE
from m4_placement import age_score, recent_scores

table = age_score([raw],2,3)
assert table.shape==(2,1,3)
assert np.array_equal(recent_scores(raw[:2,0],np.array([[1,2,3],[4,5,6]])), [1,2,6])
# Reuse the same untouched virtual allocation at all 40 layers to check the
# installer and bounds only. No weight reads, no measurement of real residency.
planes = [np.empty((256,512,256),"u4"),np.empty((256,512,32),"u2"),np.empty((256,512,32),"u2")]
def target():
    a = {k:planes for k in ("up_proj","gate_proj","down_proj")}
    return NS(model=NS(layers=[NS(mlp=NS(switch_mlp=Routed(None,a))) for _ in range(40)]))

for policy in ("pooled","uniform","robust","layer_lru","last_touch","repeat","recent"):
    m = target()
    es,plan_info = install(m,4,MAX_LEASE,policy)
    assert len(es)==40 and sum(e.capacity*e.size_B for e in es)==plan_info["bytes"]<=MAX_LEASE
    assert all(l.mlp.switch_mlp is e for l,e in zip(m.model.layers,es,strict=True))
    if policy=="recent":
        assert es[0].score.shape==(4,256)
    if policy=="last_touch":
        e = es[0]
        e.enabled = True
        raw = np.array([[0,1,2,3,4,5,6,7],[9,10,11,12,3,4,5,1]])
        ids,_ = e._routes(raw)
        assert next_cache((),ids,e.capacity,e._priority)==tuple(raw[-1])
bad = target()
bad.model.layers.pop()
rejects(lambda:install(bad,4,MAX_LEASE,"recent"))
assert type(bad.model.layers[0].mlp.switch_mlp) is Routed
print("All cache policies installed within the fixed lease")
