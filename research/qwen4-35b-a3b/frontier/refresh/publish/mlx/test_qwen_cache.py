"""Exercise Qwen4 recurrent, PLE, attention and index caches with random weights."""
from mlx_lm.models.qwen4_exp import Model,ModelArgs
from mlx_lm.generate import generate_step
import verified as v
from verified import mx
mx.set_default_device(mx.cpu)
mx.random.seed(27)
cfg=dict(hidden_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
    head_dim=32,vocab_size=64,rms_norm_eps=1e-6,rope_parameters=dict(rope_theta=10000),
    eos_token_id=63,num_experts=4,num_experts_per_tok=2,moe_intermediate_size=64,
    shared_expert_intermediate_size=64,linear_num_key_heads=1,linear_num_value_heads=2,
    linear_key_head_dim=32,linear_value_head_dim=32,linear_conv_kernel_dim=4,
    hc_count=2,hc_lowrank=4,indexer_n_heads=2,indexer_kv_heads=1,indexer_head_dim=32,
    indexer_budget=16,indexer_compress_ratio=4,ngram_size=3,heads_per_ngram=2,
    ngram_vocab_size_base=67,ple_embed_dim=64,ple_layer_ids=[0],full_attention_interval=2)
model=Model(ModelArgs('qwen4_moe',cfg))
model.eval()
prompt=list(range(21))
expected=[int(t) for t,_ in generate_step(mx.array(prompt),model,stream=mx.default_stream(mx.cpu),max_tokens=28,prefill_step_size=16)]
class Tok:eos_token_ids=set()
original_propose=v.propose
for good in range(4):
    def proposals(history,limit):
        start=len(history)-len(prompt)
        draft=expected[start:start+limit]
        if good<len(draft):draft[good]=(draft[good]+1)%64
        return draft
    v.propose=proposals
    tokens,stats=v.generate(model,Tok,prompt,28)
    assert tokens==expected,(good,tokens,expected)
    print(good,stats['accepted'],stats['replays'])
from hyperstream import CompactIndex,compact,KVCache
idx=model.model.layers[1].self_attn.indexer
ci=CompactIndex(idx)
a,b=KVCache(),KVCache()
for n in [1,2,3,4,5,1,1,8,16,32]+[16]*65:
    x=mx.random.normal((1,n,64))
    ref,got=idx(x,a),ci(x,b)
    assert a.offset==b.offset and b.keys.shape[1]==3
    assert mx.array_equal(a.values[:,0,3:a.offset:4],b.values[:,:a.offset//4]).item()
    if ref is not None:
        assert all(mx.array_equal(x,y).item() for x,y in zip(ref,got)),a.offset
compact(model)
for width in (4,8,16,32):
    for good in (0,1,width//2,width-1):
        tokens,stats=v.generate(model,Tok,prompt,28,width)
        assert tokens==expected,(width,good)
print('compact index and wide rollback passed',b.offset)
# Synthetic pre-existing cache tests addressing and top-512 selection at 128K.
idx.token_budget=2048
idx.block_topk=512
a,b=KVCache(),KVCache()
a.offset=b.offset=131040
a.keys=mx.random.normal((1,1,131072,32))
a.values=mx.random.normal((1,1,131072,32))
b.keys=mx.contiguous(a.keys[:,0,a.offset-3:a.offset])
b.values=mx.contiguous(a.values[:,0,3::4])
for n in (1,2,4,8,16,1):
    x=mx.random.normal((1,n,64))
    ref,got=idx(x,a),ci(x,b)
    assert all(mx.array_equal(u,z).item() for u,z in zip(ref,got)),a.offset
assert a.offset==b.offset==131072
print('128K synthetic index boundary passed')
v.propose=original_propose

# Cross compact pool growth on a partially filled quartet, then revisit a masked packet.
a,b=KVCache(),KVCache()
a.offset=b.offset=4095
a.keys=mx.random.normal((1,1,4352,32))
a.values=mx.random.normal((1,1,4352,32))
b.keys=mx.contiguous(a.keys[:,0,4092:4095])
b.values=mx.contiguous(a.values[:,0,3:4095:4])
for n in (1,3,4,2):
    x=mx.random.normal((1,n,64))
    ref,got=idx(x,a),ci(x,b)
    assert all(mx.array_equal(u,z).item() for u,z in zip(ref,got))
    assert mx.array_equal(a.values[:,0,3:a.offset:4],b.values[:,:b.offset//4]).item()
assert b.values.shape[1]==2048
