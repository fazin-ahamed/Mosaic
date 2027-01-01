"""Single-sequence, text-only Qwen4 prefill. Final logits and every verification row stay live."""
import mlx.core as mx
from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.layers.recurrent import create_ssm_mask
from mlx_lm.models.qwen4_exp import Model
from verified import ArraysCache, CacheList, KVCache, fork


def cache_only(model, ids, state):
    net = model.model
    h = net.embed_tokens(ids)
    mask = create_attention_mask(h, cache=state[net.first_attention][0])
    conv = create_ssm_mask(h, cache=state[net.first_linear])
    h = mx.tile(h,(1,1,net.hc))
    for layer,c in zip(net.layers[:-1],state[:-1],strict=True):
        h = layer(h,mask=mask,conv_mask=conv,cache=c,ids=ids)
    # The last block has no downstream state consumer after attention.
    layer,c = net.layers[-1],state[-1]
    if layer.ple is not None:
        h = h + layer.ple(h,ids,c,mask=conv)
    x,_ = layer.attn_hyper_connection(h)
    if layer.layer_type=="linear_attention":
        layer.linear_attn(x,conv,c)
    elif layer.layer_type=="full_attention":
        layer.self_attn(x,mask,c)
    else:
        raise ValueError("Unknown last block")


def snapshot(cache):
    # MLX indexed updates rebind the destination array. New array handles are
    # essential, even for the compact index's non-standard raw and pooled axes.
    def detach(c):
        if isinstance(c,CacheList):
            for child in c.caches:
                detach(child)
        elif type(c) is KVCache:
            c.keys, c.values = mx.array(c.keys), mx.array(c.values)
        elif type(c) is ArraysCache and c.left_padding is None and c.lengths is None:
            c.cache = [None if a is None else mx.array(a) for a in c.cache]
        else:
            raise ValueError("Unsupported prefix state")
    saved = [fork(c) for c in cache]
    for c in saved:
        detach(c)
    return saved


class Prefill:
    """One immutable loaded model and one optional exact, complete chunk boundary."""
    def __init__(self, *, live=True, prefix_rows=0, identity=None):
        if prefix_rows < 0 or (prefix_rows and (not isinstance(identity,str) or not identity)):
            raise ValueError("Prefix reuse requires the checkpoint and tokenizer identity")
        self.live, self.rows, self.identity = live, prefix_rows, identity
        self.saved = None

    def start(self, model, cache, history, step, drafter):
        if type(model) is not Model:
            raise ValueError("Pinned text target required")
        if drafter is not None and self.live:
            from dflash import Drafter, TAPS
            if isinstance(drafter,Drafter) and max(TAPS)>=len(model.model.layers)-1:
                raise ValueError("Final layer has a draft consumer")
        if self.rows and (drafter is not None or self.rows%step or self.rows>=len(history)):
            raise ValueError("Prefix requires complete serial chunks before the last token")
        if not self.rows:
            return cache,0
        tokens = tuple(history[:self.rows])
        key = (self.identity,step,self.live,tokens)
        if self.saved is not None:
            if self.owner is not model or self.key!=key:
                raise ValueError("Prefix identity mismatch")
            return snapshot(self.saved),self.rows
        self.owner, self.key = model,key
        return cache,0

    def chunk(self, model, chunk, cache, start):
        ids = mx.array([chunk],dtype=mx.int32)
        if self.live:
            cache_only(model,ids,cache)
        else:
            model(ids,cache=cache)
        if start+len(chunk)==self.rows:
            mx.eval([c.state for c in cache])
            self.saved = snapshot(cache)
