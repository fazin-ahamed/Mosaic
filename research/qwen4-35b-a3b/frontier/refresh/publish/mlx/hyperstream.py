"""Single-sequence HyperStream kernels for the pinned Qwen4 MLX implementation."""
import math
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import KVCache

class CompactIndex(nn.Module):
    def __init__(self,index):
        super().__init__()
        self.index=index

    def __call__(self,x,cache=None):
        idx=self.index
        if cache is None:return idx(x)
        if type(cache)!=KVCache or x.shape[0]!=1:
            raise ValueError("Compact index requires a fresh unpadded single sequence")
        _,n,_=x.shape
        r,d=idx.compress_ratio,idx.head_dim
        qk=idx.index_qk_proj(x)
        q=qk[...,:-d].reshape(1,n,idx.n_heads,d)
        raw=qk[...,-d:]
        start=cache.offset
        end=start+n
        # Keep only r-1 raw keys. Only complete block endpoints enter top-k.
        prev=cache.keys if start else mx.zeros((1,r-1,d),raw.dtype)
        data=mx.concatenate([prev,raw],axis=1)
        object.__setattr__(self,"window",data)
        cache.keys=mx.contiguous(data[:,-(r-1):])
        cache.offset=end
        count=end//r
        if start==0:cache.values=mx.zeros((1,0,d),raw.dtype)
        if count>start//r:
            # Only full blocks survive. The pinned block RoPE scales offsets by r.
            first=r-1-start%r
            blocks=count-start//r
            complete=data[:,first:first+blocks*r].reshape(1,blocks,r,d)
            pooled=complete.astype(mx.float32).mean(axis=2).astype(raw.dtype)
            new=idx.block_rope(idx.k_layernorm(pooled),offset=start//r)
            if count>cache.values.shape[1]:
                step=1024 if count>1024 else 256
                cache.values=mx.pad(cache.values,[(0,0),(0,(-count)%step+count-cache.values.shape[1]),(0,0)])
            cache.values[:,start//r:count]=new
        if end<=idx.token_budget:return None
        pos=mx.arange(start,end)
        complete=(pos+1)//r
        q=idx.q_layernorm(q).transpose(0,2,1,3)
        q=idx.rope(q,offset=start).astype(mx.float32)
        scores=q@cache.values[:,None,:count].astype(mx.float32).swapaxes(-1,-2)
        scores=mx.maximum(scores,0).sum(axis=1)/math.sqrt(d)
        visible=start+1>=count*r
        if not visible:
            scores=mx.where(mx.arange(count)<complete[:,None],scores,-mx.inf)
        k=min(idx.block_topk,count)
        top=mx.argpartition(-scores,k-1,axis=-1)[...,:k]
        valid=mx.take_along_axis(scores,top,axis=-1)>-mx.inf
        ids=mx.concatenate([top,complete[None,:,None]],axis=-1)
        tokens=(ids[...,None]*r+mx.arange(r)).reshape(1,n,-1)
        valid=mx.repeat(mx.concatenate([valid,mx.ones((1,n,1),mx.bool_)],axis=-1),r,axis=-1)
        return mx.minimum(tokens,end-1),valid & (tokens<=pos[:,None])

def compact(model):
    for layer in model.model.layers:
        if hasattr(layer,'self_attn'):
            a=layer.self_attn
            if not isinstance(a.indexer,CompactIndex):a.indexer=CompactIndex(a.indexer)

class RecordInput(nn.Module):
    """Keep one packet's input so a rejected tail needs no expert replay."""
    def __init__(self,layer):
        super().__init__()
        self.layer=layer
    def __call__(self,x,*args,**kwargs):
        object.__setattr__(self,'packet',x)
        return self.layer(x,*args,**kwargs)

class PrefixProjection(nn.Module):
    """Reuse causal rows already evaluated by the verifier. Only one packet is retained."""
    def __init__(self,layer):
        super().__init__()
        self.layer=layer
        self.take=0

    def __call__(self,x):
        if self.take:
            if self.take>self.rows.shape[1]:raise ValueError('Missing verifier rows')
            return self.rows[:,:self.take]
        y=self.layer(x)
        object.__setattr__(self,'rows',y)
        return y

def enable_repair(model,*,reuse=False):
    for layer in model.model.layers:
        if reuse and layer.layer_type=='linear_attention':
            net=layer.linear_attn
            if isinstance(net,RecordInput):net=net.layer
            for name in ('in_proj_qkv','in_proj_a','in_proj_b','conv1d'):
                proj=getattr(net,name)
                if not isinstance(proj,PrefixProjection):setattr(net,name,PrefixProjection(proj))
            ple=layer.ple
            if isinstance(ple,RecordInput):ple=ple.layer
            if ple is not None and not isinstance(ple.conv1d,RecordInput):
                ple.conv1d=RecordInput(ple.conv1d)
        for name in ('linear_attn','ple'):
            block=getattr(layer,name,None)
            if block is not None and not isinstance(block,RecordInput):
                setattr(layer,name,RecordInput(block))

def repair(model,base,trial,prefix):
    """Single unpadded sequence. Only inputs up to the correction are consumed."""
    n=len(prefix)
    ids=mx.array([prefix],dtype=mx.int32)
    for i,layer in enumerate(model.model.layers):
        if layer.layer_type=='linear_attention':
            state=base[i]
            if state.lengths is not None or state.left_padding is not None:
                raise ValueError('Prefix repair requires an unpadded sequence')
            if layer.ple is not None:
                ple=layer.ple.layer
                if isinstance(ple.conv1d,RecordInput):
                    # Convolution input starts with the old history. Slot 3 holds IDs XOR EOS.
                    width=ple.short_conv_state_len
                    state[2]=mx.contiguous(ple.conv1d.packet[:,n:n+width])
                    hist=ple.ple_embedding.ngram_size-1
                    prev=state[3] if state[3] is not None else mx.zeros((1,hist),ids.dtype)
                    state[3]=mx.contiguous(mx.concatenate([prev,ids^ple.ple_embedding.eos_token_id],axis=1)[:,-hist:])
                else:ple(layer.ple.packet[:,:n],ids,state,mask=None)
            block=layer.linear_attn
            net=block.layer
            saved=(net.in_proj_qkv,net.in_proj_a,net.in_proj_b,net.conv1d) if isinstance(net.conv1d,PrefixProjection) else ()
            try:
                for proj in saved:proj.take=n
                net(block.packet[:,:n],None,state)
            finally:
                for proj in saved:proj.take=0
        else:
            if layer.ple is not None or not isinstance(layer.self_attn.indexer,CompactIndex):
                raise ValueError("Unsupported attention cache layout")
            kv,index=trial[i].caches
            end=base[i][0].offset+n
            assert end<=kv.offset==index.offset
            kv.offset=index.offset=end
            index.keys=mx.contiguous(layer.self_attn.indexer.window[:,n:n+index.keys.shape[1]])
            base[i]=trial[i]
    mx.eval([c.state for c in base])
