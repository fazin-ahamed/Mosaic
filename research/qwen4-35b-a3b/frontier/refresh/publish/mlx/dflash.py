"""MLX draft-only port of RadixArk Qwen4 DFlash2 (Apache-2.0)."""
import hashlib
from concurrent.futures import CancelledError
import mlx.core as mx
import mlx.nn as nn

REPO='RadixArk/Qwen4-35B-A3B-Dflash2'
REV='162f0a55c9d0649a91eaf7d4514df15f6c5c95c8'
SHA='50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'
TAPS=(20,24,28,32,36)
WINDOW=2048

def weights(path=None):
    if path is None:
        from huggingface_hub import hf_hub_download
        path=hf_hub_download(REPO,'model.safetensors',revision=REV)
    with open(path,'rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:raise ValueError('Draft hash mismatch')
    return mx.load(str(path))

class Tap(nn.Module):
    def __init__(self,mix):
        super().__init__()
        self.mix=mix
    def __call__(self,h):
        result=self.mix(h)
        object.__setattr__(self,'last',result[0])
        return result

def linear(x,w,name):
    return x@w[name+'.weight'].T

def norm(x,w,name):
    return mx.fast.rms_norm(x,w[name+'.weight'],1e-6)

def rope(x,start):
    return mx.fast.rope(x,128,traditional=False,base=10000000.,scale=1.,offset=start)

def conv(x,coeff):
    prev=mx.pad(x[:-1],[(1,0),(0,0)])
    return coeff[:,0]*x+coeff[:,1]*prev

def prepare(x,w,name):
    delta=linear(x,w,name+'.kernel_projection').reshape(-1,2,2,128,1)
    c=(w[name+'.base_kernel'].reshape(1,2,2,128,16)+delta).reshape(-1,2,2,2048)
    return conv(x,c[:,0]),c[:,1]

def with_trial(parts,trial,past):
    # The proposal already needs a contiguous KV. Retain its committed prefix as a view.
    excess=sum(pair[0].shape[2] for pair in parts)-past
    if excess<0:raise ValueError("Incomplete draft history")
    while excess and excess>=parts[0][0].shape[2]:
        excess-=parts.pop(0)[0].shape[2]
    if excess:
        parts[0]=tuple(a[:,:,excess:] for a in parts[0])
    joined=tuple(mx.concatenate([pair[i] for pair in parts]+[x],axis=2) for i,x in enumerate(trial))
    parts[:]=[tuple(a[:,:,:past] for a in joined)]
    return joined

def best_prefix(prob):
    # V(i,p) = max_t P(t|p) * (1 + V(i+1,t)). Only a matching prefix earns credit.
    path=[]
    future=0.
    for i in reversed(range(prob.shape[0])):
        value=prob[i]*(1+future)
        path.append(mx.argmax(value,axis=-1))
        future=mx.max(value,axis=-1)
    prev=mx.array(0,mx.int32)
    picks,confidence=[],[]
    for i,choices in enumerate(reversed(path)):
        pick=choices[prev]
        picks.append(pick)
        confidence.append(prob[i,prev,pick])
        prev=pick
    return mx.stack(picks),mx.stack(confidence)

def proposal_logits(head,h,rows):
    if not rows:return head(h)
    if not 16<=rows<head.weight.shape[0] or 'bias' in head:raise ValueError('Expected a bias-free proposal head')
    if isinstance(head,nn.QuantizedLinear):
        if head.mode!='affine':raise ValueError('Expected affine draft head')
        return mx.quantized_matmul(h,head.weight[:rows],head.scales[:rows],head.biases[:rows],
            transpose=True,group_size=head.group_size,bits=head.bits,mode=head.mode)
    if isinstance(head,nn.Linear):return h@head.weight[:rows].T
    raise TypeError('Unknown draft head')

class Drafter:
    vocab=0
    append_only_kv=True
    defer=False
    projector=None
    pages=None
    skip_late=False
    def __init__(self,target,w,*,defer=False,priced=False,lookahead=False):
        self.defer=defer
        self.confidence=[] if priced else None
        self.lookahead=lookahead
        self.target=target
        self.w=w
        self.layers=[{k.split('.',2)[2]:v for k,v in w.items() if k.startswith(f'layers.{i}.')} for i in range(5)]
        self.taps=[]
        for i in TAPS:
            layer=target.model.layers[i]
            if not isinstance(layer.attn_hyper_connection,Tap):
                layer.attn_hyper_connection=Tap(layer.attn_hyper_connection)
            self.taps.append(layer.attn_hyper_connection)
        self.reset()

    def reset(self,prompt_length=0):
        self.offset=0
        self.prompt_length=prompt_length
        self.discard_before=prompt_length-WINDOW
        self.kv=[[] for _ in self.layers]
        self.pending=[]
        self.queued=0
        self.offloads={}
        self.coreml_rows=0
        self.coreml_late_rows=0
        self.coreml_failures=0
        self.reduced_rows=0

    def kv_rows(self,x,w,start=None):
        k=linear(x,w,'self_attn.k_proj').reshape(1,-1,2,128).transpose(0,2,1,3)
        v=linear(x,w,'self_attn.v_proj').reshape(1,-1,2,128).transpose(0,2,1,3)
        return rope(norm(k,w,'self_attn.k_norm'),self.offset if start is None else start),v

    def repair(self,base,trial,prefix):
        from hyperstream import repair
        repair(self.target,base,trial,prefix)
        for tap in self.taps:
            object.__setattr__(tap,'last',tap.last[:,:len(prefix)])

    def commit(self):
        # Only called after a committed forward or accepted-prefix replay.
        end=self.offset+self.taps[0].last.shape[1]
        # Project full boundary chunks at their original absolute RoPE positions.
        if end<=self.discard_before:
            self.offset=end
            return
        x=mx.concatenate([tap.last[0] for tap in self.taps],axis=-1)
        self.ingest(x,end)

    def ingest(self,x,end):
        if end-self.offset!=x.shape[0]:raise ValueError('Discontinuous draft features')
        self.offset=end
        if self.defer:
            # Retain only the draft window. Batch prompt projections too, in _flush.
            mx.async_eval(x)
            self.pending.append(x)
            self.queued+=x.shape[0]
            # The stationary path keeps the target's original 16-row prefill.
            # Submit only complete, consecutive groups of committed prompt taps.
            if self.projector is not None and end<=self.prompt_length and end%64==0:
                chunk=x
                if x.shape[0]==16 and len(self.pending)>=4 and all(
                        t.shape[0]==16 for t in self.pending[-4:]):
                    chunk=mx.concatenate(self.pending[-4:],axis=0)
                if chunk.shape[0]==64:
                    try:
                        future=self.projector.submit(chunk.astype(mx.float16))
                        if future is not None:self.offloads[end-64]=future
                    except (RuntimeError, ValueError, OSError):
                        self.coreml_failures+=1
                        self.projector=None
            while self.queued-self.pending[0].shape[0]>=WINDOW:
                self.offloads.pop(end-self.queued,None)
                self.queued-=self.pending.pop(0).shape[0]
            return
        self._project(x,end-x.shape[0])

    def _project(self,x,start):
        job=self.offloads.pop(start,None)
        if job is not None and self.skip_late and not job.done():
            # Keep GPU verification off the Core ML worker's critical path.
            self.coreml_late_rows+=64
            job=None
        h=None
        if job is not None and x.shape[0]==64:
            try:
                projected=job.result()
                if projected.shape!=(64,self.w['fc.weight'].shape[0]):
                    raise ValueError('Unexpected draft projection shape')
                h=mx.array(projected).astype(x.dtype)
                self.coreml_rows+=64
            except (CancelledError,RuntimeError,ValueError,OSError):
                self.coreml_failures+=1
                self.projector=None
        if h is None:
            h=linear(x,self.w,'fc')
        h=norm(h,self.w,'hidden_norm')
        fresh=[self.kv_rows(h,w,start) for w in self.layers]
        # A deferred draft consumes these arrays in propose(), which already
        # synchronizes once for proposal IDs. Avoid a second wait per packet.
        if self.defer:mx.async_eval(fresh)
        else:mx.eval(fresh)
        for parts,pair in zip(self.kv,fresh):
            parts.append(pair)

    def _flush(self):
        if not self.pending:return
        # Project in bounded chunks, keeping absolute offsets across window rollover.
        start=self.offset-self.queued
        batch=[]
        n=0
        for x in self.pending:
            batch.append(x)
            n+=x.shape[0]
            if n>=64 or start+n in self.offloads:
                self._project(mx.concatenate(batch,axis=0),start)
                start+=n
                batch=[]
                n=0
        if batch:self._project(mx.concatenate(batch,axis=0) if len(batch)>1 else batch[0],start)
        self.pending.clear()
        self.queued=0

    def propose(self,anchor,limit):
        if not limit:return []
        self._flush()
        n=min(7,limit)
        x=self.target.model.embed_tokens(mx.array([anchor]+[248077]*n,mx.int32))
        past=min(WINDOW,self.offset)
        distance=past+mx.arange(n+1)[:,None]-mx.arange(past+n+1)
        mask=(distance>=0)&(distance<WINDOW)
        for w,parts in zip(self.layers,self.kv):
            z,c=prepare(norm(x,w,'input_layernorm'),w,'attention_conv')
            q=linear(z,w,'self_attn.q_proj').reshape(1,-1,16,128).transpose(0,2,1,3)
            q=rope(norm(q,w,'self_attn.q_norm'),self.offset)
            k,v=with_trial(parts,self.kv_rows(z,w),past)
            att=mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-.5,mask=mask)
            x=x+conv(linear(att.transpose(0,2,1,3).reshape(-1,2048),w,'self_attn.o_proj'),c)
            z,c=prepare(norm(x,w,'post_attention_layernorm'),w,'mlp_conv')
            a=nn.silu(linear(z,w,'mlp.gate_proj'))*linear(z,w,'mlp.up_proj')
            x=x+conv(linear(a,w,'mlp.down_proj'),c)
        h=norm(x[1:],self.w,'norm')
        # Restrict only proposals. High-ID anchors retain the full vocabulary.
        if self.pages is not None and n<=3:
            ids,unary=self.pages.candidates(h)
        else:
            rows=self.vocab if anchor<self.vocab else 0
            logits=proposal_logits(self.target.lm_head,h,rows)
            if rows:self.reduced_rows+=n
            ids=mx.argpartition(-logits,15,axis=-1)[:,:16]
            unary=mx.take_along_axis(logits,ids,axis=-1).astype(mx.float32)
        hidden=linear(h,self.w,'candidate_selector.hidden_projection')
        succ=self.w['candidate_selector.successor_codebook'][ids]
        pred=self.w['candidate_selector.predecessor_codebook']
        if self.lookahead and n>1:
            previous=mx.concatenate([mx.full((1,16),anchor,dtype=ids.dtype),ids[:-1]])
            edges=(pred[previous]*hidden[:,None,:]).astype(mx.float32)
            scores=unary[:,None,:]+edges@succ.astype(mx.float32).transpose(0,2,1)
            picks,confidence=best_prefix(mx.softmax(scores,axis=-1))
            tokens=mx.take_along_axis(ids,picks[:,None],axis=-1).reshape(-1)
            if self.confidence is None:return tokens.tolist()
            values=mx.concatenate([tokens.astype(mx.int32),(100*confidence).astype(mx.int32)]).tolist()
            self.confidence=values[n:]
            return values[:n]
        tokens=[mx.array(anchor,mx.int32)]
        confidence=[]
        for i in range(n):
            edge=(pred[tokens[-1]]*hidden[i]).astype(mx.float32)
            scores=unary[i]+succ[i].astype(mx.float32)@edge
            tokens.append(ids[i,mx.argmax(scores)])
            if self.confidence is not None:
                confidence.append((100*mx.max(mx.softmax(scores))).astype(mx.int32))
        # One readback for tokens and confidence. The verifier never samples these scores.
        values=mx.stack(tokens[1:]+confidence).tolist()
        if confidence:self.confidence=values[n:]
        return values[:n]
