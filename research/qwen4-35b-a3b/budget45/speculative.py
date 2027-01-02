"""Greedy live DFlash2 proposals. The target alone authorizes output IDs."""
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'frontier/refresh/draft'
SHA='50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d'
V=248320
MASK=248077


def ptr(v):
    assert v.flags.c_contiguous
    return ct.c_void_p(v.ctypes.data)


def bf32(v):
    return (v.astype(np.uint32)<<16).view(np.float32)


def tensor_names():
    yield from [('fc.weight',(2048,10240)),('hidden_norm.weight',(2048,)),('norm.weight',(2048,)),
                ('candidate_selector.hidden_projection.weight',(256,2048))]
    for layer in range(5):
        for name,shape in [('input_layernorm.weight',(2048,)),('attention_conv.base_kernel',(2,2,2048)),
                ('attention_conv.kernel_projection.weight',(512,2048)),('self_attn.q_proj.weight',(2048,2048)),
                ('self_attn.k_proj.weight',(256,2048)),('self_attn.v_proj.weight',(256,2048)),
                ('self_attn.q_norm.weight',(128,)),('self_attn.k_norm.weight',(128,)),
                ('self_attn.o_proj.weight',(2048,2048)),('post_attention_layernorm.weight',(2048,)),
                ('mlp_conv.base_kernel',(2,2,2048)),('mlp_conv.kernel_projection.weight',(512,2048)),
                ('mlp.gate_proj.weight',(6144,2048)),('mlp.up_proj.weight',(6144,2048)),
                ('mlp.down_proj.weight',(2048,6144))]:
            yield 'layers.%d.%s'%(layer,name),shape
    for name in ('predecessor','successor'):
        yield 'candidate_selector.'+name+'_codebook',(V,256)


class Draft:
    def __init__(self,vocab,*,cache_anchors=False,map_predecessors=False,library=None):
        self.lib=ct.CDLL(str(library or HERE/os.environ['BUDGET45_BUILD']/'draft.so'))
        self.handle=ct.c_void_p()
        self.vocab=vocab
        self.files=[]
        self.features=np.empty((128,10240),np.float32)
        def table(name):
            parts=[]
            for suffix,cols,dtype in [('weight',1024,'u1'),('scales',32,'<u2'),('biases',32,'<u2')]:
                f=(ROOT/(name+'.'+suffix)).open('rb')
                self.files.append(f)
                parts.append(np.memmap(f,dtype,mode='r',shape=(V,cols)))
            return parts
        self.embedding=table('model.embed_tokens')
        head=table('lm_head')
        with (ROOT/'model.safetensors').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=SHA:
                raise ValueError('DFlash2 checkpoint digest mismatch')
            f.seek(0)
            n=int.from_bytes(f.read(8),'little')
            meta=json.loads(f.read(n))
            weights=[]
            for name,shape in tensor_names():
                desc=meta[name]
                if desc['dtype']!='BF16' or tuple(desc['shape'])!=shape:
                    raise ValueError(name)
                weights.append(np.memmap(f,'<u2',mode='r',offset=8+n+desc['data_offsets'][0],shape=shape))
            # A target anchor can be any ID. A successor comes only from
            # the searched draft prefix. Spend part of that saving on hot
            # input rows so a single new anchor needn't fault three files.
            # The CPU selector reads only one predecessor row per step.
            # Keep its mapping alive for the full lifetime of the native handle.
            pred=weights[-2] if map_predecessors else np.array(weights[-2])
            if map_predecessors:
                import mmap
                pred._mmap.madvise(mmap.MADV_RANDOM)
            self.books=[pred,np.array(weights[-1][:vocab])]
            addresses=[x.ctypes.data for x in weights[:-2]+self.books+head]
            self.check(self.lib.draft_open(ct.byref(self.handle),(ct.c_void_p*len(addresses))(*addresses),vocab))
            if hasattr(self.lib,'draft_margins'):
                self.lib.draft_margins.restype=ct.POINTER(ct.c_float)
                self.margins=self.lib.draft_margins(self.handle)
            del weights,head
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        # A target correction may be outside the draft vocabulary. On the
        # RAM-backed long path avoid three independent synchronous faults.
        self.hot=[np.array(x[:V if cache_anchors else 32768]) for x in self.embedding]
        for f in self.files: os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        self.mask=self.embed(MASK)
        self.reset()

    def embed(self,token):
        w,s,b=self.hot if token<len(self.hot[0]) else self.embedding
        words=w[token]
        q=np.stack((words&15,words>>4),axis=-1).reshape(32,64)
        return (q*bf32(s[token])[:,None]+bf32(b[token])[:,None]).reshape(-1)

    def reset(self):
        self.lib.draft_reset(self.handle)
        self.rows=0

    def close(self):
        if self.handle:
            self.lib.draft_close(self.handle)
            self.handle=None
        for f in self.files:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            f.close()

    @staticmethod
    def check(status):
        if status: raise RuntimeError(f'DFlash2 failure at line {status}')

    def capture(self,target,n,offset=0):
        if n<1 or offset<0 or n+offset>len(self.features):
            raise ValueError('invalid feature range')
        self.check(target.live_features(ptr(self.features[offset:]),n))

    def sync(self):
        self.check(self.lib.draft_sync())

    def ingest(self,n):
        self.check(self.lib.draft_ingest(self.handle,ptr(self.features),n))
        self.rows+=n

    def propose(self,token,count,debug=None):
        if not (0<=token<V and 1<=count<=7):
            raise ValueError('invalid draft request')
        if debug is not None and (debug.shape!=(count,2048) or debug.dtype!=np.float32):
            raise ValueError('invalid draft output buffer')
        emb=np.stack((self.embed(token),self.mask))
        out=np.empty(count,np.int32)
        self.check(self.lib.draft_propose(self.handle,ptr(emb),token,count,ptr(out),
                                          None if debug is None else ptr(debug)))
        return out.tolist()


def repeated_draft(tokens,k,minimum):
    """Offer a contiguous continuation of an earlier committed suffix only."""
    if not k or not minimum or len(tokens)<minimum+k: return []
    # Use only this turn. Never read reference traces or uncommitted rows.
    suffix=tokens[-minimum:]
    for end in range(len(tokens)-k, max(minimum-1,len(tokens)-2049), -1):
        if tokens[end-1]==tokens[-1] and tokens[end-minimum:end]==suffix:
            return tokens[end:end+k]
    return []

class VerificationWindow:
    """Back off on rejected suffixes only when they are expensive to fetch."""
    def __init__(self):
        self.waste=self.mib=0.
        self.blocks=0

    def observe(self,rows,kept,missed):
        # Use only completed blocks. A correction counts as a committed
        # target row. The fill counter covers the whole trial, not just hits.
        self.blocks+=1
        self.waste=.75*self.waste+.25*(rows-kept)/rows
        self.mib=.75*self.mib+.25*missed/(kept*(1<<20))

    def width(self,k):
        # Periodically try full width so a shift to easier text can recover.
        if self.blocks<4 or self.blocks%8==0 or self.mib<6:
            return k
        if self.waste>.53: return min(k,1)
        if self.waste>.35: return min(k,2)
        return k


def speculate(lib,args,tokens,ids,w,lev,stats,gaps,digests,decode,digest):
    """Consume the last target ID and commit only the matching prefix plus one target decision."""
    draft=args.draft
    batch=args.block_verify
    traffic=batch and args.speculate<=3 and getattr(args,'hash_logits',False) and hasattr(lib,'live_trial_mapped')
    if traffic:
        lib.live_trial_mapped.restype=ct.c_uint64
        before_mapped=lib.live_trial_mapped()
    margin=getattr(args,'draft_margin',0.)
    if margin and not hasattr(draft,'margins'):
        raise RuntimeError('rebuild the draft with margin support')
    start_pos=lib.live_position()
    start_rows=draft.rows
    info=dict(verifier='block' if batch else 'incremental',width=args.speculate,vocab=draft.vocab,
              context_rows=start_rows,cycles=0,proposed=0,accepted=0,corrections=0,bonus=0,
              target_rows=0,forwards=0,rollback_rows=0,replayed=0,refreshes=0,draft_s=0.,
              accepted_histogram=[0]*(args.speculate+1),draft_margin=margin,pruned=0)
    copy_min=getattr(args,'copy_min',0)
    if copy_min: info.update(copy_cycles=0,copy_accepted=0)
    spans=getattr(args,'continuation',None)
    if spans is not None:
        spans.observe(tokens)
        info.update(span_cycles=0,span_proposed=0,span_accepted=0)
    fence=None
    window=VerificationWindow() if batch and getattr(args,'adaptive_width',False) else None
    if window:
        fetched=lib.live_fetched()
        info["width_cuts"]=0
    last=time.monotonic()
    while len(tokens)<=len(ids) and not lib.live_eog(tokens[-1]) and fence is None:
        k=min(args.speculate,len(ids)-len(tokens))
        if batch:
            # The 64-pool index pads one sentinel ahead of the 256-cell KV
            # cache. Do not let a future row enlarge either reduction.
            first=start_pos+len(tokens)
            k=min(k,max(0,254-first%256))
        t=time.monotonic()
        offers=spans.lookup(k) if spans is not None else repeated_draft(tokens,k,copy_min)
        span_start=0 if offers and spans is not None else None
        copied=bool(offers)
        if copied: info['copy_cycles']=info.get('copy_cycles',0)+1
        elif k:
            if window:
                width=window.width(k)
                info["width_cuts"]+=k-width
                k=width
            offers=draft.propose(tokens[-1],k)
        if margin and not copied:
            # The target always decides the next token, even at a cut.
            # Keep at least one proposal to stay on the batched path.
            for i in range(k):
                if draft.margins[i]<margin:
                    keep=max(1,i)
                    # A confident neural prefix can disambiguate a short
                    # context match even when the raw suffix did not match.
                    tail=spans.lookup(k-keep,offers[:keep],minimum=5) if spans is not None else []
                    if tail: span_start=keep
                    offers=offers[:keep]+tail
                    info['pruned']+=k-len(offers)
                    k=len(offers)
                    break
        if batch:
            # The preceding row predicts an offered end token. A match
            # ends generation and a mismatch ends this trial, so no row
            # starting with that token (or beyond it) can be committed.
            for i,offer in enumerate(offers):
                if lib.live_eog(offer):
                    info['pruned']+=k-i
                    offers=offers[:i]
                    k=i
                    if span_start is not None and span_start>=k:
                        span_start=None
                    break
        info['draft_s']+=time.monotonic()-t
        info['cycles']+=1
        info['proposed']+=k
        if batch:
            inputs=np.array([tokens[-1],*offers],np.int32)
            predicted=np.empty_like(inputs)
            if lib.live_trial(ptr(inputs),k+1,ptr(predicted)):
                raise RuntimeError('failed target block')
            draft.capture(lib,k+1)
            info['target_rows']+=k+1
            info['forwards']+=1
        accepted=0
        for r in range(k+1):
            j=len(tokens)-1
            buffers=ptr(ids[j]),ptr(w[j]),ptr(lev[j]),ptr(stats[j])
            if batch:
                refresh=lib.live_keep(*buffers)
                if refresh<0: raise RuntimeError('failed target commit')
                token=int(predicted[r])
                info['refreshes']+=refresh
            else:
                refresh=0
                token=lib.live_step(tokens[-1],0,1,*buffers)
                if token<0: raise RuntimeError('failed target step')
                draft.capture(lib,1,r)
                info['target_rows']+=1
                info['forwards']+=1
            tokens.append(token)
            if args.hash_logits: digests.append(digest(lib))
            match=r<k and token==offers[r]
            if match: accepted+=1
            else: info['bonus' if r==k else 'corrections']+=1
            if args.answer_mode and '```' in decode(lib,tokens[-3:]):
                close=re.search(r'(?m)^```',decode(lib,tokens))
                if close: fence=close.start()
            now=time.monotonic()
            gaps[j]=now-last
            last=now
            if not match or refresh or fence is not None or lib.live_eog(token): break
        used=r+1
        info['accepted']+=accepted
        if copied: info['copy_accepted']=info.get('copy_accepted',0)+accepted
        if spans is not None:
            spans.observe(tokens[-used:])
            if span_start is not None:
                info['span_cycles']+=1
                info['span_proposed']+=k-span_start
                info['span_accepted']+=max(0,accepted-span_start)
        info['accepted_histogram'][accepted]+=1
        # Project a single contiguous prefix into draft KV. The correction
        # is the next anchor, so its own feature is not available yet.
        draft.ingest(used)
        if batch:
            replayed=lib.live_end_trial()
            if replayed<0: raise RuntimeError('failed target rollback')
            info['rollback_rows']+=k+1-used
            info['replayed']+=replayed
            info['forwards']+=int(replayed>0)
            info['target_rows']+=replayed
            if window:
                after=lib.live_fetched()
                window.observe(k+1,used,after-fetched)
                fetched=after
        steps=len(tokens)-1
        if draft.rows-start_rows!=steps or lib.live_position()-start_pos!=steps:
            raise RuntimeError('committed draft/target positions diverged')
        if getattr(args,'emit',None):
            args.emit(tokens[-used:])
    draft.sync()
    if traffic:
        info['multirow_mapped_bytes']=lib.live_trial_mapped()-before_mapped
    return fence,info
