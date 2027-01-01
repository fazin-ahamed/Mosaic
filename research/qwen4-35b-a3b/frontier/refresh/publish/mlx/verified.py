"""Experimental greedy suffix proposals with full target verification."""
from copy import copy
from time import perf_counter
from continuation import Continuation
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache,CacheList,KVCache

def fork(c,move_kv=False):
    if isinstance(c,CacheList):
        return CacheList(*(fork(child,move_kv) for child in c.caches))
    if isinstance(c,ArraysCache):
        out=copy(c)
        out.cache=c.cache.copy()
        return out
    if isinstance(c,KVCache):
        trial=copy(c)
        if move_kv:
            # Rejection repair needs only the old offset. Drop the extra array owners
            # before MLX schedules an append to a potentially multi-GB prefix.
            c.keys=c.values=None
        return trial
    raise TypeError(type(c))

def propose(history,limit,minimum=3):
    if not limit:return []
    for width in range(min(8,len(history)-1),minimum-1,-1):
        key=history[-width:]
        end=len(history)-(limit if minimum==8 else 1)
        for j in range(end,max(width-1,len(history)-2048),-1):
            if history[j-width:j]==key:
                return history[j:j+limit]
    return []

def choose_width(costs,maximum):
    # Select before drafting. Charge proposal, verification and repair to the
    # same packet. Measure a serial control and revisit stale widths periodically.
    arms=[w for w in (1,2,4,8,16,32) if w<=maximum]
    runs=sum(row[2] for row in costs.values())
    if costs.get(1,(0,0,0))[2]<2:return 1
    if runs%32==0:return arms[(runs//32)%len(arms)]
    serial=costs[1][1]/costs[1][0]
    feasible=[1]
    for w in arms[1:]:
        _,elapsed,trials=costs.get(w,(0,0,0))
        if not trials:return w
        # Don't force another expensive probe when even perfect acceptance
        # at that cost would lose. The periodic probe can reopen any width.
        if elapsed>=serial*trials*maximum:break
        if elapsed>=serial*trials*w:continue
        if trials<2:return w
        feasible.append(w)
    return max(feasible,key=lambda w:costs[w][0]/max(costs[w][1],1e-9))

def prefix_width(confidence,observations,times,cycle):
    # Condition on survival up to each position. Never label an unreachable suffix.
    size=len(confidence)+1
    if cycle%16==0 or times.get(size,(0,0))[1]<2:return size
    best,rate=size,0.
    survival=expected=1.
    for i in range(size):
        if i:
            q=confidence[i-1]
            wins,trials=observations.get((i,min(3,q//25)),(0,0))
            survival*=(wins+4*q/100)/(trials+4)
            expected+=survival
        seconds,runs=times.get(i+1,(0,0))
        if runs>=2 and seconds>0:
            value=expected*runs/seconds
            if value>rate:best,rate=i+1,value
    return best

def striped_prefill(model,cache,prompt,step,draft):
    """Pinned Qwen4, batch one, no padding. Each layer owns its causal cache."""
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask
    net=model.model
    taps={id(t):i for i,t in enumerate(draft.taps)}
    if not taps or not draft.defer or draft.stripe%step:raise ValueError('Invalid prompt stripe')
    for start in range(0,len(prompt),draft.stripe):
        stop=min(start+draft.stripe,len(prompt))
        chunks=[mx.array([prompt[j:min(j+step,stop)]],mx.int32) for j in range(start,stop,step)]
        states=[mx.tile(net.embed_tokens(ids),(1,1,net.hc)) for ids in chunks]
        features=[[] for _ in chunks]
        for layer,c in zip(net.layers,cache,strict=True):
            full=layer.layer_type=='full_attention'
            tap=layer.attn_hyper_connection
            for j,ids in enumerate(chunks):
                h=states[j]
                mask=create_attention_mask(h,cache=c[0]) if full else None
                conv=None if full else create_ssm_mask(h,cache=c)
                states[j]=layer(h,mask=mask,conv_mask=conv,cache=c,ids=ids)
                # Bound queued work while retaining one stripe of residuals.
                if j%4==3 or j+1==len(chunks):mx.eval(states[j],c.state)
                else:mx.async_eval(states[j],c.state)
                end=min(start+(j+1)*step,stop)
                if id(tap) in taps and end>draft.discard_before:
                    if len(features[j])!=taps[id(tap)]:raise ValueError('Wrong draft tap order')
                    features[j].append(tap.last[0])
                    if len(features[j])==len(taps):
                        draft.ingest(mx.concatenate(features[j],axis=-1),end)
                        features[j].clear()
                elif end<=draft.discard_before and tap is draft.taps[-1]:
                    draft.offset=end
        if draft.offset!=stop:raise ValueError('Incomplete prompt stripe')

def generate(model,tok,prompt,max_tokens=256,width=4,adaptive=False,drafter=None,*,prefill_step=16,on_first=None,
             prefill=None,observer=None):
    if prefill_step not in (8,16,32,64,128,256):raise ValueError('Invalid prefill step')
    if not prompt or max_tokens<1:raise ValueError('Missing prompt or token budget')
    if width not in (1,2,4,8,16,32):raise ValueError("Invalid packet width")
    history=list(prompt)
    cache=model.make_cache()
    if drafter is not None:drafter.reset(len(history))
    pages=getattr(drafter,'pages',None)
    if pages is not None:pages.reset(history)
    move_kv=getattr(drafter,'append_only_kv',False) and hasattr(drafter,'repair')
    # Reserve the known prefix once. Repeated concatenation copies every prior KV row.
    reserve=[c[0] for c in cache if move_kv and len(prompt)>=4096 and isinstance(c,CacheList)]
    for kv in reserve:
        kv.step=((len(prompt)+255)//256)*256
    serial=dict(no_match=0,scheduler=0,budget=0)
    draft_seconds=verify_seconds=repair_seconds=0
    def forward(ids,state):
        return model(mx.array([ids],dtype=mx.int32),cache=state)
    def greedy(logits):
        return mx.argmax(logits-mx.logsumexp(logits,axis=-1,keepdims=True),axis=-1)
    begin=perf_counter()
    spans=Continuation(history) if getattr(drafter,'continuation',False) else None
    stripe=getattr(drafter,'stripe',0)
    restored=0
    if prefill is not None:
        if stripe:raise ValueError("Custom prefill cannot use layer stripes")
        cache,restored=prefill.start(model,cache,history,prefill_step,drafter)
    if stripe:
        striped_prefill(model,cache,history[:-1],prefill_step,drafter)
    else:
        for j in range(restored,len(history)-1,prefill_step):
            chunk=history[j:min(j+prefill_step,len(history)-1)]
            if prefill is None:forward(chunk,cache)
            else:prefill.chunk(model,chunk,cache,j)
            mx.eval([c.state for c in cache])
            if drafter is not None:drafter.commit()
            if observer is not None:observer.progress(j+len(chunk))
    output=[int(greedy(forward(history[-1:],cache)[0,-1]).item())]
    for kv in reserve:
        kv.step=256
    if on_first:on_first()
    if observer is not None:observer.first(cache,output[0])
    start=perf_counter()
    if drafter is not None:drafter.commit()
    history+=output
    if spans is not None:spans.observe(output)
    if pages is not None:pages.observe(output)
    offered=accepted=replays=repairs=0
    costs={}
    packets={}
    priced=adaptive and getattr(drafter,'confidence',None) is not None
    observations,times={},{}
    trimmed=0
    copies=copy_hits=0
    copy_after=0
    reuse=spans is not None or getattr(drafter,'copy_suffix',False)
    while len(output)<max_tokens and output[-1] not in tok.eos_token_ids:
        tick=perf_counter()
        limit=min(width-1,max_tokens-len(output)-1)
        skipped=False
        requested=0
        copied=False
        if drafter is not None:
            if adaptive and limit:
                limit=choose_width(costs,limit+1)-1
                skipped=not limit
            # A full 8-token suffix match can skip the draft network. The target
            # still checks every position. Keep copy statistics out of DFlash calibration.
            draft=[]
            if reuse and limit and len(output)>=copy_after:
                draft=spans.lookup(limit) if spans is not None else propose(history,limit,8)
            copied=bool(draft) and len(draft)==limit
            if copied:copies+=1
            else:draft=drafter.propose(output[-1],limit) if limit else []
            if len(draft)>limit:raise ValueError("Oversize draft")
            draft_seconds+=perf_counter()-tick
            if priced and draft and not copied:
                if len(drafter.confidence)!=len(draft):raise ValueError('Missing draft scores')
                requested=len(draft)+1
                keep=prefix_width(drafter.confidence,observations,times,sum(packets.values()))-1
                trimmed+=len(draft)-keep
                draft=draft[:keep]
                if not draft:skipped=True
        else:
            draft=propose(history,limit)
        if not draft:
            serial['scheduler' if skipped else 'budget' if not limit else 'no_match']+=1
        if adaptive and draft and drafter is None:
            # Explore only feasible widths. Cost includes rejected-prefix replay.
            options=[m for m in (1,2,4,8,16,32) if m<=len(draft)+1]
            m=max(options,key=lambda m:(costs.get(m,(0,0,0))[2]<2,
                m if m not in costs else costs[m][0]/max(costs[m][1],1e-9)))
            draft=draft[:m-1]
            if not draft:serial["scheduler"]+=1
        size=len(draft)+1
        packets[size]=packets.get(size,0)+1
        offered+=len(draft)
        packet=output[-1:]+draft
        if observer is not None:observer.before(history,draft,limit)
        check_start=perf_counter()
        trial=[fork(c,move_kv) for c in cache] if draft else cache
        logits=forward(packet,trial)[0]
        choices=greedy(logits).tolist()
        verify_seconds+=perf_counter()-check_start
        n=0
        while n<len(draft) and draft[n]==choices[n] and choices[n] not in tok.eos_token_ids:
            n+=1
        accepted+=n
        if reuse and copied:
            copy_hits+=n
            if n<len(draft):copy_after=len(output)+n+9
        if n==len(draft):
            cache=trial
        elif choices[n] not in tok.eos_token_ids and hasattr(drafter,'repair'):
            repair_start=perf_counter()
            drafter.repair(cache,trial,packet[:n+1])
            repair_seconds+=perf_counter()-repair_start
            repairs+=1
        elif choices[n] not in tok.eos_token_ids:
            # Restore the committed boundary, including PLE and recurrent state.
            forward(packet[:n+1],cache)
            mx.eval([c.state for c in cache])
            replays+=1
        if observer is not None:observer.commit(draft,choices[:n+1])
        output.extend(choices[:n+1])
        history.extend(choices[:n+1])
        if spans is not None:spans.observe(choices[:n+1])
        if pages is not None:pages.observe(choices[:n+1])
        if drafter is not None and len(output)<max_tokens and output[-1] not in tok.eos_token_ids:
            drafter.commit()
        # Charge draft work to the arm that requested it, even if verification shrank to one.
        arm=requested or size
        count,elapsed,runs=costs.get(arm,(0,0,0))
        costs[arm]=(count+n+1,elapsed+perf_counter()-tick,runs+1)
        if priced and not copied:
            sec,r=times.get(size,(0,0))
            times[size]=(sec+perf_counter()-check_start,r+1)
            for j in range(min(n+1,len(draft))):
                key=(j+1,min(3,drafter.confidence[j]//25))
                hits,total=observations.get(key,(0,0))
                observations[key]=(hits+int(j<n),total+1)
    return output,dict(seconds=perf_counter()-start,prefill_tps=(len(prompt)-restored)/(start-begin),
                       **(pages.stats() if pages is not None else {}),
                       coreml_late_rows=getattr(drafter,'coreml_late_rows',0),
                       restored_rows=restored,prefill_stripe=stripe,
                       continuation=spans is not None,copy_packets=copies,copy_accepted=copy_hits,
                       coreml_draft_rows=getattr(drafter,'coreml_rows',0),
                       coreml_failures=getattr(drafter,'coreml_failures',0),
                       draft_vocab=getattr(drafter,'vocab',0),reduced_draft_rows=getattr(drafter,'reduced_rows',0),
                       peak_GB=mx.get_peak_memory()/1e9,serial=serial,verify_seconds=verify_seconds,repair_seconds=repair_seconds,draft_seconds=draft_seconds,packets=packets,cycle_costs=costs,offered=offered,accepted=accepted,trimmed=trimmed,replays=replays,repairs=repairs)
