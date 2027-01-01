"""Live single-token continuation. No saved route, target token or doubt inputs."""
import ctypes as ct
import hashlib
import json
import os
import re
from pathlib import Path
import time

import numpy as np

import longsim
from promotions import locate,BANK

OUT=Path(os.environ['H2_OUTPUT_DIR'])
NATIVE_BYTES=np.repeat([843776,942080,1073152],[24,8,8])

def io_bytes():
    return int(dict(line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())['read_bytes'])

def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)

def check(trace,plan,counts,pinned=False,full_routes=False):
    """Compare decisions with the original offline rule on the actual final routes."""
    w,ids,stats,lev=trace
    reads=np.zeros(len(w),np.int64)
    for l,(m,total,s) in enumerate(plan):
        if pinned:
            # Infinite eviction cost on promoted IDs. The active set can
            # always fit into the remaining native slots, checked at install.
            m=np.where(s>1,np.inf,m)
        expected,r,_=longsim.decode(w[:,l].astype(float),ids[:,l],stats[:,0],0,len(w),
                                   m,total,s,longsim.bits(l),128,-1. if full_routes else .004)
        np.testing.assert_array_equal(lev[:,l],expected)
        reads+=r.astype(np.int64)*counts[l]
    np.testing.assert_array_equal(reads,stats[:,1])

def native_placement(levels,mass,frequency,*,pool=False,block_rows=0):
    if (frequency.shape!=levels.shape or not np.all(np.isfinite(frequency))
            or np.any((frequency<0)|(frequency>1))):
        raise ValueError('invalid expert frequencies')
    score=32*frequency.astype(np.float64)+np.minimum(.5,np.sqrt(mass))
    layout=levels.copy()
    # Pool native slots only at installation. Always reserve room
    # for every member of the next top-eight and leave promotions untouched.
    if pool and (levels.shape!=(40,256) or not np.isfinite(score).all()
                 or np.any((levels==1).sum(axis=1)<8)):
        raise ValueError('invalid layer budgets for pooled placement')
    groups=((0,24),(24,32),(32,40)) if pool else ((i,i+1) for i in range(len(levels)))
    if block_rows:
        if not pool or not 2<=block_rows<=4:
            raise ValueError('byte pooling requires a shared two to four row verifier')
        groups=((0,40),)
    for lo,hi in groups:
        rows=layout[lo:hi]
        slots=np.count_nonzero(rows==1)
        ranks=score[lo:hi].copy()
        if pool:
            for l,(row,values) in enumerate(zip(rows,ranks),lo):
                native=np.flatnonzero(row<2)
                order=native[np.lexsort((native,values[native]))[::-1]]
                if block_rows:
                    # A repeated ID is staged once per block. Estimate the
                    # number of distinct IDs still cold at each cut, then
                    # discount light layers where resident work hides PCIe.
                    p=frequency[l,order].astype(np.float64)
                    remaining=np.cumsum((1-(1-p)**block_rows)[::-1])[::-1]
                    values[order]*=np.maximum(0.,1-(1+remaining)*np.exp(-remaining))
                values[order[:8]]=np.inf
        native=np.flatnonzero(rows<2)
        order=np.lexsort((native,ranks.ravel()[native]))[::-1]
        if block_rows:
            budget=NATIVE_BYTES@(levels==1).sum(axis=1)
            used=NATIVE_BYTES[native[order]//256].cumsum()
            slots=np.searchsorted(used,budget,side='right')
        rows.flat[native]=0
        rows.flat[native[order[:slots]]]=1
    return layout,np.ascontiguousarray(np.minimum(4.,score))

def logit_digest(lib):
    address=ct.c_void_p()
    count=lib.live_logits(ct.byref(address))
    if count<=0 or not address.value: raise RuntimeError('missing logits')
    return hashlib.sha256((ct.c_float*count).from_address(address.value)).hexdigest()

def generate(lib,args,i,plan,levels,mass,first,decode):
    lib.live_full_routes(int(args.full_routes))
    lib.live_sampling(ct.c_float(args.dry))
    start=time.monotonic()
    start_bytes=io_bytes()
    block_rows=0
    if hasattr(lib,'live_pool_bytes'):
        if (args.placement_prior and args.pool_slots and args.window
                and getattr(args,'block_verify',False) and 1<=args.speculate<=3):
            block_rows=args.speculate+1
        lib.live_pool_bytes(int(bool(block_rows)))
    layout=levels
    if args.placement_prior:
        key=('long' if args.window else 'short')+'_'+args.answer_mode
        with np.load(args.placement_prior,allow_pickle=False) as priors:
            layout,scores=native_placement(levels,mass,priors[key],pool=args.pool_slots,block_rows=block_rows)
        lib.live_placement(ptr(layout),ptr(scores))
    elif getattr(args,'block_verify',False):
        # Plain chat has no task-specific prior. Freeze the prompt's own
        # physical slots, independently of the logical admission policy.
        layout=np.ascontiguousarray(levels,dtype=np.int32)
        scores=np.zeros(layout.shape,np.float64)
        lib.live_placement(ptr(layout),ptr(scores))
    pos=locate(levels)
    lib.live_install.restype=ct.c_int64
    size=lib.live_install(os.fsencode(BANK),ptr(levels),ptr(mass),ptr(pos))
    if size<0:
        limit=os.environ.get('H2_HOST_ENVELOPE_GIB','unknown')
        raise RuntimeError(f'Expert installation failed with a {limit} GiB host working limit. '
                           'See the budget45 diagnostic above. For lower RAM use run.sh TAG generate --router-only.')
    counts=NATIVE_BYTES
    expected=np.where(layout==1,counts[:,None],np.where(levels==2,330*4096,np.where(levels==3,432*4096,0)))
    assert 0<size==expected.sum()<=4608*(1<<20), (size,expected.sum())
    lib.live_mapped_bytes.restype=ct.c_int64
    mapped=lib.live_mapped_bytes()
    pinned=bool(lib.live_pinned_promotions())
    setup=time.monotonic()-start
    print('installed',i,size,setup)
    n=args.tokens-1
    ids=np.empty((n,40,8),np.int32)
    w=np.empty_like(ids,np.float32)
    lev=np.empty_like(ids,np.uint8)
    stats=np.empty((n,5),np.float64)
    gaps=np.empty(n)
    tokens=[first]
    digests=[logit_digest(lib)] if args.hash_logits else []
    ref=None
    if args.mode=='score':
        row=json.loads(args.reference.read_text().splitlines()[i])
        assert row['task']==i and row['depth']==0 and row['rep']==0 and len(row['ids'])>=n+1
        ref=row['ids'][:n+1]
    before=io_bytes()
    t0=t=time.monotonic()
    fence=None
    if getattr(args,'speculate',0):
        from speculative import speculate
        fence,spec_info=speculate(lib,args,tokens,ids,w,lev,stats,gaps,digests,decode,logit_digest)
        t=time.monotonic()
        if len(tokens)>1:
            # Include first dispatch, final rollback and device synchronization.
            gaps[len(tokens)-2]+=t-t0-gaps[:len(tokens)-1].sum()
    else:
        for j in range(n):
            if args.prompt is not None and lib.live_eog(tokens[-1]):
                break
            token=lib.live_step(tokens[-1] if ref is None else ref[j],int(args.verify),int(args.router_only),
                                ptr(ids[j]),ptr(w[j]),ptr(lev[j]),ptr(stats[j]))
            if token<0: raise RuntimeError(f'step {j}')
            tokens.append(token)
            if args.hash_logits: digests.append(logit_digest(lib))
            end=time.monotonic()
            gaps[j]=end-t
            t=end
            if args.answer_mode and '```' in decode(lib,tokens[-3:]):
                match=re.search(r'(?m)^```',decode(lib,tokens))
                if match:
                    fence=match.start()
                    break
    elapsed=t-t0
    n=len(tokens)-1
    ids,w,lev,stats,gaps=(a[:n] for a in (ids,w,lev,stats,gaps))
    output=tokens[:-1] if args.prompt is not None and lib.live_eog(tokens[-1]) else tokens
    content=decode(lib,output) if ref is None else None
    extra={'speculation':spec_info} if getattr(args,'speculate',0) else {}
    if digests:
        (OUT/f'logits{i}.txt').write_text('\n'.join(digests)+'\n')
    if args.answer_mode:
        raw=content
        content=raw[:fence].rstrip()
        # Count only fully visible decoded tokens. The first ID came from prefill.
        visible=len(output)
        while visible and not content.startswith(decode(lib,output[:visible])):
            visible-=1
        extra.update(answer_mode=args.answer_mode,raw=raw,visible_steps=max(0,visible-1),
                   stop='fence' if fence is not None else 'eog' if len(output)<len(tokens) else 'limit')
        if args.answer_mode=='python':
            import ast
            try:
                tree=ast.parse(content)
                if (extra['stop']=='limit' or len(tree.body)!=1
                        or not isinstance(tree.body[0],ast.FunctionDef)
                        or any(isinstance(x,(ast.Import,ast.ImportFrom)) for x in ast.walk(tree))):
                    extra['error']='expected a single complete function without imports'
            except (SyntaxError,ValueError,RecursionError):
                extra['error']='invalid Python syntax'
        else:
            from calculation import calculate
            try:
                if extra['stop']=='limit':
                    raise ValueError('incomplete calculation')
                extra['result']=calculate(content)
                content+='\n\nResult: '+extra['result']
            except ValueError as exc:
                extra['error']=str(exc)
        extra['answer_s']=time.monotonic()-t0
        extra['visible_tok_s']=extra['visible_steps']/extra['answer_s']
    if args.router_only:
        assert np.all(stats[:,0]==.35) and np.all(stats[:,4]==-1)
    result=dict(case=i,tokens=tokens,content=content,**extra,
                dry=args.dry,concise=args.concise,full_routes=args.full_routes,
                pinned_promotions=pinned,eog_positions=[j for j,x in enumerate(tokens) if lib.live_eog(x)],
                policy='router' if args.router_only else 'uncertainty',
                expert_bytes=size,mapped_weight_bytes=mapped,graph_replays=lib.live_graph_replays(),disk_read_bytes=io_bytes()-before,
                reuse=bool(lib.live_reused()),install_disk_bytes=before-start_bytes,
                serial_agree=sum(a==b for a,b in zip(tokens,ref)) if ref is not None else None,
                setup_s=setup,steps=n,decode_s=elapsed,verified=args.verify,
                decode_tok_s=None if (not n or args.verify or ref is not None) else n/elapsed,
                step_ms_p50_p95=(np.quantile(gaps,[.5,.95])*1000).tolist() if n else None,
                read_bytes=int(stats[:,1].sum()),admitted=int(stats[:,2].sum()),
                moved_bytes=int(stats[:,3].sum()),replays=0 if args.router_only else int((stats[:,1]>0).sum()),
                winner_changes=None if args.router_only else int((stats[:,4]!=tokens[1:]).sum()),
                level_hits=np.bincount(lev.ravel(),minlength=4).tolist())
    if hasattr(lib,'live_swap_bytes'):
        lib.live_swap_bytes.restype=ct.c_uint64
        result['swap_bytes']=lib.live_swap_bytes()
        result['placement_prior']=str(args.placement_prior) if args.placement_prior else None
        result['pooled_slots']=args.pool_slots
        result['pool_block_rows']=block_rows
        result['hashed_logits']=args.hash_logits
    np.savez(OUT/f'trace{i}.npz',weights=w,ids=ids,stats=stats,levels=lev,step_s=gaps)
    if args.full_routes and (not mapped or (lev==0).any()):
        raise RuntimeError('incomplete routed expert evaluation')
    check((w,ids,stats,lev),plan,counts,pinned,args.full_routes)
    print('generated',i,elapsed,'seconds',result['replays'],'replays',result['content'])
    if 'error' in extra:
        print(extra['error'])
    with (OUT/'outputs.jsonl').open('a') as f:
        print(json.dumps(result),file=f)
    return result
