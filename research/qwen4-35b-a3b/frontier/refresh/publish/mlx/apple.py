"""HyperStream single-user greedy CLI. One generation per request."""
import json,os,sys,time
from dflash import Drafter,weights
from engine import Engine,mx
from experts import Routed
from hyperstream import compact,enable_repair
from verified import generate

def attach(model,*,m4=False):
    engines=[l.mlp.switch_mlp for l in model.model.layers if isinstance(getattr(l.mlp,'switch_mlp',None),Routed)]
    if len(engines)!=40:raise RuntimeError("HyperStream requires 40 streamed layers")
    stationary=m4 or os.getenv('MOSAIC_MLX')=='stationary'
    for e in engines:
        if isinstance(e,Engine) and not stationary:
            e.max_rows=8
            e.slots=True
    compact(model)
    window=os.getenv('MOSAIC_MLX') in ('window','direct')
    if window and os.getenv('MOSAIC_REPAIR_ROWS','0') not in ('0','1'):
        raise ValueError('Use MOSAIC_REPAIR_ROWS=0 or 1')
    enable_repair(model,reuse=window and os.getenv('MOSAIC_REPAIR_ROWS')=='1')
    pages=os.getenv('MOSAIC_DRAFT_PAGES','')
    if pages and pages not in ('mlx','metal'):raise ValueError('Use mlx or metal for draft pages')
    deferred=window or stationary or bool(pages) or os.getenv('MOSAIC_DEFER_DRAFT')=='1'
    ane=deferred and os.getenv("MOSAIC_DRAFT_ANE")=="1"
    draft=Drafter(model,weights(),defer=deferred,priced=window and os.getenv('MOSAIC_PREFIX_COST')=='1',
                  lookahead=window and os.getenv('MOSAIC_LOOKAHEAD')=='1')
    draft.copy_suffix=window and os.getenv('MOSAIC_COPY_SUFFIX')=='1'
    draft.continuation=os.getenv('MOSAIC_CONTINUATION')=='1'
    draft.vocab=int(os.getenv('MOSAIC_DRAFT_VOCAB','0'))
    if draft.vocab not in (0,65536,131072):raise ValueError('Use 0, 65536 or 131072 draft rows')
    if pages:
        if draft.vocab:raise ValueError('Choose either draft pages or a fixed draft vocabulary')
        from draft_pages import DraftPages
        draft.pages=DraftPages(model.lm_head,pages=='metal',compact_top=os.getenv('MOSAIC_DRAFT_TOP')=='1')
        draft.skip_late=True
    draft.stripe=int(os.getenv('MOSAIC_PREFILL_STRIPE','0'))
    if draft.stripe and (os.getenv('MOSAIC_MLX')!='direct' or draft.stripe not in (256,1024,2048,4096,8192)):
        raise ValueError('Layer-major prefill needs direct mode and 256/1024/2048/4096/8192 rows')
    if ane:
        import numpy as np
        from draft_ane import Projector
        from window import prompt_step
        if window and prompt_step()!=64:raise ValueError('Core ML draft projection requires direct mode with MOSAIC_PREFILL_STEP=64')
        try:
            draft.projector=Projector(np.asarray(draft.w['fc.weight'].astype(mx.float16)))
        except (ImportError,RuntimeError,ValueError,OSError) as exc:
            print(f"Core ML draft projection unavailable, using MLX ({exc})",file=sys.stderr)
    return draft

def answer(model,tok,ids,limit,drafter):
    begin=time.perf_counter()
    window=os.getenv('MOSAIC_MLX') in ('window','direct')
    step=8 if os.getenv("MOSAIC_DESKTOP")=="1" else 16
    if window:
        from window import prompt_step
        step=prompt_step()
    if drafter is None:
        from mlx_lm.generate import generate_step
        tokens=[]
        for t,_ in generate_step(mx.array(ids,dtype=mx.int32),model,max_tokens=limit,prefill_step_size=step):
            if not tokens:start=time.perf_counter()
            tokens.append(int(t))
            if t in tok.eos_token_ids or len(tokens)==limit:break
        stats=dict(seconds=time.perf_counter()-start,mode=os.getenv('MOSAIC_MLX','stock'))
    else:
        width=4 if getattr(drafter,'pages',None) is not None else 8
        tokens,stats=generate(model,tok,ids,limit,width,window,drafter,prefill_step=step)
        stats['mode']='target-verified'
    stats['decode_tps']=max(0,len(tokens)-1-int(tokens[-1] in tok.eos_token_ids))/max(stats['seconds'],1e-9)
    stats['total_seconds']=time.perf_counter()-begin
    return tokens,stats

def main():
    from mlx_rows import main as load, desktop_context
    limit=int(os.getenv('MAX_TOKENS','512'))
    if not 1<=limit<=8192:raise SystemExit('MAX_TOKENS must be 1..8192')
    desktop=os.getenv("MOSAIC_DESKTOP")=="1"
    window=os.getenv('MOSAIC_WINDOW')=='1'
    direct=os.getenv('MOSAIC_MLX')=='direct' and not desktop and not window
    stationary=os.getenv('MOSAIC_MLX')=='stationary' and not desktop and not window
    cap=desktop_context() if desktop or window or direct else 131072
    strict=desktop or os.getenv('HYPERSTREAM_EXPERIMENT')!='1' or os.getenv('HYPERSTREAM_STOCK')=='1'
    mode='direct' if direct else 'window' if window else 'stationary' if stationary else 'stock'
    if os.getenv('MOSAIC_COMBINED')=='1':
        if strict or mode!='stock' or os.getenv('MOSAIC_DRAFT_PAGES')!='metal':
            raise ValueError('Use mosaic.sh combined chat in a native Apple silicon terminal')
        mode='duplex'
    os.environ.update(EXPERT_LAYERS='40',MOSAIC_MLX=mode)
    if not window and not stationary:os.environ.setdefault('MOSAIC_SLOTS','64')
    os.environ.pop('Q8_ROWS',None)
    archive = None
    source = os.getenv("MOSAIC_SOURCE")
    if source:
        from pathlib import Path
        from relay import Relay
        budget = int(os.getenv("MOSAIC_CONTEXT_BUDGET", str(min(2048,cap-limit))))
        if not 1 <= budget <= cap-limit:
            raise SystemExit(f"Input budget plus output must fit {cap} tokens")
        ratio = int(os.environ["MOSAIC_INPUT_RATIO"]) if "MOSAIC_INPUT_RATIO" in os.environ else None
        if ratio is not None and ratio<2:
            raise SystemExit("MOSAIC_INPUT_RATIO must be at least 2")
        archive = Relay(Path(source).read_bytes().decode("utf-8"))
    model,tok,_=load(benchmark=True)
    def encode(text):
        return tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,
            add_generation_prompt=True,enable_thinking=False)
    draft=None if strict else attach(model)
    while True:
        try:q=input('You > ') if sys.stdin.isatty() else sys.stdin.read()
        except EOFError:break
        if not q.strip():break
        if archive is None:
            ids = encode(q)
        else:
            try:
                ids, offsets = archive.limited(q,encode,budget,ratio)
            except ValueError as exc:
                if not sys.stdin.isatty():
                    raise SystemExit(str(exc))
                print(str(exc),file=sys.stderr)
                continue
            print(json.dumps(dict(prompt_tokens=len(ids),spans=offsets)),file=sys.stderr)
        if len(ids)+limit>cap:raise SystemExit(f'Prompt plus output exceeds {cap} tokens')
        tokens,stats=answer(model,tok,ids,limit,draft)
        print(tok.decode(tokens,skip_special_tokens=True),flush=True)
        print(json.dumps(stats),file=sys.stderr,flush=True)
        if not sys.stdin.isatty():break

if __name__=='__main__':main()
