"""Memory model for the pinned Unified GGUF and one CUDA stream."""
import os
import subprocess
import sys
from pathlib import Path

def plan(free_mib, host_mib, ctx, slots, fixed=None, *, spill=0, draft=True, extra=0):
    if not 0<=extra<=8 or (extra and (fixed!=24 or draft or spill)):
        raise ValueError('Extended cache requires 24 fixed layers, no spill and draft depth zero')
    if not 0<=spill<=8 or (spill and fixed!=24):
        raise ValueError('Extra host layers require RING_FIXED=24xSLOTS and MOSAIC_SPILL=1..8')
    if ctx not in (8192,16384,32768,65536,131072) or not 16<=slots<=128:
        raise ValueError('CTX must be 8192, 16384, 32768, 65536 or 131072. Use 16..128 slots for a fixed plan.')
    # Match runtime/context.py. Depth zero omits blk.40 (285 MiB) and
    # its Q4 KV. The target index and both boundary layers stay unchanged.
    blocks=11 if draft else 10
    kv=(ctx*(blocks*1280*18//32+2304)+1048575)//1048576
    # Pinned runtime/context.py calibration. Allow extra space for graph growth.
    base=10991+7*206-990-(0 if draft else 285)
    if fixed is not None and not 1<=fixed<=24:raise ValueError('Use 1..24 mapped layers')
    for layers in range(1,25) if fixed is None else (fixed,):
        # Layers 24..31 use IQ2_XS up/gate and IQ2_S down. Window spill
        # has no mirror. Serial extension keeps the same slots in every layer.
        cached=206*layers+230*extra
        mirror=(cached*slots+255)//256
        pinned=cached+230*spill
        gpu=base+kv-pinned+mirror
        if gpu+1536+384>free_mib:continue
        if pinned+2048+10240>host_mib:
            raise ValueError('Insufficient available RAM for pinned experts, runtime and desktop reserve')
        if not (0<mirror<pinned and gpu==base+kv-pinned+mirror):
            raise RuntimeError('Invalid residency plan')
        return layers,kv,mirror,gpu,pinned
    raise ValueError('Insufficient free VRAM. Try ring32, a shorter CTX or free GPU memory.')

def placement(free_mib,host_mib,ctx,profile,*,window=False,draft=True):
    if profile not in ('ring32','ring64','ring-auto','ring-priority'):raise ValueError('Unknown ring profile')
    slots=64 if profile=='ring64' else 32
    if window and profile=='ring-priority':
        # Preserve the default plan when possible. A 16-slot floor can admit
        # a tight 128K fit without consuming the desktop reserve.
        try:result=plan(free_mib,host_mib,ctx,slots,draft=draft)
        except ValueError:result=plan(free_mib,host_mib,ctx,16,draft=draft)
    else:result=plan(free_mib,host_mib,ctx,slots,draft=draft)
    if profile in ('ring-auto','ring-priority'):
        # Spend only the slack left after the minimum-host placement and both reserves.
        layers,_,mirror,gpu,_=result
        budget=free_mib-1536-384-gpu+mirror
        slots=min(64,budget*256//(206*layers))
        result=plan(free_mib,host_mib,ctx,slots,draft=draft)
        if result[0]!=layers:raise RuntimeError('Auto sizing changed host placement')
    return slots,result

def mapped_layers(n,costs):
    # Each row is one prompt and packet width. Never worsen any calibration row.
    mapped=set(range(n))
    while True:
        best=(0,)
        for old in sorted(mapped):
            for new in range(24):
                if new in mapped:continue
                gain=[row[old]-row[new] for row in costs]
                if min(gain)>=0 and sum(gain)>best[0]:best=sum(gain),old,new
        if not best[0]:return ''.join('1' if i in mapped else '0' for i in range(24))
        mapped.remove(best[1])
        mapped.add(best[2])

def route_placement(free,host,ctx,traces,bypass,expand,wide=False,*,window=False,retain=False,draft=True):
    from replay_ring import misses
    slots,base=placement(free,host,ctx,'ring-priority',window=window,draft=draft)
    choices={(False,base[0]):(slots,base)}
    if expand:
        # The largest affordable ring for each feasible host layer count.
        for cap in range(slots+1,129 if wide else 65):
            try:budget=plan(base[3]+1920,host,ctx,cap,draft=draft)
            except ValueError:break
            choices[cap>64,budget[0]]=cap,budget
    best=None
    extended=False
    for (large,n),(cap,budget) in choices.items():
        if large and not extended:
            # Freeze option 2 as the comparison for all larger candidates.
            baseline=best[0]
            extended=True
        costs=[[misses(rows,cap,True,True,bypass,width,retain=retain) for rows in doc[:24]]
               for doc in traces for width in (2,3,4)]
        mask=mapped_layers(n,costs)
        totals=[sum(value for value,bit in zip(row,mask) if bit=='1') for row in costs]
        if best is None or (sum(totals)<sum(best[0]) and all(x<=y for x,y in zip(totals,baseline))):
            if best is None:baseline=totals
            best=totals,cap,budget,mask
    return best[1:]

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('ring32','ring64','ring-auto','ring-priority'):sys.exit('Expected ring32, ring64, ring-auto or ring-priority')
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
    if len(rows)!=1:sys.exit('Ring profiles require one NVIDIA GPU')
    host=next(int(line.split()[1])//1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    try:
        ctx=int(os.getenv('CTX','131072'))
        draft=os.getenv('MOSAIC_DRAFT_DEPTH','2')!='0'
        window=os.getenv('MOSAIC_WINDOW')=='1'
        spill=int(os.getenv('MOSAIC_SPILL','0'))
        fixed=os.getenv('RING_FIXED') or ('24x16' if spill else None)
        ring_extra=int(os.getenv('MOSAIC_RING_EXTRA','0'))
        if ring_extra and (not fixed or window):raise ValueError('Extended cache requires RING_FIXED without Window')
        if spill and not window:raise ValueError('Extra host layers require Window')
        if window:
            group=int(os.getenv('MOSAIC_PROMPT_MAX','512'))
            if group not in (128,256,512,1024):raise ValueError('MOSAIC_PROMPT_MAX must be 128, 256, 512 or 1024')
            # Extra graph allowance plus one fused up/gate pair (132 MiB plus tables).
            rows[0]=str(int(rows[0])-group-(160 if os.getenv('MOSAIC_BULK','1')=='1' else 0))
            extra={'0':0,'1':76,'2':10}.get(os.getenv('MOSAIC_DOWN_AHEAD','2' if spill else '0'))
            if extra is None:raise ValueError('Invalid down staging mode')
            rows[0]=str(int(rows[0])-extra)
        route=os.getenv('ROUTE_PLACEMENT','2' if window and not fixed else '0')
        if route not in ('0','1','2','3'):raise ValueError('ROUTE_PLACEMENT must be 0, 1, 2 or 3')
        if route=='3' and os.getenv('HOST_PAIR')=='1':raise ValueError('ROUTE_PLACEMENT=3 requires HOST_PAIR off')
        if fixed is not None:
            if route!='0' or sys.argv[1]!='ring-priority' or os.getenv('HOST_PAIR')=='1':
                raise ValueError('RING_FIXED requires ring-priority with ROUTE_PLACEMENT=0 and HOST_PAIR off')
            n,slots=map(int,fixed.split('x'))
            budget=plan(int(rows[0]),host,ctx,slots,n,spill=spill,draft=draft,extra=ring_extra)
            mask='-'
        elif route=='0':
            slots,budget=placement(int(rows[0]),host,ctx,sys.argv[1],window=window,draft=draft)
            mask='-'
        else:
            if sys.argv[1]!='ring-priority':raise ValueError('ROUTE_PLACEMENT requires ring-priority')
            from replay_ring import load_routes
            slots,budget,mask=route_placement(int(rows[0]),host,ctx,load_routes(),
                                              os.getenv('BYPASS_COLD')=='1',route in ('2','3'),route=='3',window=window,
                                              retain=os.getenv('MOSAIC_RETAIN')=='1',draft=draft)
            print(f'Mapped layers 0..23 (1=host): {mask}',file=sys.stderr)
        layers,kv,mirror,gpu,pinned=budget
        if os.getenv('MOSAIC_RETAIN')=='1' and slots>64:raise ValueError('Retention supports up to 64 slots')
    except ValueError as error:sys.exit(str(error))
    print(f'Estimated MiB: GPU {gpu} including KV {kv} and mirror {mirror}, host expert payload {pinned}. '
          f'{layers+ring_extra} cached layers, {spill} extra host layers, {slots} slots, context {ctx}.',file=sys.stderr)
    print(ctx,layers,slots,mask)
