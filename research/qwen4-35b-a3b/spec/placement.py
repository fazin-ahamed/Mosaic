"""Allocate original expert packets within the worker's enforced MemoryHigh."""
import os
from pathlib import Path
import time

MIB = 1 << 20
SIZES = [206]*24 + [230]*8 + [262]*8


def memory_pressure():
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        if line.startswith("full "):
            return float(line.split()[1].split("=")[1])
    return 100.


def swapout_bytes():
    with Path("/proc/vmstat").open() as f:
        for line in f:
            if line.startswith("pswpout "):
                return int(line.split()[1])*os.sysconf("SC_PAGE_SIZE")
    return 0


def available_bytes():
    with Path("/proc/meminfo").open() as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1])*1024
    raise RuntimeError("Missing MemAvailable")


def pressure_sampler(swap=swapout_bytes, psi=memory_pressure, available=available_bytes):
    # A burst of swapping can precede a rise in the kernel's ten-second
    # stall average. Track deltas per session, never the cumulative count.
    last,headroom=swap(),available()
    def sample():
        nonlocal last,headroom
        now,room=swap(),available()
        # Back off before a sudden desktop allocation reaches swap. A
        # steady dip below the admission reserve also warrants a pause.
        burst=now-last>=8*MIB or (room<12<<30 and headroom-room>=1<<30)
        last,headroom=now,room
        return max(.4 if burst or room<10<<30 else 0.,psi())
    return sample


def yield_to_desktop(sample, sleep=time.sleep):
    """Back off at committed boundaries before the supervisor's memory stops."""
    if sample()<.4:
        return 0.
    # The kernel updates avg10 every two seconds. Use a lower resume
    # threshold to avoid alternating read bursts and stalls. Keep each
    # pause bounded so a connected client can still cancel the request.
    for n in range(1,9):
        sleep(.5)
        if sample()<=.2:
            return n*.5
    return 4.


def balance_host(plan, prior):
    """Give scarce pinned slots to the layers with the hottest remaining experts."""
    from heapq import heappop, heappush
    from math import isfinite
    if len(prior)!=40 or any(len(row)!=256 or not all(isfinite(x) and x>=0 for x in row)
                             for row in prior):
        raise ValueError("Invalid expert probabilities")
    gpu=plan["slots"]
    size=[n*4096 for n in SIZES]
    # Keep the parallel mask and the original worst-case prefill scratch bound.
    # This also covers all-resident layers and the low-memory serial fallback.
    ram=[max(min(r,32),256-g-plan["overflow"]//s)
         for g,r,s in zip(gpu,plan["ram"],size,strict=True)]
    free=plan["host"]-plan["overflow"]-sum(r*s for r,s in zip(ram,size))
    ranks=[sorted(row,reverse=True) for row in prior]
    queue=[]
    def offer(i):
        rank=gpu[i]+ram[i]
        if rank<256:
            # One hit avoids reading exactly one slot's worth of bytes.
            heappush(queue,(-ranks[i][rank],rank,i))
    for i in range(40): offer(i)
    while queue:
        _,_,i=heappop(queue)
        if size[i]<=free:
            free-=size[i]
            ram[i]+=1
            offer(i)
    overflow=max((256-g-r)*s for g,r,s in zip(gpu,ram,size))
    return dict(plan,ram=ram,overflow=overflow,host=sum(r*s for r,s in zip(ram,size))+overflow)


def pinned_limit(free, overhead, limit=None):
    # Inactive file pages can help with mmap, but cannot be pinned without
    # first reclaiming them. Leave working space and desktop headroom in
    # immediately free pages before growing the 128K bank past its minimum.
    ceiling=max(768*MIB,free-overhead-1536*MIB)
    return ceiling if limit is None else min(ceiling,limit)


def short_cache_limit(free, limit=None):
    # An 8K launch can claim over 1.3 GiB before the first token even
    # with no expert pages pinned. Inactive files aren't free pin slots.
    # On a tight desktop allow a smaller bank, retaining the full spill.
    ceiling=max(512*MIB,free-1536*MIB)
    return ceiling if limit is None else min(limit,ceiling)


def file_allowance(mem, gpu_cap_mib, pressure):
    # Linux counts clean file cache as used. Only count a small fraction of
    # inactive pages, excluding even potentially mapped or dirty pages. This
    # changes the MemFree estimate only, never the supervisor's MemoryHigh.
    if gpu_cap_mib!=8192 or pressure>.1 or mem["MemFree"]<1536*MIB:
        return 0
    clean=mem.get("Inactive(file)",0)-sum(mem.get(k,0) for k in ("Mapped","Dirty","Writeback"))
    return min(2048*MIB,max(0,clean)//5)


def placement(base, window, high, overhead, free=None, gpu_free_mib=None, gpu_cap_mib=8192,
              cache_limit=None, prior=None):
    if window not in (8192,131072) or len(base)!=40:
        raise ValueError("Unsupported context or layer count")
    # A fixed upper bound prevented even an idle machine from ever loading
    # the whole bank at 128K. Keep the small profile's existing ceiling.
    available = high-overhead-1
    if gpu_cap_mib==6144:
        available = min(available,3200*MIB)
    # Mapped checkpoint pages also count toward MemoryHigh. Give up cache
    # slots before direct reclaim stalls a large prefill, down to the minimum.
    available = min(available, max(768*MIB,high-overhead-1-512*MIB))
    # MemAvailable includes reclaimable files. Avoid forcing desktop pages
    # into swap when CUDA pins the cache as the checkpoint is being streamed.
    if free is not None:
        available = min(available, max(768*MIB, (free//(256*MIB)-6)*256*MIB))
    if cache_limit is not None:
        available = min(available,cache_limit)
    minimum=512 if window==8192 and cache_limit is not None and cache_limit<768*MIB else 768
    if available < minimum*MIB:
        raise ValueError(f"Less than {minimum} MiB available for the host expert cache")
    # Budget 7,808 MiB for all device buffers. The larger KV cache takes
    # the space of 36 more packets per layer at 128K.
    slots = [n+(9 if window==8192 else -27) for n in base]
    if not all(8<=n<256 for n in slots):
        raise ValueError("Invalid device slots")
    size = [n*4096 for n in SIZES]
    # On the 8 GiB profile use the same 1920 MiB desktop reserve as Studio.
    # Under pressure the 6 GiB profile keeps its additional headroom.
    if gpu_cap_mib not in (6144,8192):
        raise ValueError("Unknown supervisor GPU envelope")
    total = min(7808,gpu_cap_mib-320)
    if gpu_free_mib is not None:
        total = min(total,gpu_free_mib-(3072 if gpu_cap_mib==6144 else 1920))
    if total<7808:
        extra = (7808-total)*MIB
        target = sum(n*s for n,s in zip(slots,size))-extra
        while sum(n*s for n,s in zip(slots,size))>target:
            if max(slots)==8:
                raise ValueError("Insufficient GPU space for minimum placement")
            slots = [max(8,n-1) for n in slots]
    # Beyond the 4 GiB profile, spend two thirds of additional host space
    # avoiding SSD misses. The remainder can replace lower-ranked GPU slots.
    transfer=0
    if prior is not None:
        transfer=min(512*MIB,max(0,available-1408*MIB)//3)
        available-=transfer
    # Share one overflow region between layers. It can serve even a prefill
    # that needs all remaining packets together, regardless of eviction order.
    for fraction in range(256,-1,-1):
        host = [(256-n)*fraction//256 for n in slots]
        overflow = max((256-g-r)*s for g,r,s in zip(slots,host,size))
        total = sum(r*s for r,s in zip(host,size)) + overflow
        if total<=available:
            plan=dict(host=total,slots=slots,ram=host,overflow=overflow,window=window,
                      device=sum(g*s for g,s in zip(slots,size)))
            if prior is None:
                return plan
            plan=balance_host(plan,prior)
            # Move a whole expert at a time. The resident set and maximum
            # spill size don't change. Keep the eight mandatory device slots.
            from heapq import heappush, heappop
            heap=[]
            ranks=[sorted(row,reverse=True) for row in prior]
            def offer(i):
                if slots[i]>8:
                    heappush(heap,(ranks[i][slots[i]-1],i))
            for i in range(40): offer(i)
            moved=0
            while heap and moved<transfer:
                _,i=heappop(heap)
                if moved+size[i]<=transfer:
                    slots[i]-=1
                    plan["ram"][i]+=1
                    moved+=size[i]
                    offer(i)
            return dict(plan,host=plan["host"]+moved,device=plan["device"]-moved,
                        moved_to_host=moved)
    raise ValueError("No feasible cache")
