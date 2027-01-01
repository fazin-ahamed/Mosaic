"""Allocate original expert packets within the worker's enforced MemoryHigh."""
MIB = 1 << 20
SIZES = [206]*24 + [230]*8 + [262]*8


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


def file_allowance(mem, gpu_cap_mib, pressure):
    # Linux counts clean file cache as used. Only count a small fraction of
    # inactive pages, excluding even potentially mapped or dirty pages. This
    # changes the MemFree estimate only, never the supervisor's MemoryHigh.
    if gpu_cap_mib!=8192 or pressure>.1 or mem["MemFree"]<1536*MIB:
        return 0
    clean=mem.get("Inactive(file)",0)-sum(mem.get(k,0) for k in ("Mapped","Dirty","Writeback"))
    return min(2048*MIB,max(0,clean)//5)


def placement(base, window, high, overhead, free=None, gpu_free_mib=None, gpu_cap_mib=8192,
              cache_limit=None):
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
    if available < 768*MIB:
        raise ValueError("Less than 768 MiB available for the host expert cache")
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
    # Share one overflow region between layers. It can serve even a prefill
    # that needs all remaining packets together, regardless of eviction order.
    for fraction in range(256,-1,-1):
        host = [(256-n)*fraction//256 for n in slots]
        overflow = max((256-g-r)*s for g,r,s in zip(slots,host,size))
        total = sum(r*s for r,s in zip(host,size)) + overflow
        if total<=available:
            return dict(host=total,slots=slots,ram=host,overflow=overflow,window=window,
                        device=sum(g*s for g,s in zip(slots,size)))
    raise ValueError("No feasible cache")
