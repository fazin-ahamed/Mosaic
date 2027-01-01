"""Plan contiguous GPU placement for the pinned MSC GGUF. Units are MiB."""
import os
import subprocess
import sys

# Rounded up from the per-block GGUF byte ranges. Last 8 blocks cost more.
BLOCK = [239,279,239,242]+[239,239,239,242]*5+[263,263,263,266]*2+[295,295,295,298]*2


def kv_bytes(layer, profile):
    # 512 keys + 512 values, 256 index features. Q4_0 uses 18 bytes
    # per 32 values and Q8_0 uses 34. The routing index stays Q8.
    high = profile == 'q8' or (profile == 'edges' and layer in (3,39))
    return 8*34 + 32*(34 if high else 18)


def plan(free, ctx, draft, reserve, profile='q8'):
    # Output projection, optional MTP layer, transient allocations, desktop.
    # Budget the draft attention cache separately, even with compressed target KV.
    draft_cost = 300 + (ctx*1536+1048575)//1048576 if draft else 0
    available = free - reserve - 344 - draft_cost - 512
    if available < 0:
        raise ValueError("Insufficient free VRAM. Close applications or set DRAFT=0.")
    n = 0
    for i in reversed(range(40)):
        cell = kv_bytes(i,profile)
        cost = BLOCK[i] + ((ctx*cell+1048575)//1048576+4 if i%4 == 3 else 4)
        if cost > available:
            break
        available -= cost
        n += 1
    # llama.cpp counts the output and the next-token block in -ngl.
    return n+2


def budget(arch, free):
    # An upper planning bound only. Never count memory occupied by other apps.
    ceiling = int(os.getenv("VRAM_LIMIT",4096 if arch < 75 else free))
    if ceiling <= 0:
        raise ValueError("VRAM_LIMIT must be positive (MiB)")
    return min(free,ceiling)


def desktop_reserve(free):
    return 1024 if free < 6144 else 2048 if free < 10240 else 3072


def supervise(cmd):
    import signal
    import re
    oom = re.compile(rb"cuda.*(out of memory|failed to allocate|alloc.*fail)|failed to allocate.*cuda",re.I)
    index = cmd.index("-ngl")+1
    for attempt in range(3):
        ready = failed = False
        with subprocess.Popen(cmd,stderr=subprocess.PIPE) as proc:
            def stop(sig, frame):
                proc.send_signal(sig)
            old = {sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
            try:
                for line in proc.stderr:
                    sys.stderr.buffer.write(line)
                    sys.stderr.buffer.flush()
                    if not ready:
                        ready = b"listening on " in line or b"model loaded" in line
                        failed |= bool(oom.search(line))
                status = proc.wait()
            finally:
                for sig,handler in old.items():
                    signal.signal(sig,handler)
        n = int(cmd[index])
        if ready or not failed or not status or attempt==2 or n<=2 or "NGL" in os.environ:
            return status if status>=0 else 128-status
        cmd[index] = str(max(2,n-2))
        print(f"CUDA startup allocation failed. Retrying NGL={cmd[index]} at the same context.",flush=True)


def main():
    device = int(os.getenv('GPU','0'))
    if device < 0:
        raise ValueError("GPU must be a nonnegative device index")
    info = subprocess.check_output(['nvidia-smi','-i',str(device),
        '--query-gpu=compute_cap,memory.free','--format=csv,noheader,nounits'],text=True)
    cap, mem = info.strip().split(',')
    arch, free = int(cap.replace('.','')),int(mem)
    if arch < 61:
        raise ValueError("Minimum target is SM 6.1")
    actual = free
    free = budget(arch,free)
    small = free < 6144 or arch < 75
    desktop = os.getenv('MOSAIC_DESKTOP') == '1'
    ctx = int(os.getenv('CTX',(4096 if small else 8192) if desktop else 32768))
    draft = int(os.getenv('DRAFT',int(not desktop and not small and free >= 9000)))
    reserve = int(os.getenv('RESERVE',desktop_reserve(free) if desktop else (2048 if os.getenv('MOSAIC_LEAN')=='1' else 640 if small else 1024)))
    port = int(os.getenv('PORT',8080))
    if not (512<=ctx<=131072 and draft in (0,1) and reserve>=0 and 1<=port<=65535):
        raise ValueError("Check CTX, DRAFT, RESERVE and PORT")
    profile = os.getenv('KV','edges' if ctx>=131072 and not desktop else 'q8')
    if profile not in ('q8','edges','index'):
        raise ValueError("KV must be q8, edges or index")
    safe = plan(free,ctx,draft,reserve,profile)
    ngl = int(os.getenv('NGL',safe))
    if (small or desktop) and ngl>safe:
        raise ValueError(f"NGL exceeds current estimate. Use NGL={safe} or lower.")
    if not 2<=ngl<=42:
        raise ValueError("NGL must be 2..42")
    ub = 16 if small and ctx >= 65536 else 32 if small else 128
    if desktop:
        if draft or profile!='q8' or reserve < desktop_reserve(free):
            raise ValueError("Desktop mode needs DRAFT=0, KV=q8 and the default reserve or higher")
        ub=min(ub,32)
        host=sum(BLOCK[:42-ngl])
        host+=sum((ctx*kv_bytes(i,profile)+1048575)//1048576 for i in range(3,42-ngl,4))
        with open('/proc/meminfo') as f:
            available=next(int(line.split()[1])//1024 for line in f if line.startswith('MemAvailable:'))
        print(f"Desktop | ~{host} MiB CPU blocks and KV | {available} MiB available | idle unload 120s",file=sys.stderr)
        if available < host+6144:
            raise ValueError("Insufficient RAM for estimated CPU blocks, 2 GiB scratch and 4 GiB desktop headroom")
    if ctx >= 65536:
        rows = sum(kv_bytes(i,profile) for i in range(3,40,4))
        mib = ((rows+draft*1536)*ctx+1048575)//1048576
        print(f"KV row budget across CPU and GPU ~{mib} MiB excluding scratch. "
              f"{ngl-2}/40 target blocks planned on GPU. Long-context speed unmeasured.",file=sys.stderr)
    print(device,arch,free,ctx,draft,reserve,port,ngl,ub,actual,profile)


if __name__=='__main__':
    if sys.argv[1:2]==['--serve']:
        sys.exit(supervise(sys.argv[2:]))
    main()
