"""One supervised, greedy, native DFlash2 session. Shared by Studio and the audit."""
import argparse
import contextlib
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from template import render
from placement import (available_bytes, balance_host, compact_bank, file_allowance, memory_pressure, pinned_limit, release_file_cache,
                       placement, pressure_sampler, short_cache_limit, yield_to_desktop)
import session
from live import OUT, HERE, SHIP, F, layout, ptr, monitor, tokenize, cool
from speculative import Draft
sys.path.insert(0,str(F/"publish/mlx"))
from continuation import Continuation

ROOT = HERE.parents[2]
DATA = ROOT/"artifacts/goal_loop"
BUILD = DATA/"run-20270101-spec/build2"
DF = HERE/"build/df120"
WINDOW = 8192
CACHE_LIMIT = None
TELEMETRY = False
PREFETCH = None
PREDICTION_COUNTERS = ("issued","used","suggested_bytes","useful_bytes","missed_bytes",
                       "wait_ns","prompt_missed_bytes","prompt_wait_ns","hint_errors",
                       "prompt_issued","prompt_used","prompt_suggested_bytes","prompt_useful_bytes")
BUILD_HASH = "583f652200830c3eaf447628527e61a6f00f47aeac7a66da1d511c6876a6d1f1"
PAGED = "MOSAIC_PAGED" in os.environ
SHARED = os.getenv("MOSAIC_VERIFIER")=="2"
HISTORY_MIB = int(os.getenv("MOSAIC_VICTIM_MIB","0")) if SHARED else 0
COMBINED = os.getenv("MOSAIC_COMBINED","0")
CONTINUATION = SHARED and os.getenv("MOSAIC_CONTINUATION",COMBINED)=="1"
BALANCE = SHARED and os.getenv("MOSAIC_BALANCE_HOST",COMBINED)=="1"
DRAFT_TOP = SHARED and os.getenv("MOSAIC_DRAFT_TOP",COMBINED)=="1"
SHORTLIST = DATA/"run-20270101-overlap/overlap-top1/draft.so"
SHORTLIST_HASH = "04d4150090167e49fbb468adf1ad23e38ac2eef03b62a77df8de886a7a4edbd5"
PACKED_DRAFT = os.getenv("MOSAIC_PACKED_DRAFT")=="1"
AUTO_CACHE = os.getenv("MOSAIC_AUTO_CACHE")=="1"
AUTO_WIDTH = os.getenv("MOSAIC_AUTO_WIDTH")=="1"
PACKED_LIBRARY = DATA/"run-20270102-cache-lab/q8build/draft.so"
PACKED_HASH = "80d3cbe7af1056b5a81e20e17314e083e242c7096177ca949500dae793a555bd"
# Offers per block. The wide build verifies up to eight rows at once.
WIDE = SHARED and os.getenv("MOSAIC_WIDE")=="1"
WIDTH = int(os.getenv("MOSAIC_OFFERS","7")) if WIDE else 3
# Device memory to hand to experts on top of the standard plan.
# The packed drafter leaves 384 MiB of it free. Keep 64 of them unused at 6 GiB.
SPARE = os.getenv("MOSAIC_GPU_EXTRA_MIB")
# The same expert bytes, rewritten as one contiguous packet each. See repack.py.
PACKETS = os.getenv("MOSAIC_PACKETS") if SHARED else None
if WIDE and PACKETS is None:
    packets = DATA/"run-20270102-width/packets/experts.pkt"
    PACKETS = str(packets) if packets.is_file() and packets.with_suffix(".json").is_file() else None
PIPELINE = SHARED or os.getenv("MOSAIC_VERIFIER")=="1"
if PAGED:
    WINDOW = int(os.environ["MOSAIC_PAGED"])
    BUILD = DATA/"run-20270101-prefetch/build2"
    BUILD_HASH = "b235227f261e73c05f5050aef971c70f1955a8b2c63edad0aa2dbe0e01e3aca9"
    if SHARED:
        BUILD = DATA/"run-20270101-native/build2"
        BUILD_HASH = "f06eebd4fe72f35212a6c266ffa15f0135f75f476c9c533c203356d2be78166a"
        if os.getenv("MOSAIC_EXPERT_AIO")=="1":
            BUILD = DATA/"run-20270101-release/release-io1"
            BUILD_HASH = "abb3519c03dabf5922cbcd1a7858102c00946178e369ab331fc59791ca9733c7"
            elastic = DATA/"run-20270102-elastic/native4"
            if (AUTO_CACHE and os.getenv("MOSAIC_PREFETCH")!="1"
                    and (elastic/"build.json").is_file() and (elastic/"work/live.so").is_file()):
                BUILD = elastic
                BUILD_HASH = "760af37bed1d1d034df847a185bd1a5924711e5135c7e27d42eaed360b3b56cb"
        if HISTORY_MIB:
            BUILD = DATA/"run-20270101-release/release-io3"
            BUILD_HASH = "c958500174ab9c44d8f2093419bc5b24dc7d1a5e8467e57f478a152efd7d7de7"
    elif PIPELINE:
        BUILD = DATA/"run-20270101-verifier/build3"
        BUILD_HASH = "197ee3130cc23c8e6f740556e24abc43705650902a977dff9330fafbea5ae7d0"
    if WIDE:
        BUILD = DATA/"run-20270102-width/width-build21"
        BUILD_HASH = "b8596712f70b0e0fd812130d53e444370592a48094b341433a9408e452c6f38e"
    # Cache retention helps at the tested budget. Early reads are opt-in
    # because their extra I/O did not improve the matched five-prompt run.
    PREFETCH = os.getenv("MOSAIC_PREFETCH")=="1"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def identity(path):
    st = path.stat()
    return [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns]


def smi(kind,fields):
    return subprocess.check_output(["nvidia-smi","--query-"+kind+"="+fields,
                                    "--format=csv,noheader,nounits"],text=True)


def observe(stop,cap):
    try:
        with (OUT/"device.jsonl").open("x") as f:
            while not stop.is_set():
                rows=smi("compute-apps","pid,used_memory").splitlines()
                mib=sum(int(row.split(",")[1]) for row in rows if row.split(",")[0].strip()==str(os.getpid()))
                sample=[time.monotonic(),mib]
                if TELEMETRY:
                    sample.extend(int(v) for v in smi("gpu","utilization.gpu,utilization.memory").split(","))
                print(json.dumps(sample),file=f,flush=True)
                require(mib<=cap,"device budget exceeded")
                stop.wait(.12 if cap==4096 else .45)
    except Exception as exc:
        print("GPU monitor:",exc,flush=True)
        os._exit(4)


def draft_library():
    if PACKED_DRAFT:
        return PACKED_LIBRARY, PACKED_HASH
    if DRAFT_TOP:
        return SHORTLIST, SHORTLIST_HASH
    return None, None


def verify():
    raw=(BUILD/"build.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==BUILD_HASH,"Unexpected speculative build")
    plan=json.loads(raw)
    cap=int(float(os.environ["H2_GPU_ENVELOPE_GIB"])*1024)
    require(cap==8192 or (PAGED and cap==6144),"Unsupported worker GPU envelope")
    if os.getenv("MOSAIC_VRAM_MIB") is not None:
        requested=int(os.environ["MOSAIC_VRAM_MIB"])
        require(requested<=cap and SHARED and PACKED_DRAFT and (requested==6144 or (requested==4096 and WINDOW==8192)),
                "MOSAIC_VRAM_MIB takes 4096 (8K only) or 6144, with the packed shared verifier")
        cap=requested
    plan["gpu_cap_mib"]=cap
    library,library_hash=draft_library()
    if library:
        plan["hashes"]["draft.so"]=library_hash
    plan["packed_draft"]=PACKED_DRAFT
    for name,digest in plan["hashes"].items():
        path=(BUILD/"work" if name=="live.so" else DF)/name
        if library and name=="draft.so":
            path=library
        if PAGED and name=="libggml-cuda.so.1":
            gpu_build = DATA/"run-20270101-native/gpu1/work" if SHARED else "gpu2/work"
            path=(BUILD.parent/gpu_build if PIPELINE else DATA/"run-20270101-spec128/gpu/work")/name
            if WIDE: path=BUILD/"work"/name
        with path.open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==digest, "Changed runtime "+name)
    prior=json.loads((DATA/"run-20261231-ora/prior/profiles.json").read_bytes())
    files=[]
    for rec in prior["MSC-Unified"]["files"]:
        path=SHIP.parent/rec["file"]
        require(identity(path)==rec["verified"]["identity"],"Reverify both Unified files")
        files.append(path)
    for key,rec in prior["artifacts"].items():
        if "/draft/" in key or ROOT/key==session.PRIORS:
            path=ROOT/key
            require(identity(path)==rec["identity"],"Reverify "+path.name)
            files.append(path)
    require(len(files)==10 and files[0]==SHIP,"Checkpoint file list changed")
    return plan,files


def size_cache(plan):
    # File verification and drive cooldown can take long enough for the
    # desktop's free memory to change. Never grow past the admitted limit.
    high=int(float(os.environ["H2_HOST_ENVELOPE_GIB"])*(1<<30))
    cap=plan["gpu_cap_mib"]
    minimum=min(7808,cap-320)+1920 if PAGED else 10112
    gpu_free=int(smi("gpu","memory.free"))
    require(gpu_free>=minimum and smi("gpu","compute_cap").strip()=="8.6",
            f"DFlash2 needs a single sm_86 GPU with {minimum} MiB free")
    if PAGED:
        # Stale file cache is not free memory, and pinning pages on top of it
        # would squeeze the desktop. Drop the clean part first, and only as
        # much as a full bank and the reserves below can use.
        if SHARED and cap==8192 and memory_pressure()<=.1:
            room=min(high,max(0,(available_bytes()-(10<<30))*4//5))
            gained=release_file_cache(min(room,plan["overhead"]+(CACHE_LIMIT or 5632<<20))+(1792<<20))
            if gained: print("Released",gained>>20,"MiB of clean file cache",flush=True)
        mem={line.split(":")[0]:int(line.split()[1])*1024
             for line in Path("/proc/meminfo").read_text().splitlines() if line.endswith("kB")}
        high=min(high,(mem["MemAvailable"]-(10<<30))*4//5)
        free=mem["MemFree"]
        pressure=memory_pressure()
        extra=file_allowance(mem,cap,pressure)
        limit=pinned_limit(free,plan["overhead"],CACHE_LIMIT) if SHARED else CACHE_LIMIT
        reclaim=0
        if WINDOW==8192 and os.getenv("MOSAIC_STUDIO_SESSION")=="1":
            low_swap=mem.get("SwapFree",0)<2<<30
            if AUTO_CACHE and not low_swap and free>=2304<<20 and mem["MemAvailable"]>=15<<30:
                # Only the short worker can trade part of its file allowance
                # for pinned pages. Keep at least 1 GiB immediately free,
                # and the separate 10 GiB available-memory reserve.
                reclaim=min(512<<20,extra)
                limit=CACHE_LIMIT
            limit=short_cache_limit(free+reclaim,limit,low_swap=low_swap)
        if WIDE:
            # Below 11 GiB available the worker gives up a large part of its
            # bank for good (pressure_sampler). Start a little smaller instead,
            # so that an ordinary dip in the desktop's memory does not do that.
            room=max(768<<20,mem["MemAvailable"]-plan["overhead"]-(12<<30))
            limit=room if limit is None else min(limit,room)
        prior=session.residency_prior() if AUTO_CACHE and pressure<=.1 else None
        spare=int(SPARE) if SPARE else 0 if not (WIDE and PACKED_DRAFT) else 384 if cap==8192 else 320
        plan.update(placement(plan["base"],WINDOW,high,plan["overhead"],free+extra,gpu_free,cap,limit,prior,spare),
                    adaptive_cache=prior is not None,adaptive_width=AUTO_WIDTH,cache_reclaim=reclaim,
                    pinned_limit=limit,continuation=CONTINUATION,
                    expert_prefetch=bool(PREFETCH),parallel_verification=PIPELINE,
                    direct_index=PIPELINE and os.getenv("MOSAIC_DIRECT_INDEX")=="1",
                    free_before=free,file_allowance=extra,gpu_free_mib=gpu_free,host_limit=high)
        plan["balance_host"]=BALANCE
        if BALANCE and prior is None:
            plan.update(balance_host(plan,session.residency_prior()))
        if AUTO_CACHE:
            print("Mosaic expert cache · GPU",plan["device"]>>20,"MiB · RAM",plan["host"]>>20,
                  "MiB · moved to RAM",plan.get("moved_to_host",0)>>20,"MiB",flush=True)
        plan["resident"]=all(g+r==256 for g,r in zip(plan["slots"],plan["ram"]))
        if HISTORY_MIB:
            require(0<HISTORY_MIB<=1024 and not PREFETCH,"Use 1-1024 MiB without prediction")
            spare=min(high-(512<<20),free-(1536<<20))-plan["host"]-plan["overhead"]
            plan["history"]=0 if pressure>.1 or plan["resident"] else max(0,min(HISTORY_MIB<<20,spare))
        (OUT/"storage.json").write_text(json.dumps(plan,indent=2)+"\n")
    need=plan["host"]+plan["overhead"]+plan.get("history",0)
    print("DFlash2 host budget", high, "required above", need)
    require(high>need,"DFlash2 needs more available RAM before launch")


@contextlib.contextmanager
def opened(use_draft,archive=False):
    plan,paths=verify()
    if archive:
        require(WINDOW==session.CTX, "Archive requires 128K")
        paths.append(session.STATE)
    with contextlib.ExitStack() as stack:
        files=[stack.enter_context(p.open("rb")) for p in paths]
        stop=threading.Event()
        watchers=[threading.Thread(target=fn,args=args,daemon=True)
                  for fn,args in [(monitor,(stop,files)),(observe,(stop,plan["gpu_cap_mib"]))]]
        for w in watchers:
            w.start()
            stack.callback(w.join)
        stack.callback(stop.set)
        pressure=pressure_sampler() if PAGED and os.getenv("MOSAIC_STUDIO_SESSION")=="1" else None
        def pace_reads(trigger=80000,target=79000):
            cool(trigger,target,maintain=pressure)
            if pressure and (paused:=yield_to_desktop(pressure)):
                print("Memory pressure pause (s)",paused,flush=True)

        # The 4 GiB worker streams more of the bank during the first
        # request. Allow another degree of headroom before a cold start.
        if plan["gpu_cap_mib"]==4096:
            pace_reads(79000,79000)
        else:
            pace_reads()
        size_cache(plan)
        lib=ct.CDLL(str(BUILD/"work/live.so"))
        if PREFETCH is not None:
            require(lib.live_prefetch_mode(int(PREFETCH))==0,"prefetch mode rejected")
        lib.live_swap_bytes.restype=ct.c_uint64
        lib.live_mapped_bytes.restype=ct.c_int64
        active,spill=plan["host"],plan.get("overflow")
        running=None
        def shed(trigger):
            nonlocal active,spill
            if active!=plan["host"]:
                return
            changed=lib.live_trim_cache()
            require(changed in (0,1),"Failed to release expert cache")
            if changed:
                remaining=lib.live_mapped_bytes()
                expected,spill=compact_bank(plan)
                require(remaining==expected and 0<remaining<active,"Invalid compacted cache")
                event=dict(before=active,after=remaining,released=active-remaining,trigger=trigger)
                (OUT/"trim.json").write_text(json.dumps(dict(event,overflow=spill))+"\n")
                print("Released",event["released"]>>20,"MiB of pinned experts,",trigger,flush=True)
                active=remaining
                # The smaller bank only leaves room to overlap four rows.
                if running: running.speculate=min(running.speculate,3)
        elastic=hasattr(lib,"live_trim_cache") and AUTO_CACHE and not PREFETCH and not HISTORY_MIB
        if pressure and elastic:
            pressure=pressure_sampler(shed=shed)
        if PAGED:
            lib.live_fetched.restype=lib.live_misses.restype=ct.c_uint64
            if hasattr(lib,"live_borrowed"):
                lib.live_borrowed.restype=ct.c_uint64
            gpu=np.array(plan["slots"],np.int32)
            ram=np.array(plan["ram"],np.int32)
            require(lib.live_storage(ptr(gpu),ptr(ram),ct.c_size_t(plan["host"]),
                                     ct.c_size_t(plan["overhead"]))==0,"expert cache setup")
            if HISTORY_MIB:
                lib.live_history_bytes.restype=ct.c_uint64
                require(lib.live_history(ct.c_size_t(plan["history"]))==0,"expert history setup")
        if WIDE and os.getenv("MOSAIC_PROMOTE","1")=="1":
            lib.live_promote(1)
        if PACKETS:
            record=json.loads(Path(PACKETS).with_suffix(".json").read_text())
            require(identity(Path(PACKETS))==record["identity"] and len(record["starts"])==40,"Repack the expert packets")
            starts=np.array(record["starts"],np.int64)
            require(lib.live_packets(os.fsencode(PACKETS),ptr(starts))==0,"expert packets rejected")
        if archive:
            lib.live_shared_archive()
        require(lib.live_spec_init(WIDTH)==0,"recurrent verifier setup")
        lib.live_full_routes(1)
        lib.live_sampling(ct.c_float(0))
        off=layout()
        require(lib.live_open(os.fsencode(SHIP),ptr(off),WINDOW)==0,"load target")
        stack.callback(lib.live_close)
        if pressure and use_draft:
            pace_reads(82000,81000)
        draft=Draft(65536,map_predecessors=True,library=draft_library()[0]) if use_draft else None
        if draft: stack.callback(draft.close)
        if archive:
            doc=session.document(lib)
            lib.live_progress.restype=ct.c_int64
            count=lib.live_progress(os.fsencode(session.STATE),ptr(doc),session.PREFIX,2)
            require(count==session.STATE.stat().st_size and lib.live_position()==session.PREFIX-1,"archive restore")
            archived=list(session.cases(lib,SimpleNamespace(mode="suite",tasks=None),doc))
        def complete(text,limit,mode="timed",emit=None,margin=None,retile=16):
            nonlocal running
            if margin is None:
                # On the smallest bank, speculative suffixes incur many more
                # demand reads. Only shorten proposals, never skip verification.
                margin=.85 if plan["gpu_cap_mib"]==4096 else 1.5 if WIDE else .15
            if archive:
                name,tok,limit=archived[text]
                require(lib.live_fork(session.PREFIX,int(text==0))==0,"prefix fork")
            else:
                name,tok="chat",tokenize(lib,text)
            if emit is not None:
                # Chat sends a maximum, not a reservation. Preserve the
                # prompt and use whatever remains of the configured window.
                limit=min(limit,WINDOW-len(tok))
            if not 2<=limit<=min(WINDOW//2,8192) or not 1<len(tok)<=WINDOW-limit:
                raise ValueError(f"Input or output exceeds the {WINDOW//1024}K window")
            spec=mode!="serial"
            hashing=mode!="timed"
            if spec:
                require(draft is not None,"missing draft")
                draft.reset()
            lib.live_pick_mode((2 if hashing else 1) if spec else 0)
            lib.live_retile(retile if spec else 0)
            args=SimpleNamespace(mode="suite" if archive else "generate",capacity=plan["slots"],draft=draft if spec else None,
                                 speculate=(WIDTH if active==plan["host"] else 3) if spec else 0,hash_logits=hashing,answer_mode=None,
                                 block_verify=True,copy_min=8,draft_margin=margin,emit=emit,
                                 adaptive_width=AUTO_WIDTH and PAGED)
            running=args
            if PAGED:
                # Restoring a long prefix may already have heated the drive.
                # Check before reading the initial expert bank.
                pace_reads(82000,81000)
                if pressure and elastic:
                    args.prefill_pace=pace_reads
                start=lib.live_fetched()
                if HISTORY_MIB: history_start=lib.live_history_bytes()
                # Decode can sustain NVMe reads for longer than prefill does.
                # Pause only between committed blocks and charge the pause to
                # elapsed decode time. The independent thermal stop stays live.
                checked=time.monotonic()
                def deliver(block):
                    nonlocal checked
                    if emit:
                        emit(block)
                    if time.monotonic()-checked>=.5:
                        pace_reads(84000,83000)
                        checked=time.monotonic()
                args.emit=deliver
            if TELEMETRY:
                io_start=session.io_bytes()
            if spec and CONTINUATION:
                args.continuation=Continuation(tok)
            row=session.generate(lib,args,name,tok,limit)
            if TELEMETRY:
                row.update(request_reads=session.io_bytes()-io_start,decode_end=time.monotonic())
                if hasattr(lib,"live_prefetch_stats"):
                    counters=(ct.c_uint64*len(PREDICTION_COUNTERS))()
                    require(lib.live_prefetch_stats(counters,ct.c_size_t(ct.sizeof(counters)))==0,
                            "prefetch stats ABI mismatch")
                    s=dict(zip(PREDICTION_COUNTERS,counters))
                    for key in ("","prompt_"):
                        extra=s[key+"suggested_bytes"]-s[key+"useful_bytes"]
                        require(s[key+"used"]<=s[key+"issued"] and
                                0<=extra<=(2<<20)+s[key+"missed_bytes"]//100,"prefetch credit exceeded")
                    require(s["missed_bytes"]+s["prompt_missed_bytes"]==lib.live_fetched()-start,
                            "incomplete demand counters")
                    row["prediction"]=s
            if PAGED:
                row.update(expert_reads=lib.live_fetched()-start, fills_total=lib.live_misses())
                if HISTORY_MIB: row["history_hits_bytes"]=lib.live_history_bytes()-history_start
                if hasattr(lib,"live_borrowed"):
                    row["borrowed_bytes"]=lib.live_borrowed()
                    require(row["borrowed_bytes"]<=spill,"invalid spill use")
                require(not plan["resident"] or row["expert_reads"]==0,"resident cache miss")
            require(lib.live_mapped_bytes()==active,"unexpected pinned bank")
            return row
        # Idle maintenance runs on the serving thread, never concurrently
        # with a prefill or an unfinished verification block.
        if elastic:
            complete.release_cache=shed
            complete.maintain=pressure
        def visible(ids):
            return session.decode(lib,ids[:-1] if lib.live_eog(ids[-1]) else ids)
        yield complete,visible


def bench(options):
    cases=json.loads((ROOT/"studio/benchmarks/unified.json").read_text())
    jobs=(cases[:8]+cases)[:options.count]
    if options.archive:
        require(len(options.modes)==1,"Use one mode per archived run")
        jobs=jobs[:5]
    with opened(options.modes!=["serial"],options.archive) as (complete,_), (OUT/"answers.jsonl").open("x") as f:
        for mode in options.modes:
            elapsed=visible=0
            for i,case in enumerate(jobs):
                prompt=render([dict(role="user",content=case["prompt"])])
                require(hashlib.sha256(prompt.encode()).hexdigest()==case["template_hash"],"template changed")
                t=time.monotonic()
                row=complete(i if options.archive else prompt,case["limit"],mode,margin=options.margin,retile=options.retile)
                row.update(case=i,mode=mode,wall=time.monotonic()-t)
                print(json.dumps(row),file=f,flush=True)
                visible+=row["visible"]
                elapsed+=row["decode_s"]
                print(mode,i,row["visible"],round(row["tok_s"],2),row["stop"],flush=True)
            print("pooled",mode,visible,elapsed,visible/elapsed)
        if options.trace_gpu:
            # Drain completed kernels before the live CUDA context is closed.
            require(profiler.cuptiActivityFlushAll(1)==0,"CUPTI flush failed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="action",required=True)
    b=sub.add_parser("bench")
    b.add_argument("--archive",action="store_true")
    b.add_argument("--trace-gpu",action="store_true",help="Diagnostic CUPTI trace, no speed claims")
    variant=b.add_mutually_exclusive_group()
    variant.add_argument("--recycle",action=argparse.BooleanOptionalAction,
                         help="Run the earlier paged cache with or without spill recycling")
    variant.add_argument("--prefetch",action=argparse.BooleanOptionalAction,
                         help="Compare predictive reads with demand-only reads on the same cache")
    b.add_argument("--cache-mib",type=int,help="extra upper bound for matched cache tests")
    b.add_argument("--continuation",action=argparse.BooleanOptionalAction,default=CONTINUATION)
    b.add_argument("--balance-host",action=argparse.BooleanOptionalAction,default=BALANCE)
    b.add_argument("--draft-top",action=argparse.BooleanOptionalAction,default=DRAFT_TOP)
    b.add_argument("--packed-draft",action=argparse.BooleanOptionalAction,default=PACKED_DRAFT)
    b.add_argument("--count",type=int,default=22,choices=range(1,23))
    b.add_argument("--modes",nargs="+",choices=["serial","audit","timed"],default=["serial","audit","timed"])
    b.add_argument("--margin",type=float)
    b.add_argument("--retile",type=int,default=16,choices=[0,1,2,4,8,16,32,64])
    server=sub.add_parser("serve")
    server.add_argument("lease",type=Path)
    server.add_argument("parent",type=int)
    server.add_argument("port",type=int)
    opts=p.parse_args()
    min_cache=512 if WINDOW==8192 else 768
    if opts.action=="bench":
        TELEMETRY=PAGED
        if opts.trace_gpu:
            require(opts.count==1 and opts.modes==["timed"],
                    "Trace one request with --count 1 --modes timed")
            os.environ["MSC_TRACE"]=str(OUT/"kernels.log")
            profiler=ct.CDLL(str(DATA/"run-20261230-expert8200/tools/profile.so"))
        if opts.cache_mib is not None:
            require(PAGED and opts.cache_mib>=min_cache,f"Expected at least {min_cache} MiB for a paged benchmark")
            CACHE_LIMIT=opts.cache_mib<<20
        if opts.recycle is not None:
            require(PAGED and not PIPELINE,"Use the original paged profile for spill recycling")
            PREFETCH=None
            if opts.recycle:
                BUILD=DATA/"run-20270101-density/build1"
                BUILD_HASH="a9a6910cf9b463c8f30f3eeccd785006b224d3be24216847844494a2a7c87b24"
            else:
                BUILD=DATA/"run-20270101-resident/build2"
                BUILD_HASH="1579e8f242d76ddb7f31604967f348714f8e7b9bde77ec6ee49e6973b8a86199"
        if opts.prefetch is not None:
            require(PAGED,"Predictive reads need the paged cache")
            PREFETCH=opts.prefetch
        require(not opts.continuation or SHARED,"Continuation requires the shared worker")
        CONTINUATION=opts.continuation
        require(not opts.balance_host or PAGED,"Balancing requires the paged expert cache")
        BALANCE=opts.balance_host
        require(not opts.draft_top or SHARED,"CUDA shortlist requires the shared worker")
        DRAFT_TOP=opts.draft_top
        PACKED_DRAFT=opts.packed_draft
        bench(opts)
    else:
        from serve import serve
        if PAGED and "MOSAIC_HOST_CACHE_MIB" in os.environ:
            mib=int(os.environ["MOSAIC_HOST_CACHE_MIB"])
            require(mib>=min_cache,f"Expected at least {min_cache} MiB for the paged host cache")
            CACHE_LIMIT=mib<<20
        with opened(True) as (complete,visible):
            complete(render([dict(role="user",content="Reply with just the number. What is 6 + 3?")]),8)
            print("Mosaic DFlash2 ready",file=sys.stderr,flush=True)
            serve(opts.port,opts.lease,Path("/proc")/str(opts.parent),complete,render,visible,WINDOW)
