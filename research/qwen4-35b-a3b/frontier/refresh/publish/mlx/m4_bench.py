"""Paired M4 diagnostic. Only synchronized, target-committed text counts."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns as clock

import mlx.core as mx
from compare import guarded, io_sample
from m4_cache import install, lease, ledger, MIB, LIMIT
from m4_prefill import Prefill
from verified import CacheList, generate, propose

HERE = Path(__file__).resolve().parent
POLICIES = ("stock","stationary","uniform","first","pooled","robust","layer_lru","last_touch","repeat","recent")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    io = io_sample(footprint=True)
    return dict(ns=clock(), minor_faults=r.ru_minflt, major_faults=r.ru_majflt,
                maxrss=r.ru_maxrss, read_B=io[0] if io else None, footprint_B=io[1] if io else None,
                mlx_active_B=mx.get_active_memory(), mlx_cache_B=mx.get_cache_memory(),
                mlx_peak_B=mx.get_peak_memory())


def observed(sample):
    return max(sample["mlx_active_B"]+sample["mlx_cache_B"], sample["mlx_peak_B"],
               sample["footprint_B"] or 0)


class Trial:
    def __init__(self, model, rows, width, policy, budget, reserve, shadow=False):
        self.model,self.rows,self.width,self.policy = model,rows,width,policy
        self.budget,self.reserve,self.shadow = budget,reserve,shadow
        self.events,self.memory,self.engines = [],[],[]
        self.plan = {}
        self.alt = None

    def sample(self, stage):
        sample = usage()
        self.memory.append(dict(stage=stage,**sample))
        if observed(sample)>LIMIT:
            raise MemoryError("Observed workload exceeded 10 decimal GB")
        return sample

    def progress(self, rows):
        if rows%512==0:
            self.sample(rows)

    def first(self, cache, token):
        mx.synchronize()
        self.first_ns = clock()
        self.offsets = [[int(v.offset) for v in c.caches] for c in cache if isinstance(c,CacheList)]
        if not self.offsets or any(pair!=[self.rows,self.rows] for pair in self.offsets):
            raise ValueError("Attention and index offsets disagree with occupied input")
        self.events.append(dict(ns=self.first_ns,ids=[token]))
        sample = self.sample("first")
        start = clock()
        if self.policy not in ("stock","stationary"):
            grant = lease(self.budget,observed(sample),self.reserve)
            self.engines,self.plan = install(self.model,self.width,grant,self.policy)
            for e in self.engines:
                e.enabled = True
        self.install_ns = clock()-start

    def before(self, history, draft, limit):
        self.alt = None
        if not self.shadow or not limit:
            return
        # A single CPU edge may replace the last primary node in the shadow
        # budget. It has no target state and cannot emit or influence the draft.
        alt = propose(history,limit)
        common = 0
        for a,b in zip(alt,draft):
            if a!=b:
                break
            common += 1
        if common < min(len(alt),limit) and common < min(len(draft),limit):
            self.alt = (common,int(alt[common]),min(len(draft),limit-1))

    def commit(self, draft, committed):
        mx.synchronize()
        event = dict(ns=clock(),ids=list(committed),draft=list(draft),accepted=len(committed)-1)
        if self.alt is not None:
            depth,token,primary = self.alt
            event["shadow"] = dict(depth=depth,id=token,nodes=primary+1,
                                    edge_hit=depth<len(committed) and committed[depth]==token,
                                    lost_primary=len(committed)-1>primary)
        self.events.append(event)
        if len(self.events)%16==0:
            self.sample("decode")


def run_request(model, tok, ids, trial, steps, draft, pf, request_ns):
    stats = {}
    try:
        trial.sample("prefill")
        begin = clock()
        output,stats = generate(model,tok,ids,steps+1,trial.width,False,draft,
                                prefill=pf,observer=trial)
        mx.synchronize()
        end = clock()
        trial.sample("done")
        if output != [t for e in trial.events for t in e["ids"]]:
            raise RuntimeError("Commit ledger mismatch")
        eos = output[-1] in tok.eos_token_ids
        count = max(0,len(output)-1-int(eos))
        elapsed = end-trial.first_ns
        fresh = len(ids)-stats["restored_rows"]
        return dict(qualified=False, request_ns=request_ns, prefill_start_ns=begin,
                    first_ns=trial.first_ns, end_ns=end, full_request_ns=end-request_ns,
                    ttft_ns=trial.first_ns-request_ns, offsets=trial.offsets,
                    prompt_ids=ids, output_ids=output, committed_after_first=count,
                    install_ns=trial.install_ns, fresh_rows=fresh, eos=eos, complete=count==steps,
                    fresh_tps=fresh*1e9/(trial.first_ns-begin), output_tps=count*1e9/elapsed,
                    events=trial.events, memory=trial.memory, plan=trial.plan,
                    cache=ledger(trial.engines) if trial.engines else None, verifier=stats)
    finally:
        mx.synchronize()


def prompts(path):
    docs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not docs or any(set(d)!={"id","domain","text"} or
                       not all(isinstance(v,str) and v.strip() for v in d.values()) for d in docs):
        raise ValueError("Each JSON line needs id, domain and text strings")
    if any(len({d[k] for d in docs})!=len(docs) for k in ("id","text")):
        raise ValueError("Duplicate id or text")
    return docs


def worker(a, doc, path, baseline):
    from mlx_rows import main
    from apple import attach
    mx.set_cache_limit(128*MIB)
    start = clock()
    row = dict(id=doc["id"],domain=doc["domain"],qualified=False,load_start_ns=start,
               policy=a.policy, draft=a.draft, baseline=baseline, load_memory=usage())
    trial = None
    try:
        model,tok,_ = main(benchmark=True)
        draft = attach(model,m4=True) if a.draft in ("gpu","coreml") else None
        row["coreml_projector_loaded"] = getattr(draft,"projector",None) is not None
        mx.synchronize()
        row.update(load_end_ns=clock(), loaded=usage())
        request = clock()
        ids = list(map(int,tok.apply_chat_template([{"role":"user","content":doc["text"]}],
                       tokenize=True,add_generation_prompt=True,enable_thinking=False)))
        row["positions"] = len(ids)
        if a.positions==0 and not 0<len(ids)<8192:
            raise ValueError("Short smoke prompts must have fewer than 8192 positions")
        if a.positions and len(ids)!=a.positions:
            raise ValueError(f"Expected {a.positions} actual tokens, got {len(ids)}")
        pf = None
        if not baseline:
            identity = digest(path.parents[1]/"run.json") if a.prefix_rows else None
            pf = Prefill(live=not a.full,prefix_rows=a.prefix_rows,identity=identity)
        trial = Trial(model,len(ids),a.width,a.policy,a.lease_mib*MIB,a.reserve_mib*MIB,a.shadow)
        row.update(run_request(model,tok,ids,trial,a.steps,draft,pf,request))
        row["answer"] = tok.decode(row["output_ids"])
        row["coreml_rows_observed"] = row["verifier"]["coreml_draft_rows"]>0
        if not baseline:
            control = json.loads(path.with_name("serial.json").read_text())
            row["parity"] = all(row[k]==control[k] for k in ("prompt_ids","output_ids"))
            if not row["parity"]:
                raise RuntimeError("Target sequence differs from serial")
            if a.prefix_rows:
                trial = Trial(model,len(ids),1,"stock",0,0)
                warm = run_request(model,tok,ids,trial,a.steps,None,pf,clock())
                row["warm"] = warm
                if warm["output_ids"]!=row["output_ids"] or warm["fresh_rows"]!=len(ids)-a.prefix_rows:
                    raise RuntimeError("Restored prefix parity or row count failed")
        row["status"] = "complete" if row["complete"] else "short_output"
    except BaseException as exc:
        row.update(status="failed",error=str(exc))
        if trial:
            row.update(events=trial.events,memory=trial.memory)
        raise
    finally:
        path.write_text(json.dumps(row,indent=2)+"\n")
    print(row["id"],path.stem,row["status"],row["committed_after_first"],round(row["output_tps"],2),flush=True)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--positions",type=int,choices=(0,8192,40960,65536,131072),required=True,
                   help="Exact length after chat templating, or 0 for a short smoke check")
    p.add_argument("--steps",type=int,default=1024)
    p.add_argument("--policy",choices=POLICIES,default="recent")
    p.add_argument("--width",choices=(1,4,8),type=int,default=4)
    p.add_argument("--draft",choices=("none","suffix","gpu","coreml"),default="gpu")
    p.add_argument("--shadow",action="store_true")
    p.add_argument("--full",action="store_true",help="Keep all final MLP prefill rows")
    p.add_argument("--lease-mib",type=int,default=540)
    p.add_argument("--reserve-mib",type=int,default=512)
    p.add_argument("--prefix-rows",type=int,default=0)
    p.add_argument("--worker",type=int,help=argparse.SUPPRESS)
    p.add_argument("--serial",action="store_true",help=argparse.SUPPRESS)
    a = p.parse_args()
    if not 1<=a.steps<=4096 or not 0<=a.lease_mib<=540 or a.reserve_mib<0:
        p.error("Invalid steps, lease or reserve")
    if (a.width==1)!=(a.draft=="none") or (a.shadow and a.draft not in ("gpu","coreml")):
        p.error("Width 1 requires --draft none. Shadow requires gpu or coreml.")
    if a.policy=="stationary" and a.lease_mib!=540:
        p.error("The existing stationary control uses its fixed 540 MiB lease")
    if a.prefix_rows and (a.policy!="stock" or a.width!=1 or a.prefix_rows%16 or not 0<a.prefix_rows<a.positions):
        p.error("Use --policy stock --width 1 --draft none and complete 16-row prefix chunks")
    return a


def main():
    a = options()
    if platform.system()!="Darwin" or platform.machine()!="arm64" or not mx.metal.is_available():
        raise SystemExit("Requires native M4 Metal")
    def sysctl(k):
        return subprocess.check_output(["sysctl","-n",k],text=True).strip()
    if sysctl("machdep.cpu.brand_string")!="Apple M4" or int(sysctl("hw.memsize"))!=16<<30:
        raise SystemExit("This protocol requires a base M4 with 16 GB")
    docs = prompts(a.prompts)
    if a.worker is not None:
        if a.serial:
            a.width,a.policy,a.draft,a.shadow = 1,"stock","none",False
        path = a.out/str(a.worker)/("serial.json" if a.serial else "candidate.json")
        worker(a,docs[a.worker],path,a.serial)
        return
    from huggingface_hub import snapshot_download, hf_hub_download
    from importlib.metadata import version, distribution
    from mlx_rows import REPO, REV
    import dflash
    a.out.mkdir(parents=True,exist_ok=False)
    # Hash once, outside timed requests. File-cache warmth is uncontrolled.
    root = Path(snapshot_download(REPO,revision=REV))
    shards = {p.name:digest(p) for p in sorted(root.iterdir()) if p.is_file()}
    if sum(k.endswith(".safetensors") for k in shards)!=7 or "tokenizer.json" not in shards:
        raise ValueError("Incomplete target snapshot")
    draft_sha = None
    if a.draft in ("gpu","coreml"):
        draft_sha = digest(Path(hf_hub_download(dflash.REPO,"model.safetensors",revision=dflash.REV)))
        if draft_sha!=dflash.SHA:
            raise ValueError("Draft hash mismatch")
    origin = json.loads(distribution("mlx-lm").read_text("direct_url.json") or "{}")
    def machine_info(*command):
        try:
            return subprocess.check_output(command,text=True,timeout=15,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.SubprocessError):
            return None
    meta = dict(qualified=False,chip=sysctl("machdep.cpu.brand_string"),ram_B=int(sysctl("hw.memsize")),
                mlx_device=str(mx.device_info()),displays=machine_info("system_profiler","SPDisplaysDataType"),
                power_mode=machine_info("pmset","-g","custom"),thermal=machine_info("pmset","-g","therm"),
                mlx_lm_commit=origin.get("vcs_info",{}).get("commit_id"),
                macos=platform.mac_ver()[0],mlx=version("mlx"),mlx_lm=version("mlx-lm"),
                repo=REPO,revision=REV,files=shards,draft_sha256=draft_sha,
                input_sha256=digest(a.prompts),calibration_sha256=digest(HERE/"m4_counts.npz"),
                options=vars(a),docs=len(docs),file_cache="uncontrolled",modality="text")
    (a.out/"run.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")
    env = {k:v for k,v in os.environ.items() if not k.startswith("MOSAIC_") and k!="Q8_ROWS"}
    env.update(EXPERT_LAYERS="40",HF_HUB_OFFLINE="1",MOSAIC_SLOTS="8")
    for i in range(len(docs)):
        folder = a.out/str(i)
        folder.mkdir()
        for control in (True,False):
            if digest(a.prompts)!=meta["input_sha256"]:
                raise RuntimeError("Workload changed")
            mode = "serial" if control else "candidate"
            env["MOSAIC_MLX"] = "stationary" if not control and a.policy=="stationary" else "stock"
            env["MOSAIC_DRAFT_ANE"] = "1" if not control and a.draft=="coreml" else "0"
            cmd = [sys.executable,*sys.argv,"--worker",str(i)]
            if control:
                cmd.append("--serial")
            try:
                guarded(cmd,env,folder/(mode+"-swap.log"))
            except BaseException as exc:
                (folder/(mode+"-failure.json")).write_text(json.dumps(dict(qualified=False,
                    error=str(exc),ns=clock(),thermal=machine_info("pmset","-g","therm")))+"\n")
                raise
            (folder/(mode+"-thermal.json")).write_text(json.dumps(dict(ns=clock(),
                thermal=machine_info("pmset","-g","therm")))+"\n")


if __name__=="__main__":
    main()
