"""Compare complete native blocks against width one and the independent Studio hashes."""
import hashlib
import json
import os
from pathlib import Path
import sys

DEST=Path(os.environ["H2_OUTPUT_DIR"])
ROOT=Path(__file__).resolve().parents[3]


def check(ok,msg):
    if not ok: raise ValueError(msg)


def read_worker(folder, *, dynamic=False):
    trim=folder/"trim.json"
    check(dynamic or not trim.exists(),"cache changed during fixed-placement comparison")
    status=json.loads((folder/"supervisor.json").read_bytes())
    check(status["exit_code"]==0 and status["stopped_reason"] is None and
          status["cgroup_swap_peak_bytes"]==0, "unclean worker")
    peak=max(json.loads(line)[1] for line in (folder/"device.jsonl").read_text().splitlines())
    cap=json.loads((folder/"admission.json").read_bytes())["gpu_budget_bytes"]//(1<<20)
    check(cap in (6144,8192) and 0<peak<=cap,"missing GPU measurements or budget exceeded")
    result=dict(peak_gib=status["cgroup_memory_peak_gib"],vram_mib=peak,
                swap_bytes=status["cgroup_swap_peak_bytes"],worker_s=status["wall_s"],
                min_available_gib=status["min_mem_available_gib"])
    if (folder/"storage.json").is_file():
        plan=json.loads((folder/"storage.json").read_bytes())
        limit=plan.get("gpu_cap_mib",cap)
        check(limit in (4096,cap) and peak<=limit<=cap,"worker GPU limit exceeded")
        result.update(gpu_limit_mib=limit)
        result.update(cache_bytes=plan["host"],device_cache_bytes=plan["device"],
                      packed_draft=plan.get("packed_draft",False))
        if trim.exists():
            from placement import compact_bank
            event=json.loads(trim.read_bytes())
            remaining,spill=compact_bank(plan)
            check(event["before"]==plan["host"] and event["after"]==remaining
                  and event["overflow"]==spill and event["released"]==plan["host"]-remaining>0
                  and event["trigger"] in ("memory_stall","low_available","allocation_burst","swap_out"),
                  "invalid or simulated cache contraction")
            result.update(contraction=event)
    return result


def read(folder, *, dynamic=False):
    worker=read_worker(folder,dynamic=dynamic)
    rows={}
    for line in (folder/"answers.jsonl").read_text().splitlines():
        q=json.loads(line)
        batch=rows.setdefault(q["mode"],[])
        check(q["case"]==len(batch),"incomplete sequence")
        batch.append(q)
    return rows,worker


def fingerprint(row):
    body=json.dumps([row["tokens"],row["text"],row["stop"]],ensure_ascii=False,separators=(",",":"))
    return hashlib.sha256(body.encode()).hexdigest()


def report(batches):
    cases=json.loads((ROOT/"studio/benchmarks/unified.json").read_bytes())
    cases=cases[:8]+cases
    serial=batches["serial"]
    check(len(serial)==len(cases),"need all 22 requests")
    result={}
    for mode,rows in batches.items():
        bad=[]
        for i,(row,ref,case) in enumerate(zip(rows,serial,cases,strict=True)):
            n=len(row["tokens"])
            check(row["stop"] in ("eos","limit") and (row["stop"]=="eos")==(row["tokens"][-1]==248046)
                  and 248046 not in row["tokens"][:-1] and 1<n<=case["limit"] and
                  (n==case["limit"] or row["stop"]=="eos") and row["visible"]==n-1-(row["stop"]=="eos")
                  and 0<row["decode_s"]<=row["wall"] and row["input_tokens"]+n<=8192,"length/timing")
            fields=["prompt_sha256","input_tokens","tokens","text","stop","routes","route_weights"]
            if mode!="timed":
                fields.append("logits")
                check(len(row["logits"])==n,"missing logit hashes")
            diff=[k for k in fields if row[k]!=ref[k]]
            if diff: bad.append([i+1,diff])
            s=row["speculation"]
            if mode!="serial":
                check(s["target_rows"]-s["rollback_rows"]==n-1 and s["accepted"]<=s["proposed"]
                      and s["corrections"]+s["bonus"]+s["accepted"]==n-1,"uncommitted rows")
            else:
                check(s is None,"drafted control")
        ns=sum(row["visible"] for row in rows)
        dt=sum(row["decode_s"] for row in rows)
        wall=sum(row["wall"] for row in rows)
        summary=dict(ids=sum(len(row["tokens"]) for row in rows),visible=ns,decode_s=dt,tok_s=ns/dt,
                     warm_tok_s=(ns+len(rows))/wall,disagreements=bad,
                     studio_differences=[i+1 for i,(r,c) in enumerate(zip(rows,cases))
                                         if fingerprint(r)!=c["output_hash"]])
        if mode!="serial":
            for k in ("cycles","accepted","proposed","rollback_rows","draft_s","target_rows","corrections"):
                summary[k]=sum(row["speculation"][k] for row in rows)
            if all("width_cuts" in row["speculation"] for row in rows):
                summary["width_cuts"]=sum(row["speculation"]["width_cuts"] for row in rows)
            if all("prediction" in row for row in rows):
                summary["decode_fill_s"]=sum(row["prediction"]["wait_ns"] for row in rows)/1e9
                summary["decode_missed_bytes"]=sum(row["prediction"]["missed_bytes"] for row in rows)
                summary["request_reads"]=sum(row["request_reads"] for row in rows)
        result[mode]=summary
    return result


if __name__=="__main__":
    batches={}
    workers={}
    plans={}
    dynamic=sys.argv[1:2]==["--dynamic"]
    for tag in sys.argv[2 if dynamic else 1:]:
        folder=(DEST.parent/tag).resolve()
        check(folder.parent==DEST.parent,"wrong experiment folder")
        data,workers[tag]=read(folder,dynamic=dynamic)
        check(not batches.keys() & data.keys(),"duplicate measurement mode")
        if (folder/"storage.json").is_file():
            plan=json.loads((folder/"storage.json").read_bytes())
            for mode in data:
                plans[mode]=plan
        batches.update(data)
    if any(p.get("packed_draft") for p in plans.values()):
        for key in ("window","hashes","slots","ram","host","packed_draft","parallel_verification",
                    "expert_prefetch","continuation","direct_index","history","adaptive_width","adaptive_cache"):
            check("audit" in plans and "timed" in plans and
                  plans["audit"].get(key)==plans["timed"].get(key), "unmatched packed run: "+key)
    if dynamic:
        check(any("contraction" in w for w in workers.values()),"missing verified contraction")
    summary=report(batches)
    print(summary)
    filename="dynamic.json" if dynamic else "audit.json"
    (DEST/filename).write_text(json.dumps(dict(workers=workers,results=summary),indent=2)+"\n")
    check(set(summary)=={"serial","audit","timed"} and all(not x["disagreements"] for x in summary.values()),
          "native verification failed")
    refs=[fingerprint(row) for row in batches["serial"]]
    check(refs[:8]==refs[8:16],"non-repeatable reference")
    (DEST/"dflash.json").write_text(json.dumps(refs[8:],indent=2)+"\n")
