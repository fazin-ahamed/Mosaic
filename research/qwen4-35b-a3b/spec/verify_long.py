"""Validate paged requests against the original independent width-one hashes."""
import json
import sys
from audit import read, check, DEST, ROOT


def check_pipeline(storage, log):
    # The maximum four verified rows can select 32 distinct experts.
    # A smaller host bank must never be read during spill reuse.
    mask=sum(1<<layer for layer,(gpu,ram) in
             enumerate(zip(storage["slots"],storage["ram"],strict=True))
             if ram>=32 and gpu+ram<256)
    check(f"parallel layer mask: {mask:010x}" in log, "wrong pipeline layer selection")
    if storage["direct_index"]:
        check("Mosaic ZUP direct Q8 index" in log, "missing direct Q8 dispatch")
    return mask.bit_count()


def traffic(folder,rows):
    totals=dict(exchanged_one_way_bytes=sum(r["swap_bytes"] for r in rows))
    if "history_hits_bytes" in rows[0]:
        totals["history_hits_bytes"]=sum(r["history_hits_bytes"] for r in rows)
    drafts=[r["speculation"] for r in rows]
    totals["proposal_s"]=sum(s["draft_s"] for s in drafts)
    if any("span_cycles" in s for s in drafts):
        for s in drafts:
            check(0<=s["span_accepted"]<=min(s["accepted"],s["span_proposed"]) and
                  0<=s["span_cycles"]<=s["cycles"] and s["span_proposed"]<=s["proposed"],
                  "inconsistent continuation counters")
        for key in ("span_cycles","span_proposed","span_accepted"):
            totals[key]=sum(s[key] for s in drafts)
    if all("prediction" in r for r in rows):
        p=[r["prediction"] for r in rows]
        measures={k:sum(x[k] for x in p) for k in p[0]}
        check(measures["missed_bytes"]+measures["prompt_missed_bytes"]==
              sum(r["expert_reads"] for r in rows),"unaccounted cache fills")
        for x in p:
            phases=("","prompt_") if "prompt_used" in x else ("",)
            for k in phases:
                extra=x[k+"suggested_bytes"]-x[k+"useful_bytes"]
                divisor=100 if "prompt_used" in x else 20
                check(x[k+"used"]<=x[k+"issued"] and 0<=extra<=(2<<20)+x[k+"missed_bytes"]//divisor,
                      "invalid prefetch accounting")
        totals["prediction"]=measures
    if all("decode_end" in r for r in rows):
        totals["request_read_bytes"]=sum(r["request_reads"] for r in rows)
        samples=[json.loads(line) for line in (folder/"device.jsonl").read_text().splitlines()]
        decode=[s for s in samples if len(s)==4 and
                any(r["decode_end"]-r["decode_s"]<=s[0]<=r["decode_end"] for r in rows)]
        totals["decode_samples"]=len(decode)
        if decode:
            totals["device_gpu_pct"]=sum(s[2] for s in decode)/len(decode)
            totals["device_memory_busy_pct"]=sum(s[3] for s in decode)/len(decode)
    return totals


def main(kind, *tags):
    diagnostic = kind in ("long-probe","long-reset")
    full = kind != "short"
    check(kind in ("long","long-probe","long-reset","long-audit","long-timing","short"),"unknown suite")
    source = ROOT/"artifacts/goal_loop"/("run-20261230-dflash120/stableSerial" if full
                                         else "run-20270101-spec/serial1")
    control=json.loads((source/"supervisor.json").read_bytes())
    check(control["exit_code"]==0 and control["stopped_reason"] is None and
          control["cgroup_swap_peak_bytes"]==0, "unclean reference")
    refs = [json.loads(s) for s in (source/"answers.jsonl").read_text().splitlines()]
    check(len(refs)==(5 if full else 22), "reference length")
    results = {}
    builds = []
    for tag in tags:
        folder = (DEST.parent/tag).resolve()
        check(folder.parent == DEST.parent, "wrong run")
        check(not (folder/"kernels.log").exists(), "instrumented timing")
        data, stats = read(folder)
        storage = json.loads((folder/"storage.json").read_bytes())
        check(storage.get("hashes"),"missing build hashes")
        builds.append((storage["hashes"],storage.get("continuation",False),storage.get("balance_host",False),
                       storage.get("history",0),storage.get("expert_prefetch",False)))
        if storage.get("adaptive_cache") or storage.get("adaptive_width"):
            builds[-1]+=(storage["slots"],storage["ram"],storage["adaptive_cache"],storage["adaptive_width"])
        if "history" in storage:
            check(0<=storage["history"]<=1024<<20 and storage["history"]+storage["host"]+
                  storage["overhead"]<storage["host_limit"], "invalid history budget")
            builds[-1]+=(storage["slots"],storage["ram"])
        if storage.get("parallel_verification"):
            stats["overlap_layers"]=check_pipeline(storage,(folder/"stderr.log").read_text())
        check(storage["window"] == (131072 if full else 8192), "window")
        check(f'mapped expert bytes: {storage["host"]}, device: {storage["device"]}, spill: {storage["overflow"]}'
              in (folder/"stderr.log").read_text(), "wrong runtime placement")
        stats.update(bank_bytes=storage["host"],device_expert_bytes=storage["device"])
        if "history" in storage:
            stats["history_limit_bytes"]=storage["history"]
        for mode,rows in data.items():
            check(mode in ("audit","timed") and mode not in results, "mode")
            expected=2 if kind=="long-reset" and mode=="audit" else 1 if diagnostic else len(refs)
            check(len(rows)==expected, "incomplete benchmark")
            # The optional timing control may use the old non-borrowing build.
            if kind=="long-reset" and mode=="audit":
                check(all(0<row["borrowed_bytes"]<=storage["overflow"] for row in rows),
                      "reused spill missing or out of bounds")
            for i,(row,ref) in enumerate(zip(rows,refs)):
                fields=["task","input_tokens","prompt_sha256","tokens","text","stop","routes","route_weights","visible"]
                n=len(row["tokens"])
                if mode=="audit":
                    fields.append("logits")
                    check(n==len(row["logits"]),"missing logit hashes")
                for key in fields:
                    check(row[key]==ref[key], f"{mode} {i} {key} mismatch")
                s = row["speculation"]
                check(s["accepted"]<=s["proposed"] and s["target_rows"]-s["rollback_rows"] == n-1 and
                      s["accepted"]+s["bonus"]+s["corrections"] == n-1 and
                      row["visible"]==n-1-(row["stop"]=="eos") and row["input_tokens"]+n<=storage["window"]
                      and 0<row["decode_s"]<=row["wall"],"invalid timing or rollback")
            visible=sum(r["visible"] for r in rows)
            elapsed=sum(r["decode_s"] for r in rows)
            wall=sum(r["wall"] for r in rows)
            results[mode]=dict(run=tag,worker=stats,traffic=traffic(folder,rows),
                               requests=len(rows),ids=sum(len(r["tokens"]) for r in rows),
                               visible=visible, decode_s=elapsed, tok_s=visible/elapsed, wall_s=wall,
                               with_setup_tok_s=(visible+len(rows))/wall,
                               expert_read_bytes=sum(r["expert_reads"] for r in rows),
                               decode_read_bytes=sum(r["disk_bytes"] for r in rows),
                               accepted=sum(r["speculation"]["accepted"] for r in rows),
                               proposed=sum(r["speculation"]["proposed"] for r in rows),
                               cycles=sum(r["speculation"]["cycles"] for r in rows),
                               target_rows=sum(r["speculation"]["target_rows"] for r in rows),
                               rollback_rows=sum(r["speculation"]["rollback_rows"] for r in rows),
                               cases=[{k:r[k] for k in ("task","input_tokens","visible","stop","decode_s",
                                                       "setup_s","disk_bytes","tok_s")} for r in rows])
    if kind=="long-timing":
        check(set(results)=={"timed"},"expected timed control only")
    elif kind=="long-audit":
        check(set(results)=={"audit"},"expected audit only")
    else:
        check(len(results)==2 or (diagnostic and "audit" in results),"missing pass")
    if not diagnostic:
        check(all(b and b==builds[0] for b in builds),"mismatched benchmark builds")
    path={"long-probe":"probe.json","long-reset":"reset.json","long-audit":"audit.json",
          "long-timing":"timing.json"}.get(kind,"verified.json")
    (DEST/path).write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(results)


if __name__=="__main__":
    main(*sys.argv[1:])
