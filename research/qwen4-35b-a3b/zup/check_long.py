"""Compare the live ZUP run with the original populated 128K serial answers."""
from pathlib import Path
import sys

from audit import DEST, ROOT, need, receipt, save, sha

sys.path.insert(0,str(ROOT/"research/qwen4-35b-a3b/frontier/refresh/long100"))
from compare import read, score


def answers(folder):
    return read(folder/"answers.jsonl")+[receipt(folder,"code.json")]


def main():
    folder = (DEST.parent/sys.argv[1]).resolve()
    need(folder.parent==DEST.parent, "unexpected folder")
    guard = receipt(folder,"supervisor.json")
    args,env,digest = receipt(folder,"argv.json")
    cuda,graph = map(Path,env["LD_PRELOAD"].split(":"))
    manifest = {name:h for h,name in (line.split() for line in (ROOT/"studio/msc.sha256").read_text().splitlines())}
    need(sha(cuda.read_bytes())==digest==manifest[cuda.name] and
         sha(graph.read_bytes())==manifest[graph.name],"changed runtime")
    need(env["MOSAIC_DIRECT_INDEX"]=="1" and args[args.index("--lazy-mode")+1]=="on" and
         env["MOSAIC_HOT"]=="19" and env["MOSAIC_MAPPED"]=="22" and
         "--no-context-shift" in args and "--spec-type" not in args, "flags")
    log = (folder/"server.log").read_text()
    need("Mosaic ZUP direct Q8 index" in log and "table collision" not in log and
         f"Mosaic staged registration {22*206*1048576} bytes" in log, "placement")
    observed = answers(folder)
    control = answers(DEST.parent.parent/"run-20261230-long100/gather")
    tasks = ["archive","math","python","recall","code"]
    need([r["task"] for r in control]==tasks and len(observed)==len(control),"suite")
    checks = {}
    for got,ref in zip(observed,control,strict=True):
        t = got["timings"]
        need(not got["truncated"] and got["context"]==131072 and t["cache_n"]==130048 and
             t["cache_n"]+t["prompt_n"]==got["input_tokens"] and
             len(got["tokens"])==t["predicted_n"]==got["output_tokens"] and
             got["wall"]>0 and t["predicted_ms"]>0 and
             (got["stop"]=="eos")==(got["tokens"][-1]==248046),"incomplete")
        checks[ref["task"]] = [k for k in ("task","input_tokens","prompt_sha256","tokens","text","stop")
                               if got[k]!=ref[k]]
    save("comparison.json",checks)
    need(not any(checks.values()),checks)
    peak = max(row[-1] for row in read(folder/"sensor.jsonl"))
    need(0<peak<=8192,"device budget")
    result = dict(**score(observed), tasks=tasks, worker_peak_gib=guard["cgroup_memory_peak_gib"],
                  min_available_gib=guard["min_mem_available_gib"],worker_s=guard["wall_s"],
                  swap_bytes=guard["cgroup_swap_peak_bytes"],worker_vram_mib=peak,
                  pinned_expert_mib=4532, direct_index=True,
                  runtime={name:manifest[name] for name in (cuda.name,graph.name)})
    need(result["ids"]==1139 and result["decoded"]==1131,"totals")
    save("result.json",result)
    print(result)


if __name__=="__main__":
    main()
