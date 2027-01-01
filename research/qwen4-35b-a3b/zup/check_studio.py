"""Verify one completed, supervised Studio benchmark and retain only Mosaic VRAM samples."""
import json
from pathlib import Path
import sys

from audit import DEST, ROOT, need, receipt, save, sha


def main():
    folder = (DEST.parent/sys.argv[1]).resolve()
    need(folder.parent==DEST.parent,"unexpected run")
    lines = (folder/"app.log").read_text().splitlines()
    result = json.loads(lines[-1])
    build = {name:h for h,name in (line.split() for line in (folder/"build.sha256").read_text().splitlines())}
    need(build["studio/msc.sha256"]==sha((ROOT/"studio/msc.sha256").read_bytes()),"changed manifest")
    run = Path(result["run_dir"]).resolve()
    need(run.parent==folder/"runs","unexpected worker")
    guard = receipt(run,"supervisor.json")
    log = (run/"stderr.log").read_text()
    for marker in ("Mosaic ZUP direct Q8 index","CPU_Mapped model buffer size",
                   "tensor token_embd.weight (size = 272 MiB) lazy read enabled",
                   "Mosaic staged registration 3456106496 bytes", "Mosaic hot blk.15.ffn_up_exps.weight 19 slots"):
        need(marker in log,marker)
    requests = [json.loads(line) for line in lines if line.startswith('{"decode_ms"') or line.startswith('{"request"')]
    need([q["request"] for q in requests]==list(range(1,23)), "request sequence")
    ids = sum(q["matched_ids"] for q in requests)
    visible = ids - sum(q["stop"]=="eos" for q in requests)
    need(ids==result["matched_ids"]==2766 and visible-22==result["visible_decode_tokens"]==2740,
         "unexpected reference totals")
    need(abs(sum(q["decode_ms"] for q in requests)/1000-result["decode_s"])<1e-6 and
         abs(sum(q["request_s"] for q in requests)-result["request_s"])<1e-6, "timing totals")
    vram = []
    for line in (folder/"gpu.log").read_text().splitlines():
        if "/studio/runtime/linux-sm86-zup-v2/llama-server," in line:
            ts,pid,_,used = line.split(", ")
            vram.append([ts,int(pid),int(used)])
    need(vram and len({p for _,p,_ in vram})==1, "no unique server")
    peak = max(v[-1] for v in vram)
    need(peak<=8192,"VRAM budget")
    save("samples.json",vram)
    save("requests.json",requests)
    result.update(manifest=build["studio/msc.sha256"],
                  application=build["studio/target/release/mosaic-studio"],
                  swap_bytes=guard["cgroup_swap_peak_bytes"], worker_vram_mib=peak,
                  worker_s=guard["wall_s"], min_available_gib=guard["min_mem_available_gib"],
                  direct_index=True, embedding="CPU_Mapped", pinned_expert_mib=3296)
    save("result.json",result)
    print(result)


if __name__=="__main__":
    main()
