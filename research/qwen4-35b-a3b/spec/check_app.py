"""Validate the installed Studio benchmark against the supervised serial audit."""
from pathlib import Path
import json
import sys

from audit import DEST, ROOT, check, read_worker


def main(app_tag, audit_tag=None):
    folder = (DEST.parent / app_tag).resolve()
    check(folder.parent == DEST.parent, "wrong experiment folder")
    if audit_tag is None:
        audit = ROOT / "artifacts/goal_loop/run-20270101-spec/audit1"
    else:
        audit = (DEST.parent / audit_tag).resolve()
        check(audit.parent == DEST.parent, "wrong audit directory")
    lines = (folder / "app.log").read_text().splitlines()
    result = json.loads(lines[-1])
    run = Path(result["run_dir"]).resolve()
    check(run.parent == folder / "runs", "unexpected worker")
    worker = read_worker(run)
    log = (run / "stderr.log").read_text()
    mapped=3928227840
    if (run/"storage.json").exists():
        plan=json.loads((run/"storage.json").read_bytes())
        mapped=plan["host"]
        check(result["window"]==plan["window"] and result["pinned_expert_bytes"]==mapped
              and result["sampled_vram_mib"]==worker["vram_mib"]
              and result["worker_peak_gib"]==worker["peak_gib"], "incorrect memory report")
    check("Mosaic DFlash2 ready" in log and f"mapped expert bytes: {mapped}," in log, "placement")
    check((audit / "dflash.json").read_bytes() == (ROOT / "studio/benchmarks/dflash.json").read_bytes(),
          "wrong serial reference")
    ref = json.loads((audit / "audit.json").read_bytes())["results"]["timed"]
    checks = result["dflash"]
    check(checks["stream_checked"] and checks["accepted"] == ref["accepted"]
          and checks["proposed"] == ref["proposed"]
          and checks["different_from_balanced"] == len(ref["studio_differences"]), "verification totals")
    requests = [json.loads(line) for line in lines if line.startswith("{") and '"request":' in line]
    check([q["request"] for q in requests] == list(range(1,23)), "request sequence")
    ids = sum(q["matched_ids"] for q in requests)
    visible = ids - sum(q["stop"] == "eos" for q in requests)
    check(ids == result["matched_ids"] == ref["ids"] and
          visible-22 == result["visible_decode_tokens"] == ref["visible"], "token totals")
    decode = sum(q["decode_ms"] for q in requests)/1000
    wall = sum(q["request_s"] for q in requests)
    check(abs(decode - result["decode_s"]) < 1e-6 and abs(wall - result["request_s"]) < 1e-6
          and abs((visible-22)/decode - result["decode_tok_s"]) < 1e-6
          and abs(visible/wall - result["request_tok_s"]) < 1e-6, "rates")
    result.update(worker=worker,
                  above_100=[q["request"] for q in requests
                             if q["matched_ids"]-1-(q["stop"]=="eos") > q["decode_ms"]/10])
    (DEST/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)


if __name__ == "__main__":
    main(*sys.argv[1:])
