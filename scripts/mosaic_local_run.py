#!/usr/bin/env python3
"""Run any worker under the verified local guard (goal-loop G0 policy).

  .venv-cu/bin/python scripts/mosaic_local_run.py --profile smoke --seconds 60 \
      --run-dir artifacts/goal_loop/run-XXXX/name -- python worker.py ...

Re-measures MemAvailable/VRAM at launch, refuses (exit 3) rather than shrinking,
creates a NEW run dir (existing dirs are refused), runs a heartbeat sampler
outside the worker scope, and writes supervisor.json (readback, peaks, stop
reason). Touch artifacts/goal_loop/STOP_LOCAL to stop a run; remove the file
afterwards. Exit code: worker's, 3 refused admission, 4 stopped by guard.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mosaicvm.runtime.contracts import Deferred, ResourceBudget  # noqa: E402
from mosaicvm.runtime.governor import GIB, LocalPolicy, WorkerSupervisor, admit_local  # noqa: E402
from mosaicvm.runtime.telemetry import sample_resources  # noqa: E402


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("--profile", choices=("smoke", "full"), required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--host-cap-gib", type=float, default=10.0, help="requested cap; admission may refuse")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the worker")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("worker command required after --")
    a.run_dir.mkdir(parents=True, exist_ok=False)
    stop = REPO / "artifacts" / "goal_loop" / "STOP_LOCAL"
    snap = sample_resources(0, "admission")
    try:
        adm = admit_local(snap.mem_available_bytes, snap.gpu_mem_free_bytes, a.profile,
                          requested_host_cap_bytes=int(a.host_cap_gib * GIB))
    except Deferred as e:
        (a.run_dir / "admission_refused.json").write_text(json.dumps(
            {"reason": str(e), "snapshot": snap.__dict__}, indent=1))
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    (a.run_dir / "admission.json").write_text(json.dumps({**adm, "snapshot": snap.__dict__}, indent=1))
    budget = ResourceBudget(host_envelope_bytes=adm["host_cap_bytes"],
                            gpu_envelope_bytes=adm["gpu_budget_bytes"],
                            locked_staging_bytes=128 * 1024**2, cpu_cores=2, storage_qd=1)
    pol = LocalPolicy(memory_high_bytes=adm["memory_high_bytes"], stop_file=stop)
    sup = WorkerSupervisor(budget, reserve_bytes=8 * GIB, n_emergency=2, sample_interval_s=1.0,
                           telemetry_path=a.run_dir / "supervisor_samples.jsonl", policy=pol)
    env = dict(e.split("=", 1) for e in a.env)
    env.update({"H2_OUTPUT_DIR": str(a.run_dir.resolve()),
                "H2_HOST_ENVELOPE_GIB": str(adm["memory_high_bytes"] / GIB),   # working envelope = MemoryHigh, not MemoryMax
                "H2_GPU_ENVELOPE_GIB": str(adm["gpu_budget_bytes"] / GIB)})
    hb = subprocess.Popen([sys.executable, str(REPO / "scripts" / "mosaic_heartbeat.py"),
                           "--out", str(a.run_dir / "heartbeat.jsonl"),
                           "--seconds", str(a.seconds + 120)])
    try:
        rec = sup.run(cmd, a.seconds, env=env, stdout_path=a.run_dir / "stdout.log",
                      stderr_path=a.run_dir / "stderr.log")
    except Deferred as e:
        (a.run_dir / "admission_refused.json").write_text(json.dumps({"reason": str(e)}, indent=1))
        print(f"REFUSED at launch: {e}", file=sys.stderr)
        return 3
    finally:
        hb.terminate()
        hb.wait(timeout=10)
    rec["command"] = cmd
    rec["worker_peak_rss_gib"] = round(rec.pop("worker_peak_rss_bytes") / GIB, 3)
    rec["min_mem_available_gib"] = round(rec.pop("min_mem_available_bytes") / GIB, 3)
    rec["cgroup_memory_peak_gib"] = round(rec["cgroup_memory_peak_bytes"] / GIB, 3)
    (a.run_dir / "supervisor.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k not in ("samples", "policy")}, indent=1, default=str))
    if rec["stopped_reason"]:
        return 4
    return rec["exit_code"] or 0


if __name__ == "__main__":
    sys.exit(main())
