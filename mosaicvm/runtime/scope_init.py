"""Scope-resident init for a contained worker.

Runs as the first process inside the transient systemd scope (systemd-run
--scope execs it), so it is the direct child of the supervisor. It:
  * applies per-worker scheduling policy that scope properties cannot
    (nice, I/O priority, CPU affinity) before the payload starts;
  * starts the payload as its child;
  * kills EVERY process in its own cgroup if the supervisor disappears
    (its parent pid changes) or when the payload exits, so descendants never
    outlive the run even if the supervisor was SIGKILLed.

cgroup.kill is written to the scope's own cgroup (user-owned, delegated).
No torch/CUDA import.
"""
from __future__ import annotations

import argparse
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

_IOPRIO_WHO_PROCESS = 1
_IOPRIO_CLASS_BE = 2
_SYS_IOPRIO_SET_X86_64 = 251


def _own_cgroup() -> Path:
    rel = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    return Path("/sys/fs/cgroup") / rel.lstrip("/")


def _kill_others(cg: Path, sig: int = signal.SIGKILL) -> int:
    me = os.getpid()
    n = 0
    try:
        pids = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    except OSError:
        return 0
    for pid in pids:
        if pid != me:
            try:
                os.kill(pid, sig)
                n += 1
            except ProcessLookupError:
                pass
    return n


def _kill_whole_cgroup(cg: Path):
    try:
        (cg / "cgroup.kill").write_text("1")
    except OSError:
        _kill_others(cg)
        os._exit(137)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", type=int, required=True)
    ap.add_argument("--nice", type=int, default=0)
    ap.add_argument("--ioprio-level", type=int, default=-1)
    ap.add_argument("--cpus", default="")
    ap.add_argument("--poll-s", type=float, default=0.05)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        print("scope_init: no command", file=sys.stderr)
        return 2
    cg = _own_cgroup()
    if os.getppid() != a.parent:
        _kill_whole_cgroup(cg)
    if a.nice:
        os.nice(a.nice)
    if a.ioprio_level >= 0:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.syscall(_SYS_IOPRIO_SET_X86_64, _IOPRIO_WHO_PROCESS, 0,
                     (_IOPRIO_CLASS_BE << 13) | a.ioprio_level)
    if a.cpus:
        os.sched_setaffinity(0, {int(c) for c in a.cpus.split(",")})
    child = subprocess.Popen(cmd)
    # Forward cooperative termination to every process in the scope.
    signal.signal(signal.SIGTERM, lambda *_: _kill_others(cg, signal.SIGTERM))
    while True:
        rc = child.poll()
        if rc is not None:
            _kill_others(cg)           # reap stragglers the payload left behind
            return rc if rc >= 0 else 128 - rc
        if os.getppid() != a.parent:   # supervisor died: take the whole scope down
            _kill_whole_cgroup(cg)
        time.sleep(a.poll_s)


if __name__ == "__main__":
    sys.exit(main())
