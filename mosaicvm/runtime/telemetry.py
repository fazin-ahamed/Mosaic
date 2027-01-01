"""Whole-worker resource telemetry.

sample_resources() -> ResourceSnapshot: one point sample covering host
pressure (PSI, MemAvailable, swap), an optional worker process tree
(RSS/shmem aggregated over descendants via /proc), and CUDA memory.

Reads are best-effort per source: a missing GPU or /proc field degrades the
snapshot (zeros + availability flags in `sources`), never fabricates values.
A timer heartbeat alone is NOT responsiveness evidence (plan §8); the
desktop_gate pairs this with a foreground task.
"""
from __future__ import annotations

import subprocess
from dataclasses import asdict
import os
import time
from pathlib import Path

from mosaicvm.runtime.contracts import ResourceSnapshot

GIB = 1024 ** 3
_PROC = Path("/proc")


def _read_psi(name: str) -> tuple[float, float]:
    """/proc/pressure/<name> -> (some_avg10_pct, full_avg10_pct)."""
    try:
        text = (_PROC / "pressure" / name).read_text()
        some = full = 0.0
        for line in text.splitlines():
            if line.startswith("some"):
                some = float(line.split("avg10=")[1].split()[0])
            elif line.startswith("full"):
                full = float(line.split("avg10=")[1].split()[0])
        return some, full
    except (OSError, IndexError, ValueError):
        return -1.0, -1.0        # negative = unavailable; never fake 0


def _meminfo() -> dict:
    out = {}
    try:
        for ln in (_PROC / "meminfo").read_text().splitlines():
            k, _, v = ln.partition(":")
            out[k] = int(v.strip().split()[0]) * 1024
    except (OSError, ValueError):
        pass
    return out


def _proc_status(pid: int) -> tuple[int, int]:
    """(VmRSS, VmShmem) bytes for one pid; (0, 0) if gone."""
    try:
        rss = shm = 0
        for ln in (_PROC / str(pid) / "status").read_text().splitlines():
            if ln.startswith(("VmRSS:", "RssShmem:", "VmShmem:")):
                kb = int(ln.split()[1])
                if ln.startswith("VmRSS:"):
                    rss = kb * 1024
                else:
                    shm = kb * 1024
        return rss, shm
    except (OSError, ValueError):
        return 0, 0


def _descendants(pid: int) -> list[int]:
    """Direct+indirect children of pid from /proc/<pid>/task/*/children."""
    pids = []
    try:
        for t in (_PROC / str(pid) / "task").iterdir():
            try:
                text = (t / "children").read_text()
                pids += [int(x) for x in text.split()]
            except OSError:
                continue
    except OSError:
        pass
    return pids


def worker_tree_rss(pid: int) -> tuple[int, int, int]:
    """Sum per-process RSS over unique worker descendants.
    Shared mappings may appear in several processes; this is not unique PSS."""
    if pid <= 0:
        return 0, 0, 0
    seen = {pid}
    frontier = [pid]
    rss_total = shm_total = 0
    while frontier:
        p = frontier.pop()
        r, s = _proc_status(p)
        rss_total += r
        shm_total += s
        for c in _descendants(p):
            if c not in seen:
                seen.add(c)
                frontier.append(c)
    return rss_total, shm_total, len(seen) - 1


def _gpu_mem() -> tuple[int, int]:
    """Device-wide bytes via the driver CLI; never initialize supervisor CUDA."""
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        if p.returncode:
            return 0, 0
        used, free = map(int, p.stdout.splitlines()[0].split(","))
        return used * 1024**2, free * 1024**2
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return 0, 0


def _worker_cmdline(pid: int) -> str:
    try:
        return (_PROC / str(pid) / "cmdline").read_bytes() \
            .replace(b"\0", b" ").decode(errors="replace")[:120]
    except OSError:
        return ""


def sample_resources(worker_pid: int = 0, phase: str = "") -> ResourceSnapshot:
    mem = _meminfo()
    cpu_some, _ = _read_psi("cpu")
    mem_some, mem_full = _read_psi("memory")
    io_some, _ = _read_psi("io")
    rss, shm, n_desc = worker_tree_rss(worker_pid)
    gpu_used, gpu_free = _gpu_mem()
    snap = ResourceSnapshot(
        monotonic_ns=time.monotonic_ns(),
        epoch_s=time.time(),
        mem_available_bytes=mem.get("MemAvailable", 0),
        mem_used_bytes=mem.get("MemTotal", 0) - mem.get("MemAvailable", 0),
        swap_used_bytes=mem.get("SwapTotal", 0) - mem.get("SwapFree", 0),
        psi_cpu_some_pct=cpu_some,
        psi_mem_some_pct=mem_some,
        psi_mem_full_pct=mem_full,
        psi_io_some_pct=io_some,
        worker_rss_bytes=rss,
        worker_shmem_bytes=shm,
        gpu_mem_used_bytes=gpu_used,
        gpu_mem_free_bytes=gpu_free,
        phase=phase,
        pid=worker_pid,
        descendants=n_desc,
        cmdline=_worker_cmdline(worker_pid),
    )
    return snap.validate()


class TelemetryBuffer:
    """Bounded ring of snapshots with phase-fsync to a JSONL file."""

    def __init__(self, path: Path, maxlen: int = 600):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.maxlen = maxlen
        self._buf: list[ResourceSnapshot] = []
        self._n_dropped = 0

    def add(self, snap: ResourceSnapshot) -> None:
        self._buf.append(snap)
        if len(self._buf) > self.maxlen:
            self._buf.pop(0)
            self._n_dropped += 1

    def flush(self) -> None:
        """Append buffered snapshots as JSONL and fsync (phase boundaries)."""
        import json
        with open(self.path, "a") as f:
            for s in self._buf:
                f.write(json.dumps(asdict(s)) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self._buf.clear()

    @property
    def n_dropped(self) -> int:
        return self._n_dropped
