"""External worker supervision with explicit containment provenance.

No CUDA import/context in the supervisor. Memory admission remains the
worker's primary protection. A hard host cap requires a writable delegated
cgroup or a working user systemd manager; absence fails closed by default.
The direct worker is also killed if its supervisor dies (PR_SET_PDEATHSIG),
because a killed supervisor otherwise orphans a heavy worker.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from mosaicvm.runtime.contracts import Deferred, LiveReservations, ResourceBudget
from mosaicvm.runtime.telemetry import sample_resources

GIB = 1024**3


def _die_with_parent():
    """Linux PR_SET_PDEATHSIG=SIGKILL for the direct worker only."""
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGKILL))


def _pswpout_pages() -> int:
    try:
        for line in Path('/proc/vmstat').read_text().splitlines():
            if line.startswith('pswpout '):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _swap_rate_exceeded(history, pol) -> bool:
    """True when pswpout averaged over the last swapout_window_s exceeds the limit.

    A single burst (the kernel rebalancing anon vs file cache when a large file
    cache appears) is not sustained pressure; the window must be fully covered.
    """
    if len(history) < 2:
        return False
    t1, p1 = history[-1]
    older = [(t, p) for t, p in history if t1 - t >= pol.swapout_window_s]
    if not older:
        return False
    t0, p0 = older[-1]
    return (p1 - p0) * os.sysconf('SC_PAGE_SIZE') / (t1 - t0) > pol.swapout_bytes_per_s


@dataclass
class LocalPolicy:
    """Desktop-coexistence policy for local model work (goal-loop plan section 4).

    Hard limits are applied as systemd scope properties and READ BACK from the
    kernel cgroup files before the payload is allowed to run.
    """
    memory_high_bytes: int
    cpu_quota_pct: int = 200
    nice: int = 10
    io_weight: int = 50
    ioprio_level: int = 7
    cpus: tuple = ()
    stop_file: Path | None = None
    mem_available_floor_bytes: int = 8 * GIB
    mem_available_floor_samples: int = 2
    psi_full_pct: float = 1.0
    psi_full_seconds: float = 5.0
    swap_growth_bytes: int = 1024**3          # backstop for total growth since launch
    swapout_bytes_per_s: int = 32 * 1024**2   # sustained system swap-out rate (pswpout)
    swapout_window_s: float = 5.0
    gpu_free_floor_bytes: int = int(1.5 * GIB)
    runtime_backstop_grace_s: float = 30.0

    def thread_env(self) -> dict:
        n = str(max(1, self.cpu_quota_pct // 100))
        return {k: n for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                               'NUMEXPR_NUM_THREADS', 'MAKEFLAGS_JOBS', 'CMAKE_BUILD_PARALLEL_LEVEL')}


def cgroup_dir(pid: int) -> Path | None:
    try:
        rel = Path(f'/proc/{pid}/cgroup').read_text().strip().split('::', 1)[1]
    except (OSError, IndexError):
        return None
    return Path('/sys/fs/cgroup') / rel.lstrip('/')


def _read_cg(cg: Path, name: str):
    try:
        return (cg / name).read_text().strip()
    except OSError:
        return None


def verify_scope_readback(pid: int, scope: str, budget: ResourceBudget,
                          policy: LocalPolicy, deadline_s: float = 5.0) -> dict:
    """Prove the payload tree is inside the intended scope with the intended limits."""
    end = time.monotonic() + deadline_s
    cg = None
    while time.monotonic() < end:
        cg = cgroup_dir(pid)
        if cg is not None and cg.name == scope + '.scope':
            break
        time.sleep(0.02)
    else:
        raise Deferred(f'worker pid {pid} never entered {scope}.scope (cgroup={cg})')
    quota = policy.cpu_quota_pct * 1000
    want = {'memory.max': str(budget.host_envelope_bytes),
            'memory.high': str(policy.memory_high_bytes),
            'memory.swap.max': '0',
            'cpu.max': f'{quota} 100000'}
    got = {k: _read_cg(cg, k) for k in want}
    page = os.sysconf('SC_PAGE_SIZE')

    def _same(k):
        if k in ('memory.max', 'memory.high'):          # the kernel rounds these down to a page multiple
            return got[k] is not None and 0 <= int(want[k]) - int(got[k]) < page
        return got[k] == want[k]
    bad = {k: (want[k], got[k]) for k in want if not _same(k)}
    if bad:
        raise Deferred(f'effective cgroup limits differ from request (want, got): {bad}')
    got['cgroup'] = str(cg)
    got['io.weight'] = _read_cg(cg, 'io.weight')
    return got


class WorkerSupervisor:
    def __init__(self, budget: ResourceBudget, reserve_bytes=2*GIB,
                 n_emergency=3, sample_interval_s=1.0, telemetry_path=None,
                 allow_detection_only=False, cgroup_parent=None, policy=None):
        self.budget = budget
        self.reserve_bytes = reserve_bytes
        self.n_emergency = n_emergency
        self.interval = sample_interval_s
        self.telemetry_path = Path(telemetry_path) if telemetry_path else None
        self.allow_detection_only = allow_detection_only
        self.cgroup_parent = Path(cgroup_parent) if cgroup_parent else None
        self.policy = policy
        if policy is not None and (allow_detection_only or self.cgroup_parent is not None):
            raise ValueError('LocalPolicy requires the systemd scope path (no detection-only, no cgroup_parent)')

    def _launch(self, cmd, env, stdout, stderr, wall_timeout_s=0.0):
        name = 'mosaic-worker-' + uuid.uuid4().hex
        group = None
        preexec = _die_with_parent
        wrapped = cmd
        containment = 'process_group_detection_only'
        if self.cgroup_parent is not None:
            group = self.cgroup_parent / name
            group.mkdir()
            try:
                (group / 'memory.max').write_text(str(self.budget.host_envelope_bytes))
                (group / 'memory.swap.max').write_text('0')
            except BaseException:
                group.rmdir()
                raise

            def enter():
                _die_with_parent()
                (group / 'cgroup.procs').write_text(str(os.getpid()))
            preexec = enter
            containment = 'delegated_cgroup_memory_max'
        else:
            try:
                manager = subprocess.run(['systemctl', '--user', 'show-environment'],
                                         capture_output=True, timeout=5).returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                manager = False
            if manager:
                props = ['-p', f'MemoryMax={self.budget.host_envelope_bytes}', '-p', 'MemorySwapMax=0']
                if self.policy is not None:
                    pol = self.policy
                    props += ['-p', f'MemoryHigh={pol.memory_high_bytes}',
                              '-p', f'CPUQuota={pol.cpu_quota_pct}%',
                              '-p', f'IOWeight={pol.io_weight}',
                              '-p', f'RuntimeMaxSec={int(wall_timeout_s + pol.runtime_backstop_grace_s)}']
                    init = [sys.executable, '-m', 'mosaicvm.runtime.scope_init',
                            '--parent', str(os.getpid()), '--nice', str(pol.nice),
                            '--ioprio-level', str(pol.ioprio_level)]
                    if pol.cpus:
                        init += ['--cpus', ','.join(map(str, pol.cpus))]
                    cmd = init + ['--', *cmd]
                    # The scope-init cleans the whole cgroup when the supervisor dies;
                    # PDEATHSIG on it would kill it before it could do that.
                    preexec = None
                wrapped = ['systemd-run', '--user', '--scope', '--unit', name,
                           '--collect', *props, *cmd]
                containment = 'systemd_scope_memory_max'
            elif not self.allow_detection_only:
                raise Deferred('no delegated cgroup or user systemd manager; hard host containment unavailable')
        e = dict(os.environ)
        e.update(env or {})
        p = subprocess.Popen(wrapped, env=e, stdout=stdout, stderr=stderr,
                             start_new_session=True, preexec_fn=preexec)
        return p, name, group, containment

    def run(self, cmd, wall_timeout_s, env=None, on_sample=None,
            stdout_path=None, stderr_path=None):
        if wall_timeout_s <= 0:
            raise ValueError('finite positive wall timeout required')
        from contextlib import ExitStack
        with ExitStack() as stack:
            stdout = stack.enter_context(open(stdout_path, 'xb')) if stdout_path else None
            stderr = stack.enter_context(open(stderr_path, 'xb')) if stderr_path else None
            tele = None
            if self.telemetry_path:
                self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
                tele = stack.enter_context(self.telemetry_path.open('x'))
            pol = self.policy
            if pol is not None:
                if pol.stop_file is not None and Path(pol.stop_file).exists():
                    raise Deferred(f'stop sentinel present at launch: {pol.stop_file}')
                env = {**(env or {}), **pol.thread_env()}
            p, name, group, containment = self._launch(cmd, env, stdout, stderr, wall_timeout_s)
            readback = None
            scope_cg = None
            cg_peak = cg_swap_peak = cpu_usec = 0
            stat_peaks = {}
            below_floor = 0
            psi_since = None
            swap_base = None
            swapout = deque(maxlen=64)
            grace = 2.0 if pol is not None else 10.0
            started = time.monotonic()
            emergency = 0
            stopped = None
            events = None
            samples = deque(maxlen=12)
            peak = count = 0
            min_available = None

            def signal_owned(sig):
                if group is not None and sig == signal.SIGKILL:
                    try:
                        (group / 'cgroup.kill').write_text('1')
                    except FileNotFoundError:
                        pass
                if containment == 'systemd_scope_memory_max':
                    subprocess.run(['systemctl', '--user', 'kill', '--kill-whom=all',
                                    f'--signal={int(sig)}', name + '.scope'],
                                   capture_output=True, timeout=5)
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    pass

            try:
                if pol is not None:
                    readback = verify_scope_readback(p.pid, name, self.budget, pol)
                    scope_cg = Path(readback['cgroup'])
                while True:
                    rc = p.poll()
                    snap = sample_resources(p.pid, 'exit' if rc is not None else 'supervised')
                    samples.append(snap.__dict__)
                    count += 1
                    peak = max(peak, snap.worker_rss_bytes)
                    min_available = snap.mem_available_bytes if min_available is None else min(min_available, snap.mem_available_bytes)
                    if tele:
                        tele.write(json.dumps(snap.__dict__) + '\n')
                        tele.flush()
                    if on_sample:
                        on_sample(snap)
                    if rc is not None:
                        break
                    pressure = snap.mem_available_bytes < self.reserve_bytes
                    overflow = snap.worker_rss_bytes > self.budget.host_envelope_bytes
                    emergency = emergency + 1 if pressure or overflow else 0
                    if emergency >= self.n_emergency:
                        stopped = 'mem_available_below_reserve' if pressure else 'worker_rss_over_envelope'
                    if pol is not None and not stopped:
                        if scope_cg is not None:
                            _cs = _read_cg(scope_cg, 'cpu.stat')
                            if _cs:
                                cpu_usec = int(dict(l.split() for l in _cs.splitlines()).get('usage_usec', cpu_usec))
                            cg_peak = max(cg_peak, int(_read_cg(scope_cg, 'memory.peak') or 0))
                            _ms = _read_cg(scope_cg, 'memory.stat')
                            if _ms:
                                _d = dict(l.split() for l in _ms.splitlines())
                                for _k in ('anon', 'file', 'file_mapped', 'shmem'):
                                    stat_peaks[_k] = max(stat_peaks.get(_k, 0), int(_d.get(_k, 0)))
                            cg_swap_peak = max(cg_swap_peak, int(_read_cg(scope_cg, 'memory.swap.current') or 0))
                        if swap_base is None:
                            swap_base = snap.swap_used_bytes
                        swapout.append((time.monotonic(), _pswpout_pages()))
                        below_floor = below_floor + 1 if snap.mem_available_bytes < pol.mem_available_floor_bytes else 0
                        if snap.psi_mem_full_pct > pol.psi_full_pct:
                            psi_since = psi_since if psi_since is not None else time.monotonic()
                        else:
                            psi_since = None
                        if pol.stop_file is not None and Path(pol.stop_file).exists():
                            stopped = 'stop_sentinel'
                        elif below_floor >= pol.mem_available_floor_samples:
                            stopped = 'host_mem_available_below_policy_floor'
                        elif cg_swap_peak > 0:
                            stopped = 'worker_cgroup_swap'
                        elif snap.swap_used_bytes - swap_base > pol.swap_growth_bytes:
                            stopped = 'system_swap_growth'
                        elif _swap_rate_exceeded(swapout, pol):
                            stopped = 'system_swapout_rate'
                        elif psi_since is not None and time.monotonic() - psi_since >= pol.psi_full_seconds:
                            stopped = 'memory_psi_full'
                        elif snap.gpu_mem_free_bytes and snap.gpu_mem_free_bytes < pol.gpu_free_floor_bytes:
                            stopped = 'global_free_vram_below_floor'
                    if time.monotonic() - started >= wall_timeout_s:
                        stopped = stopped or 'wall_timeout'
                    if stopped:
                        signal_owned(signal.SIGTERM)
                        try:
                            p.wait(timeout=grace)
                        except subprocess.TimeoutExpired:
                            signal_owned(signal.SIGKILL)
                            p.wait(timeout=10)
                        continue
                    time.sleep(self.interval)
            finally:
                # Drain owned descendants even if their parent exited first.
                signal_owned(signal.SIGKILL)
                if p.poll() is None:
                    p.wait(timeout=10)
                if group is not None:
                    try:
                        events = (group / 'memory.events').read_text()
                        group.rmdir()
                    except OSError:
                        pass
            return {'readback': readback, 'policy': pol.__dict__ if pol is not None else None,
                    'cgroup_memory_peak_bytes': cg_peak, 'cgroup_swap_peak_bytes': cg_swap_peak,
                    'cpu_usage_usec': cpu_usec, 'cgroup_stat_peaks_bytes': stat_peaks,
                    'exit_code': p.returncode,
                    'signal': -p.returncode if p.returncode < 0 else None,
                    'scope': name, 'containment': containment,
                    'hard_host_limit_bytes': self.budget.host_envelope_bytes if containment != 'process_group_detection_only' else None,
                    'memory_events': events, 'stopped_reason': stopped,
                    'wall_s': time.monotonic() - started, 'n_samples': count,
                    'samples': list(samples), 'worker_peak_rss_bytes': peak,
                    'min_mem_available_bytes': min_available,
                    'limitation': 'Driver stalls can delay termination. RSS tree sums shared mappings; not additive tensor accounting.'}


def derive_worker_budget(host_total_bytes, desktop_reserve_bytes):
    envelope = host_total_bytes - desktop_reserve_bytes
    if envelope <= 0:
        raise Deferred('no headroom after desktop reserve')
    budget = ResourceBudget.initial_3060()
    budget.host_envelope_bytes = envelope
    return budget


def admit_local(mem_available_bytes, gpu_free_bytes, profile='full',
                requested_host_cap_bytes=10 * GIB, min_useful_cap_bytes=2 * GIB,
                launch_headroom_bytes=10 * GIB, global_vram_floor_bytes=int(1.5 * GIB)):
    """Local admission (plan section 4). Raises Deferred rather than shrinking silently.

    Host cap = min(requested, MemAvailable - 10 GiB). GPU budget: smoke 6 GiB,
    full 8 GiB, only if GLOBAL free VRAM stays >= 1.5 GiB after the budget.
    """
    gpu_budget = {'smoke': 6 * GIB, 'full': 8 * GIB}[profile]
    cap = min(requested_host_cap_bytes, mem_available_bytes - launch_headroom_bytes)
    if cap < min_useful_cap_bytes:
        raise Deferred(f'host admission refused: cap {cap} B < useful minimum {min_useful_cap_bytes} B '
                       f'(MemAvailable {mem_available_bytes} B)')
    if gpu_free_bytes - gpu_budget < global_vram_floor_bytes:
        raise Deferred(f'GPU admission refused: free {gpu_free_bytes} B - budget {gpu_budget} B '
                       f'< global floor {global_vram_floor_bytes} B')
    return {'profile': profile, 'host_cap_bytes': cap, 'memory_high_bytes': int(cap * 0.8),
            'gpu_budget_bytes': gpu_budget, 'mem_available_bytes': mem_available_bytes,
            'gpu_free_bytes': gpu_free_bytes}
