"""Local containment fixtures (goal-loop G0).

Every worker here is harmless even if every guard failed: at most 128 MiB of
bytearrays, finite sleeps, no CUDA and no model. Cgroup-scoped OOM only; a
global OOM is never provoked.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from mosaicvm.runtime.contracts import Deferred, ResourceBudget
from mosaicvm.runtime.governor import LocalPolicy, WorkerSupervisor

MIB = 1024**2


def _user_manager():
    try:
        return subprocess.run(["systemctl", "--user", "show-environment"],
                              capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _alive(pid):
    try:
        # zombies still own /proc/<pid>; treat them as dead (reaping is not ours).
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _budget(mem_mib=256):
    return ResourceBudget(host_envelope_bytes=mem_mib * MIB, gpu_envelope_bytes=0,
                          locked_staging_bytes=0, cpu_cores=2, storage_qd=1)


def _policy(stop=None, high_mib=200, quota=200):
    return LocalPolicy(memory_high_bytes=high_mib * MIB, cpu_quota_pct=quota, stop_file=stop,
                       mem_available_floor_bytes=0, gpu_free_floor_bytes=0,
                       psi_full_pct=100.0)


# Worker: spawns two detached grandchildren, records every pid, then sleeps.
FAMILY = r"""
import os, subprocess, sys, time
kids = [subprocess.Popen(["sleep", "120"], start_new_session=True) for _ in range(2)]
open(sys.argv[1], "w").write(" ".join(str(p) for p in [os.getpid()] + [k.pid for k in kids]))
time.sleep(float(sys.argv[2]))
"""


@unittest.skipUnless(_user_manager(), "no working user systemd manager")
class TestLocalContainment(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        pidfile = self.dir / "pids"
        if pidfile.exists():
            for pid in map(int, pidfile.read_text().split()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        self.tmp.cleanup()

    def _sup(self, pol, mem_mib=256, interval=0.1):
        return WorkerSupervisor(_budget(mem_mib), reserve_bytes=0, n_emergency=10**6,
                                sample_interval_s=interval, policy=pol)

    def _assert_all_dead(self, within=3.0):
        pids = list(map(int, (self.dir / "pids").read_text().split()))
        end = time.monotonic() + within
        while time.monotonic() < end and any(_alive(p) for p in pids):
            time.sleep(0.05)
        self.assertEqual([p for p in pids if _alive(p)], [])
        return pids

    def test_effective_limits_read_back_and_thread_env(self):
        out = self.dir / "env.json"
        code = ("import json,os;json.dump({k:os.environ.get(k) for k in "
                "('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},open(%r,'w'));"
                "import time;time.sleep(0.3)" % str(out))
        rec = self._sup(_policy()).run([sys.executable, "-c", code], 20,
                                       env={"OMP_NUM_THREADS": "99"})
        self.assertEqual(rec["exit_code"], 0)
        rb = rec["readback"]
        self.assertEqual(rb["memory.max"], str(256 * MIB))
        self.assertEqual(rb["memory.high"], str(200 * MIB))
        self.assertEqual(rb["memory.swap.max"], "0")
        self.assertEqual(rb["cpu.max"], "200000 100000")
        self.assertEqual(json.loads(out.read_text()),
                         {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})

    def test_cgroup_memory_cap_kills_inside_scope(self):
        # 8 x 16 MiB = 128 MiB touched against a 64 MiB hard cap.
        code = "import time; b=[]\nfor _ in range(8):\n b.append(bytearray(b'\\1'*(16*1024*1024))); time.sleep(0.05)\ntime.sleep(5)"
        rec = self._sup(_policy(high_mib=62), mem_mib=64).run([sys.executable, "-c", code], 20)
        self.assertNotEqual(rec["exit_code"], 0)
        self.assertLess(rec["wall_s"], 10)
        self.assertLessEqual(rec["cgroup_memory_peak_bytes"], 64 * MIB)

    def test_normal_exit_reaps_detached_descendants(self):
        pidfile = self.dir / "pids"
        rec = self._sup(_policy()).run([sys.executable, "-c", FAMILY, str(pidfile), "0.5"], 20)
        self.assertEqual(rec["exit_code"], 0)
        pids = self._assert_all_dead()
        self.assertEqual(len(pids), 3)

    def test_timeout_and_sentinel_stop_whole_family(self):
        pidfile = self.dir / "pids"
        rec = self._sup(_policy()).run([sys.executable, "-c", FAMILY, str(pidfile), "60"], 1.5)
        self.assertEqual(rec["stopped_reason"], "wall_timeout")
        self.assertLess(rec["wall_s"], 8)
        self._assert_all_dead()

        pidfile.unlink()
        stop = self.dir / "STOP_LOCAL"
        import threading
        threading.Timer(1.0, stop.touch).start()
        rec = self._sup(_policy(stop=stop)).run([sys.executable, "-c", FAMILY, str(pidfile), "60"], 30)
        self.assertEqual(rec["stopped_reason"], "stop_sentinel")
        self.assertLess(rec["wall_s"], 8)
        self._assert_all_dead()

    def test_sentinel_present_at_launch_refuses(self):
        stop = self.dir / "STOP_LOCAL"
        stop.touch()
        with self.assertRaises(Deferred):
            self._sup(_policy(stop=stop)).run([sys.executable, "-c", "raise SystemExit(7)"], 5)

    def test_supervisor_sigkill_takes_down_entire_scope(self):
        pidfile = self.dir / "pids"
        driver = (
            "import sys\nsys.path.insert(0, %r)\n"
            "from mosaicvm.runtime.contracts import ResourceBudget\n"
            "from mosaicvm.runtime.governor import LocalPolicy, WorkerSupervisor\n"
            "b=ResourceBudget(256*1024**2,0,0,2,1)\n"
            "pol=LocalPolicy(memory_high_bytes=200*1024**2,mem_available_floor_bytes=0,gpu_free_floor_bytes=0,psi_full_pct=100.0)\n"
            "WorkerSupervisor(b,reserve_bytes=0,n_emergency=10**6,sample_interval_s=0.1,policy=pol)"
            ".run([sys.executable,'-c',%r,%r,'60'],120)\n" % (str(REPO), FAMILY, str(pidfile)))
        sup = subprocess.Popen([sys.executable, "-c", driver], cwd=REPO,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        end = time.monotonic() + 15
        while time.monotonic() < end and not (pidfile.exists() and len(pidfile.read_text().split()) == 3):
            time.sleep(0.05)
        pids = list(map(int, pidfile.read_text().split()))
        self.assertTrue(all(_alive(p) for p in pids), "family must be alive before the kill")
        sup.kill()
        sup.wait()
        t0 = time.monotonic()
        self._assert_all_dead(within=5.0)
        self.assertLess(time.monotonic() - t0, 5.0)

    def test_cpu_quota_limits_busy_worker_tree(self):
        busy = ("import subprocess,sys,time\n"
                "k=[subprocess.Popen([sys.executable,'-c','while True: pass']) for _ in range(3)]\n"
                "time.sleep(4)")
        samples = []

        def on_sample(snap):
            samples.append(snap.epoch_s)

        sup = self._sup(_policy(quota=100))
        t0 = time.monotonic()
        rec = sup.run([sys.executable, "-c", busy], 30, on_sample=on_sample)
        wall = time.monotonic() - t0
        # Total CPU seconds consumed by the scope: read from the final cpu.stat sample.
        cg = Path(rec["readback"]["cgroup"])
        self.assertTrue(wall > 3)
        self.assertEqual(rec["readback"]["cpu.max"], "100000 100000")
        self.assertIn("cpu_usage_usec", rec)
        self.assertLess(rec["cpu_usage_usec"] / 1e6, 1.25 * wall)


class TestSwapRate(unittest.TestCase):
    def _pol(self):
        return LocalPolicy(memory_high_bytes=1, swapout_bytes_per_s=32 * MIB, swapout_window_s=5.0)

    def test_single_burst_is_not_sustained_but_steady_swapout_is(self):
        from mosaicvm.runtime.governor import _swap_rate_exceeded
        page = os.sysconf("SC_PAGE_SIZE")
        pages = lambda mib: mib * MIB // page
        # 133 MiB in one second, then flat for 6 s: average over the 5 s window is small.
        burst = [(float(t), 0 if t < 2 else pages(133)) for t in range(9)]
        self.assertFalse(_swap_rate_exceeded(burst, self._pol()))
        # 40 MiB/s for 7 s is sustained.
        steady = [(float(t), pages(40 * t)) for t in range(8)]
        self.assertTrue(_swap_rate_exceeded(steady, self._pol()))
        # Window not yet covered: no verdict.
        self.assertFalse(_swap_rate_exceeded(steady[:4], self._pol()))


@unittest.skipUnless(_user_manager(), "no working user systemd manager")
class TestReadbackRounding(unittest.TestCase):
    def test_unaligned_memory_limits_are_accepted_at_page_granularity(self):
        """Regression: memory.high=8200670412 B read back as 8200667136 B and fail-closed refused a valid scope."""
        pol = LocalPolicy(memory_high_bytes=200 * MIB + 1234, mem_available_floor_bytes=0, gpu_free_floor_bytes=0,
                          psi_full_pct=100.0)
        b = ResourceBudget(host_envelope_bytes=256 * MIB + 777, gpu_envelope_bytes=0, locked_staging_bytes=0,
                           cpu_cores=2, storage_qd=1)
        rec = WorkerSupervisor(b, reserve_bytes=0, n_emergency=10**6, sample_interval_s=0.1, policy=pol).run(
            [sys.executable, "-c", "import time; time.sleep(0.3)"], 20)
        self.assertEqual(rec["exit_code"], 0)
        page = os.sysconf("SC_PAGE_SIZE")
        self.assertLess(256 * MIB + 777 - int(rec["readback"]["memory.max"]), page)


class TestAdmission(unittest.TestCase):
    G = 1024**3

    def test_cap_is_min_of_request_and_headroom(self):
        from mosaicvm.runtime.governor import admit_local
        a = admit_local(30 * self.G, 10 * self.G)
        self.assertEqual(a["host_cap_bytes"], 10 * self.G)
        self.assertEqual(a["memory_high_bytes"], 8 * self.G)
        b = admit_local(18 * self.G, 10 * self.G)            # 18 - 10 headroom = 8 GiB
        self.assertEqual(b["host_cap_bytes"], 8 * self.G)

    def test_refuses_instead_of_shrinking(self):
        from mosaicvm.runtime.governor import admit_local
        with self.assertRaises(Deferred):
            admit_local(11 * self.G, 10 * self.G)            # cap 1 GiB < useful minimum
        with self.assertRaises(Deferred):
            admit_local(30 * self.G, int(9.4 * self.G), profile="full")    # 9.4 - 8 < 1.5 floor
        admit_local(30 * self.G, int(9.6 * self.G), profile="full")
        with self.assertRaises(Deferred):
            admit_local(30 * self.G, int(7.4 * self.G), profile="smoke")   # 7.4 - 6 < 1.5 floor
        admit_local(30 * self.G, int(7.6 * self.G), profile="smoke")


if __name__ == "__main__":
    unittest.main()
