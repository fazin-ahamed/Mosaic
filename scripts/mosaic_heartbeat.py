#!/usr/bin/env python3
"""Low-overhead desktop-responsiveness proxy (NOT compositor frame pacing).

Every 10 ms it sleeps and records the oversleep (scheduler latency seen by an
ordinary nice-0 process) and, every second, the wall time of a tiny
/proc/pressure read. Every --window seconds it appends one JSON line with
p50/p99/max oversleep in ms plus PSI cpu/io/memory some avg10.
No torch, no CUDA. Stops on SIGTERM/SIGINT or when --seconds elapses.
"""
import argparse
import json
import signal
import time
from pathlib import Path

stop = False


def _stop(*_):
    global stop
    stop = True


def psi(name):
    try:
        line = Path(f"/proc/pressure/{name}").read_text().splitlines()[0]
        return float(line.split("avg10=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        return -1.0


def pct(v, p):
    return v[min(len(v) - 1, int(p * len(v)))] if v else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=3600.0)
    ap.add_argument("--tick-ms", type=float, default=10.0)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tick = a.tick_ms / 1000
    t_end = time.monotonic() + a.seconds
    with a.out.open("x") as f:
        win_start = time.monotonic()
        over = []
        while not stop and time.monotonic() < t_end:
            t0 = time.monotonic()
            time.sleep(tick)
            over.append((time.monotonic() - t0 - tick) * 1000)
            if time.monotonic() - win_start >= a.window:
                over.sort()
                f.write(json.dumps({
                    "t": time.time(), "n": len(over),
                    "oversleep_ms_p50": round(pct(over, .5), 3),
                    "oversleep_ms_p99": round(pct(over, .99), 3),
                    "oversleep_ms_max": round(over[-1], 3),
                    "psi_cpu_some10": psi("cpu"), "psi_io_some10": psi("io"),
                    "psi_mem_some10": psi("memory")}) + "\n")
                f.flush()
                over = []
                win_start = time.monotonic()


if __name__ == "__main__":
    main()
