# Release candidate at 128K, 8 GiB and 6 GiB (preregistered 2027-01-02)

Engine: width-build20 (per-width graphs, packets, swap while copying, no early copies).
Early copies are dropped: two traced pairs showed no net gain (t19on/t19off, s19on/s19off).

Runs, same five prompts, margin 1.5, packed drafter, `--archive` (restored synthetic 130,048-token prefix):

1. `a20`: audit, five prompts, 6 GiB limit. Gate: every token, route and logit equals stableSerial.
2. `f8`: timed, 8 GiB limit. `f6`: timed, 6 GiB limit (worker VRAM must stay at or under 6,144 MiB at every sample).
3. `f8c`, `f6c`: the same with CUDA_DEVICE_MAX_CONNECTIONS=32. Keep the setting only if both are faster.

Report pooled tok/s, VRAM peak, RAM peak and bytes read. Runs disturbed by a guard stop, a released bank or cooling
pauses are reported as such and may be repeated once; both results are listed.
