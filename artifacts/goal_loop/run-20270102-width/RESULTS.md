# Results, 2027-01-02

Qwen4-35B-A3B MSC Unified, RTX 3060 12 GiB, 31 GiB RAM, one greedy stream, five prompts on a restored synthetic
130,048-token prefix, 1,123 visible decode steps. Cost $0. 100 tok/s was not reached.

## Measured at 128K

Every row returned the same tokens, routes and routing weights as the width-one reference (`stableSerial`).

| Run | GPU limit | tok/s | Peak VRAM MiB | Peak worker RAM GiB | SSD reads GB |
| --- | --- | ---: | ---: | ---: | ---: |
| live128-A1, the shipped rule before this work | 8 GiB | 35.82 | 7,494 | 3.06 | 13.60 |
| f8 | 8 GiB | 74.72 | 7,600 | 4.86 | 2.77 |
| r8c, final defaults | 8 GiB | 69.36 | 7,600 | 4.25 | 4.33 |
| f6b | 6 GiB | 55.45 | 6,118 | 4.81 | 7.63 |
| r6c, final defaults | 6 GiB | 45.42 | 6,054 | 4.53 | 9.40 |
| r6b, 12.5 GiB desktop reserve | 6 GiB | 43.00 | 6,048 | 3.62 | 15.96 |
| r6, released 2.2 GiB of RAM cache mid-run | 6 GiB | 28.61 | 6,030 | 4.58 | 22.33 |
| e7auto, earlier build, 3,887 MiB GPU bank | 8 GiB | 84.68 | 8,064 | 4.39 | 2.46 |

- `a21` (6 GiB, full audit): all tokens, routes, routing weights and FP32 logit hashes equal the reference on all five prompts.
  The 8 GiB runs use the same libraries, but their logits were not hashed.
- Speed follows free RAM. The same build gave 43 to 55 tok/s at 6 GiB and 69 to 75 at 8 GiB on a desktop whose swap was 94% full.
- RAM use rose against the shipped rule (3.06 to about 4.2-4.9 GiB). VRAM fell only with the 6 GiB limit.

## Measured at 8K (22 requests, 2,742 steps, tokens equal)

| Run | tok/s | Peak VRAM MiB |
| --- | ---: | ---: |
| k8old, previous engine | 62.68 | 6,918 |
| k8w8b, new engine, 8 GiB limit | 70.28 | 7,206 |
| k8w6, new engine, 6 GiB limit, first 16 requests only | 57.8 (previous engine on the same 16: 60.0) | 5,984 |

`k8w6` was stopped by the memory guard after 16 requests.

## What changed

1. Blocks of up to eight rows with margin 1.5, one recorded graph per width, weights shared by all rows.
2. Each expert is one contiguous packet on the drive (`repack.py`, 8.7 GiB extra disk), read in eight direct parts.
3. An expert that has to be copied for a block anyway trades places with a cold GPU expert during that copy (`promote.cuh`).
4. Packed draft at 128K, a 6 GiB device limit, and a smaller starting RAM bank so a small dip does not trigger the large release.

## Tried and rejected

- Early copies ("foresight"): guess a layer's experts before its mixer and copy them meanwhile. Exact (`h10audit`, `a16`), but no gain.
  Kernel copies slow the mixer down. Copy-engine copies do not, but the mixer lasts only about 0.2 ms, so 1-2 copies fit, about half of them
  wrong, and the guess costs about as much as it saves. Traces: t19on 40.8 against t19off 39.7 ms GPU work per cycle; s19on 40.9 against
  s19off 38.6. Sources in `foresight/`. Copies only overlapped after CUDA_DEVICE_MAX_CONNECTIONS=32; with the default they queued behind
  other streams. That setting alone was not shown to help (`f6c` was stopped), so it is not used.
- KV cache in RAM (`h6kv`): 31.10 tok/s.
- h10/h10off/h10c4: thermal pauses, no usable comparison. h7auto: 63.61, its last prompt was disturbed.

## Stopped or failed runs

Guard stops (memory pressure or swap-out, mostly other programs on this PC): l7, h9, probeB, p10on, p17, a20b, a20c, f6, f6c, k8w6, r8b.
p13 was refused at admission. p18c and p18d hit an eviction check in the early-copy code (fixed, then dropped).
a20 to a20d: my error (two of them were also guard stops), CPU and GPU sides of `promote` disagreed on a list length; fixed by sharing `plan.h`. k8w8: GPU bank above the 4,860 MiB limit; clamped.

## Simulated / Projected

- Replay: early copies could cut waiting from 79 to 26 MiB per block if all eight guesses arrived in time. They do not.
- Shrinking the long-context index could free about 170 MiB more VRAM. Not built: it changes the saved-session format.

## Not tested

A fresh 128K prefill, other GPUs, Windows and macOS with this engine, 128K quality beyond these five prompts.
