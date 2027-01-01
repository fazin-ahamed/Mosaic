# Qwen4 Unified verification at 128K

**49.03 accepted decode tokens/s** on an RTX 3060 12 GB with 31 GiB of system RAM. The experimental worker used 3.784 GiB of peak cgroup memory and 7,716 MiB of sampled process VRAM in the timed run. The worker recorded zero swap. Five requests took 92.57 seconds including setup and cooling, or **12.19 visible output tokens/s**. The 100 tok/s goal remains open.

These results cover the DFlash2 development worker on one Linux machine. Studio 0.1.2 ships a separate DFlash2 implementation using the native Unified worker and a Q4_K_M draft. The results below apply only to the development worker, which uses separate draft files, placement priors and a saved context.

## What changed

A verifier block can select the same expert on multiple rows. Mosaic deduplicates missing experts during the routing pass. It preserves the previous order when assigning cache slots, then submits gate, up and down projection reads for up to four packets together. Every read must finish before CUDA can use the pointers. Unsupported or incomplete batches return to the buffered reader.

A second experiment keeps recently evicted packets in a bounded, unpinned FIFO. An entry is identified by layer and expert. A hit copies the original packed weights into a protected slot. Closing the model discards every entry. The supervisor still reserves memory for the desktop, the verifier workspace and file-backed pages.

| Configuration | Pinned bank | Extra cache | Decode reads¹ | Decode tok/s | With setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous buffered run](../artifacts/goal_loop/run-20270101-overlap/overlap-reference-proof/timing.json) | 2,131,697,664 B | 0 | 8.83 GB | 47.09 | 14.29 |
| [Batched direct reads](../artifacts/goal_loop/run-20270101-release/release-proof/verified.json) | 2,131,697,664 B | 0 | 8.82 GB | 45.94 | 15.26 |
| [Batched reads and eviction cache](../artifacts/goal_loop/run-20270101-release/release-victim-proof/verified.json) | 2,131,697,664 B | 768 MiB | 6.68 GB | 49.03 | 12.19 |

¹ Process read bytes during decode, in decimal GB. The extra cache served 4,739,096,576 bytes across prompt processing and decode combined. During decode, expert demand fell from 8.50 to 6.38 GB and cumulative expert callback time fell from 11.51 to 9.90 seconds relative to direct reads alone. Callback time overlaps GPU work. It cannot be subtracted from elapsed time to predict a speedup.

The fastest decode run spent longer in prompt setup and thermal waits. It also used more RAM. These are individual runs with different thermal conditions. A first audit of the larger cache hit a system swap-out stop. We excluded that attempt and repeated the full audit after pressure cleared. The completed audit peaked at 3.841 GiB. Both options remain off by default.

## What the test proves

- The 131,072-slot worker restored a synthetic 130,048-token prefix and processed fresh suffixes. The five prompts occupied 130,432 to 130,816 positions. Initial processing of all 130,048 prefix tokens is outside these measurements.
- The timed worker emitted 1,128 non-EOS tokens across archive, math, Python, recall and code requests. The decode numerator excludes the first token of each request, leaving 1,123 steps over 22.904 seconds. Setup-inclusive throughput uses all 1,128 tokens. Neither metric counts rejected tokens.
- The verifier accepted 747 of 1,061 proposals in 379 cycles. The [separate audit](../research/qwen4-35b-a3b/spec/verify_long.py) compared 1,131 token IDs including stops, visible text, stop reasons, routed experts, router weights and all recorded FP32 logit hashes with the independent width-one target. The timed run skipped logit hashing.
- Exact agreement in these five cases is limited to this reference and configuration. DFlash2 can differ from Balanced. We have no cross-platform parity measurement or general quality guarantee.
- At 100 tok/s this workload would need to finish the 1,123 decode steps in 11.23 seconds. It took 22.90 seconds. The earlier roughly 88 tok/s result used a different residency and workload budget.

## Repeat on the provisioned development machine

The [protocol](../artifacts/goal_loop/run-20270101-release/PROTOCOL.md) fixes the cache cap, timing convention and evidence gate. Run commands one at a time on an idle machine. Each tag must be new. The guard can refuse a run if memory or temperature leaves too little headroom.

```sh
runner=research/qwen4-35b-a3b/spec/run.sh
export MOSAIC_VICTIM_MIB=768
bash "$runner" release-new-audit --shared 131072 bench --archive --modes audit --cache-mib 2038
bash "$runner" release-new-time --shared 131072 bench --archive --modes timed --cache-mib 2038
bash "$runner" release-new-check verify_long long release-new-audit release-new-time
```

For a direct-read control, unset `MOSAIC_VICTIM_MIB` and set `MOSAIC_EXPERT_AIO=1`. The two build manifests record the [direct](../artifacts/goal_loop/run-20270101-release/release-io1/build.json) and [eviction-cache](../artifacts/goal_loop/run-20270101-release/release-io3/build.json) library hashes. A run with a reduced bank or eviction cache needs a separate comparison.
