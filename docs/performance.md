# Qwen4 Unified verification

## Eight-row verifier at 128K, Studio 0.3.0 development worker

**69 to 75 visible decode tokens/s** with an 8 GiB GPU limit and **45 to 55** with 6 GiB, on one RTX 3060 12 GiB with 31 GiB of system RAM. The previous verifier reached 35.8. The 100 tokens/s goal remains open.

| Five restored 128K prompts, greedy | Previous | 8 GiB limit, two runs | 6 GiB limit, two runs |
| --- | ---: | ---: | ---: |
| Visible decode tokens/s | 35.82 | 69.36, 74.72 | 45.42, 55.45 |
| Peak worker VRAM | 7,494 MiB | 7,600 MiB | 6,054, 6,118 MiB |
| Peak charged worker RAM | 3.06 GiB | 4.25, 4.86 GiB | 4.53, 4.81 GiB |
| Reads from the drive | 13.60 GB | 4.33, 2.77 GB | 9.40, 7.63 GB |

The prompts continue a restored synthetic 130,048-token prefix. Its first processing is outside these numbers. Every run produced the same tokens, routes and routing weights as the width-one reference over 1,123 decode steps. A separate audit at 6 GiB also matched every FP32 logit hash. This covers five prompts on one machine.

The new worker uses more RAM than the previous one. Speed depends on how much is free. In one 6 GiB run another program took memory, the worker gave up 2.2 GiB of its cache, and the rate fell to 28.6 tokens/s.

At 8K, the 22-request workload below ran at 70.3 tokens/s and 7,206 MiB. The adaptive worker repeated the same day reached 62.7 and 6,918 MiB. A 6 GiB run stopped under memory pressure after 16 requests, at 57.8 tokens/s and 5,984 MiB against 60.0 for the adaptive worker on those requests.

Four changes account for this. A step verifies up to eight tokens, and the rows share each weight read. Each expert is stored once more as one contiguous block, which takes 8.7 GiB of extra disk space and is optional. An expert copied to the GPU for a step trades places with a rarely used one during that copy. The draft model uses its packed format at 128K. The [results file](../artifacts/goal_loop/run-20270102-width/RESULTS.md) lists every run, including the rejected ideas and stopped runs.

To provision the blocks, run `research/qwen4-35b-a3b/spec/repack.py` on the verified pair. The worker reads the original files if they are missing.

## Adaptive 8K development worker

**48.70 visible decode tokens/s** on one RTX 3060 12 GiB with 31.14 GiB of system RAM. The 22 requests included 14 distinct prompts and eight repeats. The run took 56.31 seconds to decode 2,742 visible steps. Exceeding 100 tokens/s would require fewer than 27.42 seconds on this workload.

| Qwen4 Unified, single-stream greedy | [Earlier packed draft](../artifacts/goal_loop/run-20270102-cache-lab/q8proof/audit.json) | [Adaptive placement and verification](../artifacts/goal_loop/run-20270102-auto/proof/audit.json) |
| --- | ---: | ---: |
| Host ceiling requested | 4 GiB | 6 GiB |
| Peak charged worker RAM | 2.768 GiB | 3.254 GiB |
| Sampled process VRAM | 7,426 MiB | 7,214 MiB |
| Worker swap | 0 | 0 |
| Decode expert misses | 18.01 GB | 12.99 GB |
| Process reads across requests | 44.82 GB | 36.00 GB |
| Target rows discarded | 1,551 | 1,449 |
| Visible decode tokens/s | 43.89 | 48.70 |
| Tokens/s including prompt work and first tokens | 21.43 | 23.13 |

The adaptive run moved 213 MiB of expert packets to the host and used a 2,043 MiB host cache under a 2,048 MiB test ceiling. Studio sizes it from available memory at launch. The timed run accepted 1,544 of 2,993 guesses. It processed 4,195 target rows in 1,202 cycles. Time in storage callbacks fell from 25.16 to 18.95 seconds. These callbacks can overlap GPU work. The request rate includes cooling waits during requests and excludes worker initialization. The full worker lifetime was 125.21 seconds. Different RAM limits, desktop activity and cooling affect the comparison.

The [audit](../research/qwen4-35b-a3b/spec/audit.py) compared all 2,768 generated IDs, text, stop reasons, routes and routing weights with the same backend at width one. The separate diagnostic run also matched the FP32 logit hashes. The independent Balanced profile produced different responses on 20 of 22 requests. These results cover the tested greedy prompts only. An earlier combined run hit the memory pressure stop and was excluded.

Studio 0.1.3 checks the local runtime before selecting the packed DFlash2 path. Only the speculative feed-forward layers use the new Q8 CUDA kernel. A full-vocabulary target still authorizes each token. Failed guesses discard their speculative state. After costly misses and rollbacks, the proposer tries fewer tokens at once. It retries the full width every eight blocks. The controller resets for each request.

The 8K placement policy reserves room for the desktop, non-cache memory and prompt scratch before sizing its expert bank. When the remaining bank budget exceeds 1,408 MiB it can move one third of the extra space, up to 512 MiB, from GPU storage to host storage. It transfers the lowest-ranked resident experts first. More host slots keep other experts off the SSD. Each slot retains the original bytes for all three projections. Actual placement depends on the RAM limit, available memory, pressure and GPU headroom.

The private 8K CUDA overlay needs locally built libraries and verified model files. The portable installers use the separate Q4_K_M proposer. The benchmark results for one path do not predict throughput for the other.

The installed pair has [no Q4_0 tensors](../artifacts/goal_loop/run-20270102-auto/formats/compatibility.json). Its routed projections use IQ2 and IQ3 formats. The Weft AVX2 kernel from the 350K follow-up requires Q4_0 matrices and Q8_0 activations. Requantizing the experts would change the reference. Similarly, the canonical Q8 upgrade method requires a byte-matched base. The Q8 lookup tensor alone cannot serve as that base.

### Repeat the 8K test on a provisioned checkout

Use fresh names on every run. The guard admits one worker at a time. The original reference was captured separately with width one. A new comparison can generate its own reference. Reject a comparison if diagnostic and timed runs assign different slots.

```sh
runner=research/qwen4-35b-a3b/spec/run.sh
export MOSAIC_STUDIO_SESSION=1 MOSAIC_EXPERT_AIO=1 MOSAIC_AUTO_CACHE=1 MOSAIC_AUTO_WIDTH=1
bash "$runner" adaptive-ref --shared 8192 bench --modes serial --cache-mib 2048
bash "$runner" adaptive-logits --shared 8192 bench --packed-draft --modes audit --cache-mib 2048
bash "$runner" adaptive-timing --shared 8192 bench --packed-draft --modes timed --cache-mib 2048
bash "$runner" adaptive-result audit adaptive-ref adaptive-logits adaptive-timing
MOSAIC_PACKED_DRAFT=1 bash "$runner" adaptive-width --shared 8192 compare_width
```

## Restored 128K verification

**49.03 accepted decode tokens/s** on an RTX 3060 12 GB with 31 GiB of system RAM. The experimental worker used 3.784 GiB of peak cgroup memory and 7,716 MiB of sampled process VRAM in the timed run. The worker recorded zero swap. Five requests took 92.57 seconds including setup and cooling, or **12.19 visible output tokens/s**. The 100 tok/s goal remains open.

These results cover the DFlash2 development worker on one Linux machine. Studio 0.1.2 ships a separate DFlash2 implementation using the native Unified worker and a Q4_K_M draft. The results below apply only to the development worker, which uses separate draft files, placement priors and a saved context.

### What changed

A verifier block can select the same expert on multiple rows. Mosaic deduplicates missing experts during the routing pass. It preserves the previous order when assigning cache slots, then submits gate, up and down projection reads for up to four packets together. Every read must finish before CUDA can use the pointers. Unsupported or incomplete batches return to the buffered reader.

A second experiment keeps recently evicted packets in a bounded, unpinned FIFO. An entry is identified by layer and expert. A hit copies the original packed weights into a protected slot. Closing the model discards every entry. The supervisor still reserves memory for the desktop, the verifier workspace and file-backed pages.

| Configuration | Pinned bank | Extra cache | Decode reads¹ | Decode tok/s | With setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous buffered run](../artifacts/goal_loop/run-20270101-overlap/overlap-reference-proof/timing.json) | 2,131,697,664 B | 0 | 8.83 GB | 47.09 | 14.29 |
| [Batched direct reads](../artifacts/goal_loop/run-20270101-release/release-proof/verified.json) | 2,131,697,664 B | 0 | 8.82 GB | 45.94 | 15.26 |
| [Batched reads and eviction cache](../artifacts/goal_loop/run-20270101-release/release-victim-proof/verified.json) | 2,131,697,664 B | 768 MiB | 6.68 GB | 49.03 | 12.19 |

¹ Process read bytes during decode, in decimal GB. The extra cache served 4,739,096,576 bytes across prompt processing and decode combined. During decode, expert demand fell from 8.50 to 6.38 GB and cumulative expert callback time fell from 11.51 to 9.90 seconds relative to direct reads alone. Callback time overlaps GPU work. It cannot be subtracted from elapsed time to predict a speedup.

The fastest decode run spent longer in prompt setup and thermal waits. It also used more RAM. These are individual runs with different thermal conditions. A first audit of the larger cache hit a system swap-out stop. We excluded that attempt and repeated the full audit after pressure cleared. The completed audit peaked at 3.841 GiB. Both options remain off by default.

### What the 128K test proves

- The 131,072-slot worker restored a synthetic 130,048-token prefix and processed fresh suffixes. The five prompts occupied 130,432 to 130,816 positions. Initial processing of all 130,048 prefix tokens is outside these measurements.
- The timed worker emitted 1,128 non-EOS tokens across archive, math, Python, recall and code requests. The decode numerator excludes the first token of each request, leaving 1,123 steps over 22.904 seconds. Setup-inclusive throughput uses all 1,128 tokens. Neither metric counts rejected tokens.
- The verifier accepted 747 of 1,061 proposals in 379 cycles. The [separate audit](../research/qwen4-35b-a3b/spec/verify_long.py) compared 1,131 token IDs including stops, visible text, stop reasons, routed experts, router weights and all recorded FP32 logit hashes with the independent width-one target. The timed run skipped logit hashing.
- Exact agreement in these five cases is limited to this reference and configuration. DFlash2 can differ from Balanced. We have no cross-platform parity measurement or general quality guarantee.
- At 100 tok/s this workload would need to finish the 1,123 decode steps in 11.23 seconds. It took 22.90 seconds. The earlier roughly 88 tok/s result used a different residency and workload budget.

### Repeat the 128K test on the provisioned development machine

The [protocol](../artifacts/goal_loop/run-20270101-release/PROTOCOL.md) fixes the cache cap, timing convention and evidence gate. Run commands one at a time on an idle machine. Each tag must be new. The guard can refuse a run if memory or temperature leaves too little headroom.

```sh
runner=research/qwen4-35b-a3b/spec/run.sh
unset MOSAIC_AUTO_WIDTH MOSAIC_AUTO_CACHE MOSAIC_STUDIO_SESSION MOSAIC_EXPERT_AIO
export MOSAIC_VICTIM_MIB=768
bash "$runner" release-new-audit --shared 131072 bench --archive --modes audit --cache-mib 2038
bash "$runner" release-new-time --shared 131072 bench --archive --modes timed --cache-mib 2038
bash "$runner" release-new-check verify_long long release-new-audit release-new-time
```

For a direct-read control, unset `MOSAIC_VICTIM_MIB` and set `MOSAIC_EXPERT_AIO=1`. The two build manifests record the [direct](../artifacts/goal_loop/run-20270101-release/release-io1/build.json) and [eviction-cache](../artifacts/goal_loop/run-20270101-release/release-io3/build.json) library hashes. A run with a reduced bank or eviction cache needs a separate comparison.
