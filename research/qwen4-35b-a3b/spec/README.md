# DFlash2 in Mosaic Studio

Choose **My models → Qwen4 35B A3B**, select **8K** or **128K**, then choose **DFlash2 → Open chat**. Studio starts a private loopback worker with a short-lived bearer token and releases it on unload. The model and chat data stay local. This is an optional Linux x86-64 sm_86 profile for this checkout's verified Qwen4 Unified pair. Balanced stays selected by default. Tool calls use Balanced. DFlash2 serves one greedy text conversation at a time and rebuilds the context for each turn. The 8,192 or 131,072 positions include the formatted history and the requested reply.

## How it works

The [draft](../budget45/speculative.py) searches 65,536 token IDs. It can offer up to three IDs, shorten a proposal at low confidence or suggest a continuation from the current reply. The native Qwen4 target checks the full 248,320-ID vocabulary. The verifier keeps the matching prefix plus its own next decision, trims rejected state and checks the committed position before streaming. Only committed input features enter draft history. The first sample comes directly from target prefill.

The [native overlay](build.py) keeps the original packed experts. It uses Ora's per-layer placement with an extra 20 GPU slots in each layer at 8K. The pinned bank holds only the remaining experts. Eight-expert reads, 8 MiB staging, a lazy target input table and a file-backed draft predecessor table reduce transient RAM. Placement changes move complete packets. The supervisor, checkpoint page-cache sweeper, temperature limits, GPU sampling and zero worker swap remain enabled.

## Eight-row verifier

Studio uses the [wide worker](wide.py) when `width-build21` is present in `artifacts/goal_loop/run-20270102-width`. Set `MOSAIC_WIDE=0` to return to the earlier verifier. A step checks up to seven offered tokens, and its rows share each weight read. An expert streamed for a step can [trade places](promote.cuh) with a rarely used GPU expert during that copy.

The GPU limit is 6 GiB by default. Studio's 8 GB setting, or `--more-vram` on the command line, raises it when 9.5 GiB is free. For guarded runs, `MOSAIC_VRAM_MIB` takes 6144, or 4096 at 8K only.

[repack.py](repack.py) stores each expert as one contiguous block, which shortens reads at 128K. It writes 8.7 GiB, checks the copy and pauses while the drive is hot. The worker reads the original files if the blocks are missing. See the [measurements](../../../artifacts/goal_loop/run-20270102-width/RESULTS.md).

```bash
mkdir -p artifacts/goal_loop/run-20270102-width/packets
python research/qwen4-35b-a3b/spec/repack.py artifacts/goal_loop/run-20270102-width/packets/experts.pkt
```

## Automatic expert placement

In Studio's paged 8K session, the host cache can shrink to a 512 MiB ceiling after admission when little RAM is immediately free. The cap includes a shared scratch area large enough for all missing experts in any one prefill layer. Smaller placements preserve the target, but can require more SSD reads. The original admission reserve and 128K minimum still apply. The worker checks for swap bursts, Linux memory stalls and sharp drops in available RAM before uploads and between committed blocks. Pauses last at most four seconds per check. The external supervisor can still stop a session.

Studio chooses the [bounded placement](placement.py) at 128K and when the regular 8K placement does not fit. It reserves 1,360 MiB of the worker's MemoryHigh for non-cache costs. Admission requires room for at least a 768 MiB budget. The allocated bytes are rounded down to fit whole packets. With the 8 GiB GPU envelope the 128K profile trades 36 device slots per layer for long-context buffers relative to paged 8K. The 6 GiB profile has a 3,840 MiB host cache ceiling with the eight-row verifier and 3,200 MiB with earlier ones.

The planner checks immediately free memory separately. With at least 1.5 GiB free and ten-second full memory pressure at or below 0.1%, it can also count one fifth of estimated clean inactive file cache, up to 2 GiB. It subtracts mapped, dirty and writeback memory from that estimate. This cannot raise MemoryHigh or the allowance based on current MemAvailable.

The host planner leaves up to 512 MiB of additional room for file-backed pages before adding slots beyond the minimum. The GPU placement also depends on free VRAM. Below 9.5 GiB free, Studio requests the supervisor's smaller 6 GiB envelope. The worker reads the assigned cap, cuts device slots to leave room for other applications, and stops if its sampled GPU allocation exceeds the cap. Use `--compact` in place of `--paged` with `run.sh` to test that smaller envelope directly.

After routing, the [loader](cache.h) reads missing projections from the verified GGUF. It protects the current block and shares one overflow allocation between successive layers. The worker checks available RAM and VRAM again after cooling. Layers with every expert loaded bypass the CPU lookup callback during decode. The verifier still evaluates all eight selected experts. Each run records its actual placement in `storage.json`.

At 128K, Studio uses the [pipelined worker](lowmem.py) with the [CUDA dispatcher](cuda_cache.py). The verified libraries live in `run-20270101-native/build2/work` and `run-20270101-native/gpu1/work` under `artifacts/goal_loop`. Paged 8K keeps `run-20270101-prefetch/build2/work` and `run-20270101-spec128/gpu/work`. Use `--pipeline 131072` to run the previous verifier or `--paged 131072` to run the older control from the benchmark harness.

For verification blocks of two to four rows, a CUDA event publishes the router result to the host callback on a second stream. The compute stream handles available experts and the shared projection immediately. It waits for the callback before replacing the lookup table and running only the missing slots. Each slot keeps its original output position. Layers with fewer than 32 host slots use the original ordered path to prevent overlap with temporary spill reuse. The graph reads pooled Q8 keys by cell ID for supported shapes and keeps the original gather for larger batches.

The shared worker also reserves the 1,360 MiB worker allowance and 1,536 MiB of desktop space from immediately free RAM before growing beyond the 768 MiB host bank minimum. It computes eviction order once per group of misses. The prompt, verification and post-commit exchange stages share one GPU scratch region. See the [verified measurements](../../../artifacts/goal_loop/run-20270101-native/RESULTS.md).

The prompt can need 256 different experts per layer. During decode, a four-row verification block can request at most 32. The loader reserves room for all of those misses before borrowing any unused prompt space for extra cached packets. It drops temporary entries by their current addresses before the next prompt. `borrowed_bytes` measures this reuse within the existing allocation. It is already included in the host budget.

## Optional packed draft on Linux

For the local RTX 3060 checkout, start `MOSAIC_PACKED_DRAFT=1 ./studio/Mosaic` from the repository root. Select the verified Unified pair, DFlash2, 8K context and a 4 GiB RAM limit to use the paged path. Restart without the variable to restore the original profile. The full-residency and long-context workers keep their usual draft.

The [CUDA kernel](../budget45/draft_q8.cuh) packs the five draft feed-forward layers into signed 8-bit blocks of 128 values with a separate FP32 scale. It reuses the ingest buffer for packing and shares quantized activations between the gate and up projections. The original Unified weights and target verification decide each token. This profile also selects the shared verifier and batched direct reads, with buffered fallback on unsupported filesystems. The packed library and the verifier are pinned by digest. See the [local measurements](../../../artifacts/goal_loop/run-20270102-cache-lab/RESULTS.md).

With the private build dependencies installed, use the following guarded commands. The worker expects the verified `q8build/draft.so` in `artifacts/goal_loop/run-20270102-cache-lab`. Build into a fresh directory for local testing. A different binary digest needs separate verification before use.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" q8Rebuild packed_draft
MOSAIC_STUDIO_SESSION=1 MOSAIC_EXPERT_AIO=1 bash "$S/run.sh" q8Check --shared 8192 bench --packed-draft --modes audit
MOSAIC_STUDIO_SESSION=1 MOSAIC_EXPERT_AIO=1 bash "$S/run.sh" q8Speed --shared 8192 bench --packed-draft --modes timed
bash "$S/run.sh" q8Proof audit serial1 q8Check q8Speed
```

## Test the 4 GiB verifier budget

On the local RTX 3060 build, `--four` runs the packed 8K Unified worker under the supervisor with a 6 GiB host maximum. The worker limits its GPU expert bank to 1,248 MiB, monitors process VRAM and exits on a sample above 4,096 MiB. The original GPU admission checks still apply. This is a process budget on a larger card. A physical 4 GiB board needs separate qualification.

The smaller bank uses a draft margin of 0.85 to reduce work on unlikely continuations. The target still verifies every emitted token. The eight-row verifier uses 1.5 on its larger profiles, and earlier verifiers use 0.15. Use `--margin .15` for a same-placement control.

Use fresh tags for each run. The RAM cache may shrink if other applications need memory. The audit collects full logit hashes, so measure speed in a separate timed pass.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" four-speed --four --count 3 --modes timed --cache-mib 2560
bash "$S/run.sh" four-check --four --count 3 --modes audit --cache-mib 2560
```

## Local requirements

The app expects the prebuilt native overlay in `artifacts/goal_loop/run-20270101-spec/build2`, the [original native objects and CUDA libraries](../frontier/refresh/dflash120/README.md), the two exact93 GGUF files, all seven draft files and the residency prior. [Worker validation](worker.py) checks the pinned build manifest, library hashes and local file identities from the Ora inventory before loading. A new checkout needs the matching native build and verified file inventory. A copied or rebuilt library can have a different digest. Requalify it before changing the pins or the Studio answer hashes.

## Reproduce

Run from the repository root. Use fresh names for each guarded run. Keep one worker active at a time. The Studio command launches its own supervisor.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" unitNew tests
bash "$S/run.sh" chatNew check_chat
bash "$S/run.sh" serialNew bench --modes serial
bash "$S/run.sh" specNew bench --modes audit timed
bash "$S/run.sh" checkNew audit serialNew specNew
./studio/Mosaic --benchmark research/qwen4-35b-a3b/frontier/refresh/exact93 --dflash
```

The first decode pass records per-step FP32 logit hashes for comparison with width one. The timed pass skips those copies. Both check the IDs, text, stop, selected experts and routing weights. The app verifies the same 22 requests against [serial answer digests](../../../studio/benchmarks/dflash.json) and checks one separate streamed reply. No reference answers are used by the draft or verifier. The two target runtimes can give different answers on the same weights and prompt.

## Long-context procedure

The five long requests each fork a saved 130,048-token synthetic prefix and process a new suffix. The harness checks the full prompt hashes against the original benchmark. It requires the original archive and serial receipts. The CLI `--128k` test below checks Studio on short prompts with long-context capacity.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" longAuditNew --shared 131072 bench --archive --modes audit
bash "$S/run.sh" longTimeNew --shared 131072 bench --archive --modes timed
bash "$S/run.sh" longCheckNew verify_long long longAuditNew longTimeNew
./studio/Mosaic --benchmark research/qwen4-35b-a3b/frontier/refresh/exact93 --dflash --128k
```

The [verifier report](../../../artifacts/goal_loop/run-20270101-verifier/RESULTS.md) includes the matched runs. Use `--cache-mib 2304` on both benchmark commands to reproduce the smaller cache ceiling. Check the actual allocations in the two storage receipts. CUDA profiling requires the local CUPTI helper and a single archive case. The verification script excludes instrumented runs from timing reports.

```bash
bash "$S/run.sh" traceNew --shared 131072 bench --archive --count 1 --modes timed --trace-gpu
bash "$S/run.sh" profileNew profile_gpu traceNew
```

To exercise the resident lookup without enough memory for every layer, the [mixed audit](check_mixed.py) reallocates the same host budget to fill one layer of each packet size. It checks the first archive request only. Its layout is for correctness testing and never selected by Studio.

```bash
bash "$S/run.sh" mixedNew --shared 131072 check_mixed
bash "$S/run.sh" mixedCheckNew verify_long long-probe mixedNew
```

## Density and cache diagnostics

The [lossless screen](measure_bpw.py) requires the local `zstd` executable. It reads four expert triplets per layer and checks that the decoded bytes are identical. It leaves the GGUF files untouched. To compare the new cache against its predecessor, run each command once with fresh tags. The extra cache limit only lowers the automatic budget. Check both storage receipts for identical host and device allocations before comparing timings.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" densityNew measure_bpw
bash "$S/run.sh" beforeNew --paged 131072 bench --archive --count 1 --modes timed --cache-mib 2304 --no-recycle
bash "$S/run.sh" afterNew --paged 131072 bench --archive --count 1 --modes timed --cache-mib 2304 --recycle
bash "$S/run.sh" resetNew --paged 131072 bench --archive --count 2 --modes audit --cache-mib 2304 --recycle
bash "$S/run.sh" resetCheckNew verify_long long-reset resetNew afterNew
```

For the five-request comparison at the same ceiling, add `--cache-mib 2304` to both archive benchmark commands under Long-context procedure. Keep all five requests in each pass. To measure the first request under the smaller GPU envelope, use the same two-request audit from above as a reference.

```bash
bash "$S/run.sh" smallNew --compact 131072 bench --archive --count 1 --modes timed --cache-mib 768
bash "$S/run.sh" smallCheckNew verify_long long-reset resetNew smallNew
```

See the [original 8K results](../../../artifacts/goal_loop/run-20270101-spec/RESULTS.md), [smaller-cache results](../../../artifacts/goal_loop/run-20270101-spec128/RESULTS.md), [automatic placement results](../../../artifacts/goal_loop/run-20270101-resident/RESULTS.md) and [density and memory reuse results](../../../artifacts/goal_loop/run-20270101-density/RESULTS.md).

## Experimental combined worker

In this checkout, launch `MOSAIC_COMBINED=1 ./studio/Mosaic` and choose DFlash2 at 128K. The verified pair, CUDA worker and guard are required. The width-one target still decides every output. The 8K profile and Balanced stay unchanged.

Set `MOSAIC_HOST_CACHE_MIB=1792` to limit pinned expert packets in Studio on a busy host. The minimum is 768 MiB. This upper bound only applies to paged workers. It cannot increase the automatic allowance and it excludes other worker memory. A smaller cache usually increases disk reads.

The [CUDA selector](../budget45/draft_top.cuh) keeps 16 candidates per row in descending score order, breaking ties by ascending token ID, before CPU edge scoring. [Suffix lookup](../frontier/refresh/publish/mlx/continuation.py) indexes only the current prompt tail and committed output. It can skip a draft call or offer a continuation after a neural prefix. [Host placement](placement.py) allocates pinned packets by the existing expert prior while retaining room for the largest prompt spill.

For individual tests, set `MOSAIC_DRAFT_TOP`, `MOSAIC_CONTINUATION` or `MOSAIC_BALANCE_HOST` to 0 or 1. The benchmark equivalents are `--draft-top`, `--continuation` and `--balance-host` with corresponding `--no-*` options. Library verification fails closed. Build a separate library with `bash research/qwen4-35b-a3b/spec/run.sh overlap-new-build draft_top` and check the sort tests before changing the pinned artifact path and digest in worker.py. [Measured results](../../../artifacts/goal_loop/run-20270101-overlap/RESULTS.md)

## Predictive expert reads

Studio uses the revised retention policy for paged DFlash2. Early reads are opt-in because the [matched comparison](../../../artifacts/goal_loop/run-20270101-prefetch/RESULTS.md) was slightly faster with them disabled. Launch a new Studio process with `MOSAIC_PREFETCH=1 ./studio/Mosaic` to enable them. Select Qwen4 Unified, 128K and DFlash2. A normal launch restores demand-only loading. The worker records the selected mode in `storage.json` under `expert_prefetch`. Balanced and fully resident 8K profiles are unchanged.

The [predictor](predict.h) remembers up to 4,096 token patterns in a direct-mapped table. Each entry holds the preceding token, the original eight choices per layer and a mask of choices that repeated. Only prefill and accepted input rows update the table. All tags reset at each prompt. The draft can query the table with its proposed tokens. The loader ignores cached experts and favors stable choices and matching token pairs. It requests at most one missing packet for the next nonresident layer through Linux file advice. No speculative worker thread, GPU kernel, pinned buffer or new copy of the weights is required.

The real router still selects every expert. Hints cannot publish a weight pointer or evict another packet. The demand path checks every read, including those after a failed hint. Where a preceding route is available, at least six choices must match during decode. Prefill requires four matches and three votes from this chunk. Unused hints can request at most 2 MiB plus 1% of the bytes missed in each phase per request. Filesystem readahead and cached pages can change physical I/O. A separate prompt policy prefers packets used repeatedly in recent input chunks. During decode, moving a host packet onto the GPU now requires overcoming a two-use bonus for keeping the resident packet.

To isolate the predictor, compare both modes of the new library. Keep the same placement and original serial receipts. The benchmark logs per-process reads and samples GPU-wide activity, including other applications. A successful hint means the packet was needed by the next router. The OS may still have been reading it.

```bash
S=research/qwen4-35b-a3b/spec
bash "$S/run.sh" hintAudit --paged 131072 bench --archive --cache-mib 2304 --modes audit --prefetch
bash "$S/run.sh" hintOn --paged 131072 bench --archive --cache-mib 2304 --modes timed --prefetch
bash "$S/run.sh" hintOff --paged 131072 bench --archive --cache-mib 2304 --modes timed --no-prefetch
bash "$S/run.sh" verifyOn verify_long long hintAudit hintOn
bash "$S/run.sh" verifyOff verify_long long hintAudit hintOff
```

To test shorter drafts under SSD pressure, add `--margin .75` to a timed command with `--no-prefetch`. The cutoff only affects how many tokens the draft offers. It cannot authorize a token by itself. For ordinary automatic placement, omit `--cache-mib`. Memory availability at launch influences the result. Match the `host`, `device`, `slots` and `ram` fields in the storage receipts before attributing differences to the predictor.
