# Qwen4 Unified on the RTX 3060, January 2

Studio 0.1.3 reached **48.70 visible decode tokens/s** in the 8K development worker. The request rate was **23.13 tokens/s** including prompt processing, first tokens and waits during requests. The target remains over 100 tokens/s. See the [comparison](../../../docs/performance.md) and [aggregate results](proof/audit.json).

The 22 timed responses matched all 2,768 generated token IDs, text, stops and route data from width one on this backend. The diagnostic run matched every recorded FP32 logit hash as well. Twenty responses differed from the separate Balanced profile. These checks cover 14 distinct prompts and eight repeats at greedy decoding. They do not establish equivalence to Balanced, sampling quality or occupied 128K performance.

The workload used 3.254 GiB peak charged RAM, 7,214 MiB sampled process VRAM and zero worker swap. The timed run used a 2,048 MiB host cache ceiling to match the diagnostic. Memory placement is dynamic on a normal launch. A separate smoke test started the release executable through its guarded Studio entry point with a 5 GiB requested worker limit and no tuning variables. It shifted 254 MiB of experts to RAM, paused under load, streamed the expected answer and released its lease. The smoke test exercised the worker and streaming API. It did not drive the GUI or measure portable installer speed.

The [350K format check](formats/compatibility.json) verified hashes, IDs and unique case keys across six supplied ledgers. Its FP32 match count is the sum of the archived records. We did not repeat those CPU kernel timings. Both local GGUF headers matched the previously verified checkpoint identities. The pair has no eligible Q4_0 weight tensors. The CUDA target, Q8 lookup and sparse context format are unchanged.

The first combined benchmark was excluded after a memory pressure stop. Three attempts at a separate four-prompt width comparison stopped on system swap-out or memory stalls. The last one peaked at 1.962 GiB of worker memory and stopped even with a 1 GiB expert cache ceiling. None of the interrupted runs contributes to the measurements. The independent effect of the width policy remains unresolved. No safety limits were changed.

The local checks passed 48 Rust tests and 26 worker tests. Windows, macOS, other GPUs and long occupied contexts require separate qualification.
