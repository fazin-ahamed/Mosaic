# Studio v0.1.0

Measure the same five restored 128K prompts on the 3060. Report time for 1,123 post-first non-EOS steps and whole requests, actual pinned bytes, swap, peak charged host memory and process VRAM. Use a 2,038 MiB cache ceiling for comparison with the earlier 47.09 tok/s control. Keep the same Unified weights, unquantized routing scores, reduction order and full target. Verify all IDs, text, stops, route IDs and weights and all FP32 logit hashes in a separate audit against the recorded width-one target. A whole-suite timed rate strictly greater than 100 qualifies for the speed goal. Thermal or pressure stops exclude the run.

Test lower-latency demand reads and avoid unnecessary verifier work. No answer reuse or benchmark-specific dispatch. Keep experimental code opt-in if measurements fail to support switching. Test packaging independently of performance. Record native platform limitations.
