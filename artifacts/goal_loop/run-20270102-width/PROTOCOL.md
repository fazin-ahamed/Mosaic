# Choosing the verify width from measured cost, 2027-01-02

Written before any run. Qwen4-35B-A3B MSC Unified, RTX 3060 12 GiB, local worker, greedy, one stream. Cost $0.

## Question
At a filled 128K context the best measured rate is 88.69 tok/s with every expert in memory (5.77 GiB host) and 57.81 tok/s with a partly paged
bank. DFlash2 always offers up to 3 tokens with one fixed margin cutoff. About half of the cycles accept all 3 (so the cap binds) and
about 30% of the offers are rejected (so rows are wasted). Can a width chosen per cycle from a calibrated acceptance probability and
the measured cost of a row make the same output faster? The target still checks every token, so the output must not change.

## Steps
1. RECORD. One worker run per set, one target row per step, 7 draft offers logged with their margins at every committed position.
   The greedy output is fixed, so these logs replay any width policy exactly as far as acceptance goes.
   Fit set: the Studio prompts at 8K (14 distinct; repeats dropped). Test set: the five restored 128K prompts. Nothing is tuned on the test set.
2. COST. One timed run per set with the width drawn at random from 0-3 each cycle (fixed seed). Median cycle time per row count.
   Widths above 3 need the wide CUDA build, so they get a cost only if step 3 says they are worth building.
3. REPLAY. Policies: shipped rule (margin 0.15, width 3), best fixed margin, calibrated probability with the cost rule
   "offer token i while P(all offers up to i are right) > row cost x current token rate", the same with width up to 7, and the perfect-knowledge limit.
   Policy parameters come from the fit set only.
4. LIVE. Only if the replay predicts at least +5% on the test set: implement, run an audit (IDs, routes, weights, logit hashes against the
   width-one reference) and a matched timed pair (same cache size, alternating order where temperature allows).

## Gates
- R0 recorder is right: recorded tokens equal the stored width-one reference; replaying the shipped rule gives the stored cycle and accept counts within 2%.
- G1 replay gain on the test set >= 5%. Otherwise stop and report.
- G2 live: identical output and >= 5% pooled decode gain in the matched pair.
- 100 tok/s is claimed only from a live pooled run of all five 128K prompts, with RAM, VRAM and reads stated.

Replay and projection results are labelled Projected, never Measured speed. Guards and thermal stops unchanged.
