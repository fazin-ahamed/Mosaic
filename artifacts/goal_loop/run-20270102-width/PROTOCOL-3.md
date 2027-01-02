# Addendum 3: early expert copies, and a VRAM target

Written before the builds below ran. Same model, prompts, references, guards and thermal rules as PROTOCOL.md.

## Question
Can the next expert copies over PCIe run while a layer's mixer (attention or state block) computes, so that
a smaller GPU expert bank costs no speed? Target: worker video memory under 6,144 MiB at 128K.

## Method
Before each layer's mixer, apply that layer's own hyper-connection mix and router to the state it has so far.
The eight best guesses per row that sit in RAM trade places with the coldest GPU experts on a second stream.
The real router still runs afterwards and decides everything. A wrong guess costs link time, never output.

## Prior evidence (Simulated, two prompts, 415 steps, recorded states)
Recall of the true top eight: 72.9%. Replay of MiB waited for per block: 79 to 26 at a 3,500 MiB bank,
168 to 58 at 2,000 MiB.

## Runs and gates
1. Audit: every token, route, weight and logit hash equal to the width-one reference. Any difference rejects the build.
2. Timed at the same memory as `h7` (2,176 MiB RAM cache). Adopt only if pooled tok/s is higher.
3. Timed with the GPU bank cut until the worker peak is under 6,144 MiB, RAM raised by the same amount.
   Success: not slower than `h7auto`-class runs at 7.6 to 8.1 GiB. All results are reported either way.
