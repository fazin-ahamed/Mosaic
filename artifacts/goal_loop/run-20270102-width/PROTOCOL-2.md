# Addendum: contiguous expert packets, 2027-01-02

Written before any live run with packets. The drive test showed one expert loads in 1.5 ms from the GGUF (three reads, aged data), 0.97 ms from
one contiguous range of the same aged file, and 0.56 ms from a freshly written contiguous copy. `spec/repack.py` writes that copy (8.67 GiB, same bytes).

Runs, all at 128K, five restored prompts, `--cache-mib 2176`, wide build 2: packets on/off at up to 7 offers and margin 1.5, packets on at 3 offers.
Output must equal the width-one reference each time. Success: packets give >= 15% more pooled decode tok/s than the matched run without them.
The fresh-write part of the gain may fade as the drive moves the data, so the layout-only and fresh figures are reported apart.
