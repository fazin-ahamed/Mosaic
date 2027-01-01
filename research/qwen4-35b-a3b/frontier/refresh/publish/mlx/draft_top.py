"""Stable draft-only top-16. Keep each 256-way reduction in one SIMD group."""
from functools import lru_cache
import mlx.core as mx


@lru_cache(maxsize=2)
def reducer(first):
    # The first grid gets IDs from lane positions. Later grids carry original
    # row-local IDs, so a tie crossing any number of tiles keeps the same order.
    return mx.fast.metal_kernel(
        name="mosaic_draft_top_first" if first else "mosaic_draft_top_merge",
        input_names=["values"] if first else ["values", "labels"],
        output_names=["scores", "ids"],
        source=r"""
        const uint lane = thread_position_in_grid.x & 31u;
        const uint tile = thread_position_in_grid.x >> 5;
        const uint row = thread_position_in_grid.y;
        const uint width = uint(values_shape[1]);
        const uint tiles = (width + 255u) / 256u;
        const uint invalid = 0xffffffffu;
        float v[8];
        uint label[8];
        for (uint j = 0; j < 8; ++j) {
            const uint i = tile * 256u + 32u*j + lane;
            const uint at = row*width + i;
            v[j] = i < width ? float(values[at]) : -INFINITY;
            label[j] = i < width && v[j] > -INFINITY ? %s : invalid;
        }
        for (uint rank = 0; rank < 16; ++rank) {
            uint best = invalid;
            float score = -INFINITY;
            for (uint j = 0; j < 8; ++j) {
                if (v[j] > score || (v[j] == score && label[j] < best)) {
                    best = label[j];
                    score = v[j];
                }
            }
            const float highest = simd_max(score);
            const uint winner = simd_min(score == highest ? best : invalid);
            if (lane == 0) {
                const uint dest = 16u * (row * tiles + tile) + rank;
                scores[dest] = highest;
                ids[dest] = winner;
            }
            for (uint j = 0; j < 8; ++j) {
                if (label[j] == winner) {
                    label[j] = invalid;
                    v[j] = -INFINITY;
                }
            }
        }
        """ % ("i" if first else "labels[at]"))


def shortlist(logits):
    if (logits.ndim != 2 or logits.shape[1] < 16 or not 1 <= logits.shape[0] <= 3
            or logits.dtype not in (mx.float32, mx.bfloat16)):
        raise ValueError("Expected 1–3 rows of draft logits with at least 16 candidates")
    original_width = logits.shape[1]
    ids = None
    while True:
        rows, width = logits.shape
        tiles = (width + 255) // 256
        logits, ids = reducer(ids is None)(
            inputs=[logits] if ids is None else [logits, ids],
            grid=(32 * tiles, rows, 1), threadgroup=(32, 1, 1),
            output_shapes=[(rows, 16 * tiles)] * 2, output_dtypes=[mx.float32, mx.uint32])
        if tiles == 1:
            # Never expose a padded label to the draft's codebook gather.
            return mx.where(ids < original_width, ids, mx.zeros_like(ids)), logits
