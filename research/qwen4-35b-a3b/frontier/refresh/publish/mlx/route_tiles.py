"""Opt-in Metal affine Q4 gather for short, repeated routes in a bounded bank."""
from functools import lru_cache


def tiles(slots, capacity):
    """One owner per output. Up to four destinations share each packed row."""
    groups = {}
    for dest, slot in enumerate(slots):
        if not 0 <= slot < capacity:
            raise ValueError("Slot outside the current bank")
        groups.setdefault(slot, []).append(dest)
    return [[slot, len(chunk), *chunk, *([0] * (4 - len(chunk)))]
            for slot, outputs in groups.items()
            for i in range(0, len(outputs), 4)
            for chunk in [outputs[i:i + 4]]]


@lru_cache(maxsize=2)
def kernel(draft=False):
    import mlx.core as mx
    # Draft projection shares the dot product, but each page has exactly R
    # destinations in row-major order. No per-token gather or route division.
    stride, count, src, dst = (
        (1, "R", "r", "r * uint(routes_shape[0]) + tile") if draft else
        (6, "routes[tile + 1]", "routes[tile+2+r] / F", "routes[tile+2+r]"))
    return mx.fast.metal_kernel(
        name="mosaic_draft_pages_q4" if draft else "mosaic_route4_q4",
        input_names=["x", "routes", "weights", "scales", "biases"],
        output_names=["out"],
        source=r"""
        const uint lane = thread_position_in_grid.x & 31u;
        const uint col = 2u * (thread_position_in_grid.x >> 5);
        const uint tile = %du * thread_position_in_grid.y;
        const uint row = routes[tile] * N + col;
        const uint count = %s;
        float2 sums[4] = {};
        // A lane owns 16 consecutive values. Keep both output channels
        // packed until all token rows sharing this expert are in registers.
        for (uint j = lane * 16; j < K; j += 512) {
            const uint q = (row * K + j) / 8;
            const uint s = (row * K + j) / 64;
            const uint2 lo = uint2(weights[q], weights[q + K/8]);
            const uint2 hi = uint2(weights[q+1], weights[q+K/8+1]);
            const float2 scale = float2(scales[s], scales[s+K/64]);
            const float2 bias = float2(biases[s], biases[s+K/64]);
            for (uint r=0; r<count; ++r) {
                const uint base = (%s) * K + j;
                float2 dot2 = float2(0.0f);
                float sum = 0.0f;
                for (uint g=0; g<4; ++g) {
                    const uint i = base + 4*g;
                    const float4 a = float4(x[i], x[i+1], x[i+2], x[i+3]);
                    const uint2 u = (g<2 ? lo : hi) >> ((g & 1u)*16u);
                    sum += a.x+a.y+a.z+a.w;
                    dot2 += a.x*float2(u & 15u) + (a.y/16.0f)*float2(u & 240u)
                          + (a.z/256.0f)*float2(u & 3840u) + (a.w/4096.0f)*float2(u & 61440u);
                }
                sums[r] += scale*dot2 + sum*bias;
            }
        }
        for (uint r=0; r<count; ++r) {
            const float a = simd_sum(sums[r].x);
            const float b = simd_sum(sums[r].y);
            if (lane == 0) {
                const uint dest = (%s) * N + col;
                out[dest] = bfloat(a);
                out[dest+1] = bfloat(b);
            }
        }
        """ % (stride, count, src, dst))


def project(x, routes, shape, planes, fanout):
    import mlx.core as mx
    w, s, b = planes
    e, n, words = w.shape
    k = words * 8
    if (w.dtype != mx.uint32 or x.dtype != mx.bfloat16 or s.dtype != mx.bfloat16
            or b.dtype != s.dtype or s.shape != (e,n,k//64) or b.shape != s.shape
            or k % 512 or n % 4 or routes.dtype != mx.uint32 or routes.shape[-1] != 6
            or fanout not in (1, 8) or x.shape[-1] != k or x.size * fanout != k * shape[1] * 8
            or shape != (1, shape[1], 8) or not 1 <= shape[1] <= 4):
        raise ValueError("Expected bounded 1–4 token Q4/64 packet")
    return kernel()(inputs=[x, routes, w, s, b], template=[("K", k), ("N", n), ("F", fanout)],
                    grid=(16*n, routes.shape[0], 1), threadgroup=(64,1,1),
                    output_shapes=[(*shape,1,n)], output_dtypes=[mx.bfloat16])[0]
