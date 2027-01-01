"""Optional native Metal kernels for Mosaic's pinned d317870 tree.

Leave the baseline build available. Apply only inside a fresh build directory.
"""
from pathlib import Path


def replace(src, before, after, n=1):
    if src.count(before) != n:
        raise ValueError(f"Unsupported Metal source near {before[:60]}")
    return src.replace(before, after)


def direct_grid(src, quant):
    # Keep the GGML lane-to-row mapping, split-K handling, dequantization
    # scales and sum order. Instead of copying the entire grid and sign
    # table into each threadgroup, load only the referenced 8-byte vector.
    # IQ2_S is already direct in the pinned tree.
    start = src.index(f"void kernel_mul_mv_{quant}_f32_impl(")
    end = src.index(f"void kernel_mul_mv_{quant}_f32_disp(", start)
    kernel = src[start:end]
    a = kernel.index("    threadgroup uint64_t * svalues")
    b = kernel.index("    device const float * y4", a)
    table = quant.replace("_", "") + "_grid"
    if table not in kernel[a:b] or "ksigns_iq2xs" not in kernel[a:b]:
        raise ValueError("Unknown IQ2 staging")
    kernel = kernel[:a] + kernel[b:]
    count = 1 if quant == "iq2_xxs" else 2
    kernel = replace(kernel, "const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + ",
                     f"constant uint8_t * grid = (constant uint8_t *)({table} + ", count)
    kernel = replace(kernel, "ssigns[", "ksigns_iq2xs[", count)
    # Aligned vector fetches into registers. Keep the two halves in order.
    for name in (["sum"] if count == 1 else ["sum1", "sum2"]):
        kernel = replace(kernel, f"""                for (short j = 0; j < 8; ++j) {{
                    {name} += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }}""", f"""                constant uchar4 * pairs = (constant uchar4 *)grid;
                FOR_UNROLL (short part = 0; part < 2; ++part) {{
                    const uchar4 code = pairs[part];
                    FOR_UNROLL (short byte = 0; byte < 4; ++byte) {{
                        const short j = 4*part + byte;
                        {name} += yl[8*l + j] * code[byte] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                    }}
                }}""")
    return src[:start] + kernel + src[end:]


def scorer(src):
    # After all SIMD groups have consumed their private eight-key tile,
    # reclaim those 16 KiB for the next independent Q and score tiles.
    # All threads reach this barrier even on the final partial group.
    start = src.index("kernel void kernel_lightning_indexer(")
    end = src.index("typedef decltype(kernel_lightning_indexer", start)
    kernel = src[start:end]
    kernel = replace(kernel, """    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];""", """    static_assert(NHPTG*DK + 2*(NHPTG + NSG*NHPTG*NKPSG) <= NK*DK,
                  "Q and score scratch must fit in the key tile");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup half   * sq  = sk;
    threadgroup half4  * sq4 = (threadgroup half4 *) sq;
    threadgroup float  * sw  = (threadgroup float *)(sq + NHPTG*DK);
    threadgroup float  * sqk = sw + NHPTG;""")
    # No other thread reads these arrays once the final tile is consumed.
    kernel = replace(kernel, """            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG)""", """            if (i_head + NHPTG < NH || ib + 1 < n_batch) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tiisg < NKPSG)""")
    return src[:start] + kernel + src[end:]


def install(root):
    src = Path(root) / "ggml/src/ggml-metal"
    mv, fa, cpu = (src / name for name in
                   ("kernels/mul_mv.metal", "kernels/fa_aux.metal", "ggml-metal-device.cpp"))
    code = direct_grid(direct_grid(mv.read_text(), "iq2_xxs"), "iq2_xs")
    score = scorer(fa.read_text())
    host = cpu.read_text()
    for grid in (256, 512):
        # Keep a minimal binding for the existing [[threadgroup(0)]] ABI.
        host = replace(host, f"smem = {grid}*8+128;", "smem = 16; // Mosaic direct IQ2", 2)
    mv.write_text(code)
    fa.write_text(score)
    cpu.write_text(host)
