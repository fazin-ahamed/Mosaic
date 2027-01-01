"""Optional four-cell QSA metadata path for single-stream long context."""

import sys
from pathlib import Path


def install(root):
    path = Path(root) / "src/llama-memory-hybrid-idx.cpp"
    src = path.read_text()
    if "MOSAIC_POOL_ROWS" in src:
        return
    def replace(before,after):
        nonlocal src
        if src.count(before)!=1:
            raise ValueError(f"Unexpected kpool source near {before}")
        src=src.replace(before,after)
    replace("    std::vector<uint32_t> is_new;", """    std::vector<uint32_t> is_new;
    uint32_t first_new = 0;""")
    replace("    st.is_new.resize(lay.n_pool_real, 0);", """    st.first_new=lay.n_pool_real;
    st.is_new.resize(lay.n_pool_real, 0);""")
    replace("            st.is_new[pool_start[s] + k] = st.generation;", """            st.is_new[pool_start[s] + k] = st.generation;
            st.first_new=std::min(st.first_new,uint32_t(pool_start[s]+k));""")
    # Fill each interval once, including nonzero sequence starts.
    replace("            std::fill(row, row + n_pool, drop);","")
    replace("            std::fill(row + p0, row + p0 + nv, keep);","""            std::fill(row, row + p0, drop);
            std::fill(row + p0, row + p0 + nv, keep);
            std::fill(row + p0 + nv, row + n_pool, drop);""")
    replace("    pool_end.reserve(n_pool);","")
    i = src.index("    // the reps of all pools,")
    j = src.index("    for (uint32_t ip = n_pool_real;", i)
    original = src[i:j]
    fresh = original[
        original.index("                GGML_ASSERT(i_new") : original.index(
            "                ++i_new;"
        )
    ]
    # Reuse upstream position handling, including all four M-RoPE components.
    path.write_text(
        "#include <cstdlib>\n#include <cstring>\n"
        + src[:i]
        + """
    uint32_t n_pool_real = 0;
    const auto sid = ubatch->seq_id[0][0];
    const auto & only = lay.seqs[sid];
    // With order grouping each complete consecutive quartet in logical rank
    // is a pool. Physical cells need not be consecutive after a rollback.
    if (by_order && kpool==4 && n_stream_kv==1 && ubatch->n_seqs_unq==1 &&
            only.pools.size()==st.n_pool_real && st.n_pool_real==st.n_pool_ub &&
            only.cells.size()/4==st.n_pool_real && st.n_pool_real>=256 &&
            n_new_g-n_new<=3*st.n_pool_real && (std::getenv("MOSAIC_POOL_ROWS") ||
                (std::getenv("MOSAIC_INDEX_PACKET") && std::strcmp(std::getenv("MOSAIC_INDEX_PACKET"),"1")==0))) {
        const auto & sq = only;
        const auto s = sid;
        n_pool_real=st.n_pool_real;
        GGML_ASSERT(n_pool_real < n_pool);
        // seq_pool_start[sid] is zero. The order mask uses rank, never pool_end.
        for (uint32_t r=0; r<n_pool_real; ++r) {
            for (uint32_t k=0; k<4; ++k) pidx[4*r+k]=(int32_t)sq.cells[4*r+k].second;
            pcell[r]=pidx[4*r+3];
        }
        uint32_t i_new=0;
        for (uint32_t r=st.first_new; r<n_pool_real && i_new<n_new; ++r) {
            if (st.is_new[r]==st.generation) {
                const uint32_t j=4*r;
                const uint32_t rep=sq.cells[j+3].second;
"""
        + fresh
        + """
                ++i_new;
            }
        }
        GGML_ASSERT(i_new==n_new);
        // The first three members of every quartet are guaranteed non-reps.
        // No need to zero and mark a bitmap as large as the full KV cache.
        for (uint32_t i=n_new; i<n_new_g; ++i) {
            const uint32_t z=i-n_new;
            const int32_t spare=pidx[4*(z/3)+z%3];
            std::fill_n(nidx+4*i,4,spare);
            nrep[i]=spare;
        }
    } else {
        pool_end.reserve(n_pool);
"""
        + original.replace("const uint32_t n_pool_real =", "n_pool_real =")
        + """
    }
"""
        + src[j:]
    )


if __name__ == "__main__":
    install(sys.argv[1])
