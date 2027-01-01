"""Optional Qwen4 cache precision tiers for llama.cpp d317870."""

import sys
from pathlib import Path

ORIGINAL = """        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;"""

REPLACE = """        // Mosaic only changes the physical type of selected quantized rows.
        // Both formats use the same rotation and 32-element block geometry.
        ggml_type kt = type_k, vt = type_v;
        const char * tier = std::getenv("MOSAIC_KV");
        if (tier && *tier && model.arch == LLM_ARCH_QWEN4EXP && hparams.n_layer() == 40 &&
                type_k == GGML_TYPE_Q4_0 && type_v == GGML_TYPE_Q4_0) {
            const bool index = std::strcmp(name_tag, "idx_") == 0;
            const bool edges = std::strcmp(tier, "edges") == 0;
            if (!edges && std::strcmp(tier, "index") != 0) {
                throw std::runtime_error("expected MOSAIC_KV=index or edges");
            }
            // Raw index keys feed pooling, pooled keys decide which blocks are visible.
            // Keep the MTP block inexpensive, including its own index.
            if (il < 40 && index) {
                kt = GGML_TYPE_Q8_0;
            } else if (edges && (il == 3 || il == 39)) {
                kt = vt = GGML_TYPE_Q8_0;
            }
            LLAMA_LOG_INFO("mosaic_kv layer=%u index=%d rows=%u k=%s v=%s\\n",
                (unsigned)il, (int)index, kv_size, ggml_type_name(kt), has_v ? ggml_type_name(vt) : "-");
        }
        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, kt, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, vt, n_embd_v_gqa, kv_size, n_stream) : nullptr;"""


def install(root):
    file = Path(root) / "src/llama-kv-cache.cpp"
    src = file.read_text()
    if REPLACE in src:
        return
    if src.count(ORIGINAL) != 1:
        raise ValueError("unsupported cache implementation")
    file.write_text("#include <cstdlib>\n" + src.replace(ORIGINAL, REPLACE))


if __name__ == "__main__":
    install(sys.argv[1])
