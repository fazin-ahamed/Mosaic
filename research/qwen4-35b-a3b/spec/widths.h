// A verification block has 2 to 8 rows and the count changes almost every
// cycle. Rebuilding, reallocating and recapturing the graph on each change
// costs milliseconds before the first kernel. Keep one ready graph per row
// count instead. Each has its own small scheduler, so its tensors and its
// captured kernels keep their addresses. The usual reuse checks still run.
#include <array>
extern "C" bool budget_trial_active();
struct WidthGraph {
    ggml_backend_sched_ptr sched;
    std::array<llm_graph_result_ptr, 2> results;
    llm_graph_result * active = nullptr;
};
static std::array<WidthGraph, 9> width_graphs; // entry 0 parks the main scheduler
static int width_now = 0;
static const llama_context * width_owner = nullptr;

// Everything else in this file keeps using the plain members.
#define MOSAIC_USE_WIDTH(want) do { \
    const int w = (want); \
    if (w != width_now) { \
        auto & out = width_graphs[width_now]; \
        out.sched = std::move(sched); \
        std::swap(out.results, gf_res_prev); \
        out.active = gf_res_prev_active; \
        auto & in = width_graphs[w]; \
        if (!in.sched) { \
            const auto & p = sched_params_cur; \
            in.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), \
                backend_ptrs.size(), p.max_nodes, p.parallel, p.op_offload)); \
            ggml_backend_sched_set_copy_callback(in.sched.get(), sched_copy_experts, this); \
            ggml_backend_sched_set_realloc_callback(in.sched.get(), sched_graph_realloc, this); \
            for (auto & res : in.results) res = std::make_unique<llm_graph_result>(p.max_nodes); \
        } \
        sched = std::move(in.sched); \
        std::swap(in.results, gf_res_prev); \
        gf_res_prev_active = in.active; \
        in.active = nullptr; \
        width_now = w; \
    } \
} while (0)

// Return to the main scheduler and drop the rest. The caller has synchronized.
#define MOSAIC_DROP_WIDTHS() do { \
    if (width_owner == this) { \
        MOSAIC_USE_WIDTH(0); \
        for (auto & g : width_graphs) g = WidthGraph{}; \
        width_owner = nullptr; \
    } \
} while (0)
