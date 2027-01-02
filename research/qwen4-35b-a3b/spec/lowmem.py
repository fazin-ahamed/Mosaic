"""Build the bounded host cache variant without changing the pinned MSC tree."""
from pathlib import Path
import json
from build import B, WORK, ROOT, OUT, edit, link


def main():
    WORK.mkdir()
    policy=json.loads((ROOT/"artifacts/goal_loop/run-20261231-ora/placementBuild3/policy.json").read_text())
    cpp=(B/"runtime.cpp").read_text()
    cpp=edit(cpp, "static constexpr size_t budget = 4608ull << 20;", "static size_t budget;")
    cpp=edit(cpp, "98ull << 20", "8ull << 20")
    cpp=edit(cpp, "if(l>=GGML_LOG_LEVEL_WARN &&", "if((l>=GGML_LOG_LEVEL_WARN || getenv(\"MOSAIC_LOG\")) &&")
    cpp=edit(cpp, "mp.n_gpu_layers=99;", "CHECK(budget); mp.lazy_mode=LLAMA_LAZY_MODE_ON; mp.n_gpu_layers=99;")
    cpp=edit(cpp, "p.n_seq_max=context>8192 && !shared_archive ? 1 : 2;", "p.n_seq_max=shared_archive ? 2 : 1;")
    cpp=cpp[:cpp.index("static const Expert *prepare(")]+'#include "cache.h"\n'+cpp[cpp.index("static float *forward("):]
    cpp=edit(cpp,"    if(cold) release_bank();","    close_pipeline();\n    if(published) cudaFreeHost(published);\n    if(cold) release_bank();")
    cpp=edit(cpp,"    float *z=forward(tok,n);",
             "    if(staging_fixed) ahead::begin(tok,n);\n    float *z=forward(tok,n);\n"
             "    if(staging_fixed) for(int i=0;i<n;i++) ahead::record(tok[i],i);")
    start=cpp.index("static int live_prime_table() try {")
    cpp=cpp[:start]+"""static int live_prime_table() try {
    budget_control(nullptr);
    reset_spill();
    ahead::reset();
    memset(seen,0,sizeof(seen));
    stamp=4*layers;
    GPU(cudaMemset(lookup,0,layers*experts*sizeof(Expert)));
    prompt=true;
    return 0;
} END_CATCH
"""+cpp[cpp.index('extern "C" int live_position()', start):]
    (WORK/"runtime.cpp").write_text(cpp)
    (WORK/"cache.h").write_bytes(Path(__file__).with_name("cache.h").read_bytes())
    (WORK/"demand.h").write_bytes(Path(__file__).with_name("demand.h").read_bytes())
    (WORK/"predict.h").write_bytes(Path(__file__).with_name("predict.h").read_bytes())
    header=(B/"speculation.h").read_text()
    header=edit(header,"==128 && std::count(row,row+experts,0)==128",
                "==device_slots[l] && std::count(row,row+experts,0)==experts-device_slots[l]")
    header=edit(header,"install_mapped(layout,heatmap,nullptr);","install_cache(layout,heatmap);")
    header=edit(header,"    score_rows(n);","    ahead::begin(tokens,n);\n    score_rows(n);")
    header=edit(header,"        memset(levels,1,layers*top);",
                "        ahead::record(trial_tokens[kept],kept);\n        memset(levels,1,layers*top);")
    header=edit(header,"return initial ? double(initial[l*experts+e]) : heat[l][e];",
                "if (!bank[e].weights.gate) return -1.; return initial ? double(initial[l*experts+e]) : heat[l][e]+2.*double(on_gpu(bank[e].weights));")
    (WORK/"speculation.h").write_text(header+Path(__file__).with_name("trim.h").read_text())
    cuda=ROOT/"artifacts/goal_loop/run-20270101-native/gpu1/work"
    link(cuda,dict(base=policy["chosen"]["slots"],overhead=1360<<20),
         graph=(cuda/"graph.cpp").read_text())


if __name__=="__main__":
    main()
