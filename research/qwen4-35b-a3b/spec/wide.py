"""Build the shared verifier for blocks of up to eight rows. Every width shares weights across its rows."""
import json
import os
from pathlib import Path
import shlex
import subprocess as sp
import sys

from build import BASE, B, DF, ROOT, WORK, OUT, edit, link

GPU = ROOT/"artifacts/goal_loop/run-20270101-native/gpu1/work"
WIDE = B/"build/wide120"


def switch(name, grid, args):
    """One launch per row count. Each template keeps the serial reduction order per row."""
    cases = "".join(f"        case {n}: {name}<{n}><<<{grid(n)}>>>{args}; break;\n" for n in range(2, 9))
    return f"    switch(n) {{\n{cases}        default: {name}<1><<<{grid(1)}>>>{args};\n    }}\n"


def kernels():
    s = (GPU/"overlap.cuh").read_text()
    a = s.index("    if(n==4) ff_inputs<4>"); b = s.index("    GGML_ASSERT(prepare_experts);")
    s = s[:a]+switch("ff_inputs", lambda n: f"{257+8*n},256,0,s",
        "((const float *)op->src[0]->data,(const float *)op->src[1]->data,(const float *)op->src[2]->data,logits.get(),q.get())")+s[b:]
    a = s.index("    if(n==4) ff_stage<4>"); b = s.index("    if (split) {\n        // The old table")
    s = s[:a]+switch("ff_stage", lambda n: f"dim3({512+(255+n)//n},{'n' if n > 1 else 1}),dim3(32,8),0,s",
        "(controller,layer,op->src[3]->data,op->src[4]->data,q.get(),h.get(),table,ids.get(),trial,scratch,slots.get(),moves.get())")+s[b:]
    a = s.index("    if(n==4) ff_finish<4>"); b = s.index("}", a)
    s = s[:a]+switch("ff_finish", lambda n: "1024,128,0,s",
        "(op->src[5]->data,q.get()+128*n,down.get(),logits.get()+256,(float *)op->data)")+s[b:]
    # Spread the 256 shared-expert tiles over every row of blocks.
    s = edit(s, "    const int half=threadIdx.y/4, row=(bid-512)*2+half+(Rows==4 ? blockIdx.y*128 : 0);",
             "    const int shared=bid-512+blockIdx.y*(gridDim.x-512);\n    if (shared>=256) return;\n"
             "    const int half=threadIdx.y/4, row=shared*2+half;")
    s = edit(s, "    x+=(Rows==4 ? 0 : blockIdx.y*64);\n    h+=gridDim.y*4096+(Rows==4 ? 0 : blockIdx.y*512);",
             "    h+=gridDim.y*4096;")
    s = edit(s, "budget_pipeline(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, char *);",
             "budget_pipeline8(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, uint64_t, char *);")
    s = edit(s, "budget_pipeline(cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end, uint64_t mask, char *scratch) {",
             "budget_pipeline8(cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end, uint64_t mask, uint64_t mask8, char *scratch) {\n    wide_layers=mask8;")
    s = edit(s, "static uint64_t parallel_layers;", "static uint64_t parallel_layers, wide_layers;")
    s = edit(s, "n>1 && n<=4 && ((parallel_layers>>layer)&1)", "n>1 && (((n>4 ? wide_layers : parallel_layers)>>layer)&1)")
    s = edit(s, "!trial.routes || n>4) buf.alloc", "!trial.routes) buf.alloc")
    # Promote while staging. See promote.cuh.
    for name in ("promote.cuh", "plan.h"): (WORK/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    s = edit(s, "template<int Rows=1>\nstatic __global__ void ff_stage(",
             '#include "promote.cuh"\ntemplate<int Rows=1>\nstatic __global__ void ff_stage(')
    s = edit(s, "Trial tinfo={}, char *buf=nullptr, Expert *slots=nullptr) {\n    const int bid=blockIdx.x;",
             "Trial tinfo={}, char *buf=nullptr, Expert *slots=nullptr, const int *moves=nullptr) {\n    const int bid=blockIdx.x;")
    s = edit(s, "            ff_trial_stripe(tinfo,e,buf,slot,tile,layer);\n            int dest=slot;",
             "            if (moves && moves[slot]>=0) ff_swap_stripe(e,table[moves[slot]],tile,layer);\n"
             "            else ff_trial_stripe(tinfo,e,buf,slot,tile,layer);\n            int dest=slot;")
    s = edit(s, "    const Expert *updated=nullptr;\n    if (split) {\n        CUDA_CHECK(cudaEventRecord(selected,s));",
             "    const Expert *updated=nullptr;\n    ggml_cuda_pool_alloc<int> moves(ctx.pool());\n"
             "    if (promotions && trial.routes && n>1 && table) {\n        moves.alloc(8*n);\n"
             "        if (split) CUDA_CHECK(cudaEventRecord(selected,s));\n"
             "        ff_promote<<<1,64,0,s>>>(layer,8*n,table,ids.get(),trial,promotions,promoted,moves.get());\n"
             "    } else if (split) CUDA_CHECK(cudaEventRecord(selected,s));\n"
             "    if (split) {")
    (WORK/"overlap.cuh").write_text(s)
    # Every block width shares one read of the hyper-connection weights.
    d = (B/"dense.cuh").read_text()
    a = d.index("static __global__ void budget_hc_down4("); b = d.index("static bool budget_hc_supported(")
    four = d[a:b].replace("static __global__ void budget_hc_down4(", "template<int Rows>\nstatic __global__ void budget_hc_down4(")
    four = four.replace("static __global__ void budget_hc_up4(", "template<int Rows>\nstatic __global__ void budget_hc_up4(")
    for old, new in (("float sum[4]={};", "float sum[Rows]={};"), ("float parts[3][4][32];", "float parts[3][Rows][32];"),
                     ("float gate[4][4][4];", "float gate[Rows][4][4];"), ("if (t<16) {", "if (t<4*Rows) {")):
        four = edit(four, old, new)
    assert four.count("inject[4*i+row-256]") == 1 and four.count("i<4;i++") == 4
    d = d[:a]+four.replace("i<4;i++", "i<Rows;i++")+d[b:]
    a = d.index("    if (n==4 && budget_trial_active()) {"); b = d.index("        return;\n    }\n", a)
    cases = "".join(f"""            case {n}: budget_hc_down4<{n}><<<260,128,0,stream>>>(op->src[1]->data,q.get(),lo.get(),out+2048*n);
                quantize_row_q8_1_cuda(lo.get(),GGML_TYPE_F32,q.get(),256,256,0,0,256,n,1,1,stream);
                budget_hc_up4<{n}><<<512,256,0,stream>>>(op->src[2]->data,q.get(),norm,out); break;
""" for n in range(2, 9))
    d = d[:a]+"    if (n>1 && budget_trial_active()) {\n        switch(n) {\n"+cases+"        }\n"+d[b:]
    (WORK/"dense.cuh").write_text(d)
    late = (GPU/"late.cuh").read_text()
    late = edit(late, "        unsigned peers=__ballot_sync(0xffffffff,lane<8*rows && ids[lane]==id);\n        if (__ffs(peers)-1!=owner) continue;",
                "        unsigned long long peers=__ballot_sync(0xffffffff,lane<8*rows && ids[lane]==id);\n"
                "        if (rows>4) peers|=static_cast<unsigned long long>(\n"
                "            __ballot_sync(0xffffffff,lane+32<8*rows && ids[lane+32]==id))<<32;\n"
                "        if (__ffsll(peers)-1!=owner) continue;")
    late = edit(late, "const int slot=__ffs(peers)-1;", "const int slot=__ffsll(peers)-1;")
    (WORK/"late.cuh").write_text(late)
    index = (GPU/"index.cu").read_text()
    assert index.count("n_stream==1 && n_batch<=4 &&") == 2
    index = index.replace("n_stream==1 && n_batch<=4 &&", "n_stream==1 && n_batch<=8 &&")
    (WORK/"index.cu").write_text(edit(index, "n_batch >= 1 && n_batch <= 4);", "n_batch >= 1 && n_batch <= 8);"))
    (WORK/"internal.cu").write_text((GPU/"internal.cu").read_text())


def compile_gpu():
    build, cuda = BASE/"build", BASE/"llama/ggml/src/ggml-cuda"
    cmds = sp.check_output(["ninja", "-C", build, "-t", "commands"], text=True).splitlines()
    mine = {"internal-ops": "internal", "lightning-indexer": "index"}
    old = {"ggml-cuda": "core", "mmvq": "mmvq", "rope": "rope", "top-k": "selector", "getrows": "gather",
           "template-instances/fattn-vec-instance-q4_0-q4_0": "vec",
           "template-instances/fattn-vec-instance-q8_0-q8_0": "vec8"}
    jobs = []
    for target in [*(f" -c {cuda/(u+'.cu')} " for u in mine), " -o bin/libggml-cuda.so.1.2.0 "]:
        line = next(c for c in cmds if target in c).removeprefix(": && ").removesuffix(" && :")
        for unit, name in {**mine, **old}.items():
            obj = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/"+unit+".cu.o"
            new = str((WORK if unit in mine else WIDE)/(name+".o"))
            if " -c " not in line:
                line = edit(line, obj, new)
            elif obj in line:
                line = line.replace(obj, new).replace(str(cuda/(unit+".cu")), str(WORK/(name+".cu")))
        args = [a for a in shlex.split(line) if not a.startswith("-Wl,--dependency-file=")]
        if "-c" in args:
            args[1:1] = ["-DBUDGET45_WIDE"]+["-I"+str(p) for p in (WORK, WIDE, cuda, B)]
        else:
            args[args.index("-o")+1] = str(WORK/"libggml-cuda.so.1")
        sp.run(args, cwd=build, check=True)


def host():
    import lowmem
    def wide_link(cuda, result, graph):
        cache = (WORK/"cache.h").read_text()
        cache = edit(cache, "budget_pipeline(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, char *);",
                     "budget_pipeline8(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, uint64_t, char *);")
        cache = edit(cache, "budget_pipeline(nullptr,nullptr,nullptr,0,nullptr);", "budget_pipeline8(nullptr,nullptr,nullptr,0,0,nullptr);")
        cache = edit(cache, "trial_bytes=4*top*262ull*4096;", "trial_bytes=8*top*262ull*4096;")
        # Four-row blocks keep their overlap rule. Wider ones need slots for eight rows.
        cache = edit(cache, "const int parallel=(verify_depth+1)*top;", "const int parallel=4*top;")
        cache = edit(cache, "    uint64_t mask=0;\n", "    uint64_t mask=0, mask8=0;\n")
        cache = edit(cache, "    for(int l=0;l<layers;l++)\n        if(host_slots[l]>=(verify_depth+1)*top && host_slots[l]+device_slots[l]<experts)\n            mask|=uint64_t(1)<<l;",
                     "    for(int l=0;l<layers;l++) if(host_slots[l]+device_slots[l]<experts) {\n"
                     "        if(host_slots[l]>=4*top) mask|=uint64_t(1)<<l;\n"
                     "        if(host_slots[l]>=(verify_depth+1)*top) mask8|=uint64_t(1)<<l;\n    }")
        cache = edit(cache, "budget_pipeline(fill_stream,selected_event,resolved_event,mask,arena+pos);",
                     "budget_pipeline8(fill_stream,selected_event,resolved_event,mask,mask8,arena+pos);")
        cache = edit(cache, "static void close_pipeline() {\n", '#include "promote.h"\nstatic void close_pipeline() {\n    close_promotions();\n')
        cache = edit(cache, "    CHECK(pos+trial_bytes==budget);\n", "    CHECK(pos+trial_bytes==budget);\n    open_promotions();\n")
        (WORK/"cache.h").write_text(cache)
        for name in ("promote.h", "plan.h"): (WORK/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        spec = (WORK/"speculation.h").read_text()
        spec = edit(spec, "    if(step_number==0 || refresh_table) frozen_table();\n    first_pos",
                    "    if(step_number==0 || refresh_table) frozen_table();\n    if(n>1) plan_promotions();\n    first_pos")
        spec = edit(spec, "    pending=kept=0;\n    if(fixed_native && retile_interval>0 && step_number>=next_retile) {",
                    "    pending=kept=0;\n    if(promoting) apply_promotions();\n"
                    "    else if(fixed_native && retile_interval>0 && step_number>=next_retile) {")
        (WORK/"speculation.h").write_text(spec)
        # A release keeps four rows' worth of slots, so the worker must stop
        # sending wider blocks from then on. See shed() in worker.py.
        context = (DF/"context.cpp").read_text()
        context = edit(context, "#include <unordered_map>\n\n//\n// llama_context\n//\n",
                       "#include <unordered_map>\n" + Path(__file__).with_name("widths.h").read_text())
        context = edit(context, "    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n\n    // the new graph parameters",
                       "    if (!width_owner) width_owner = this;\n"
                       "    if (width_owner == this) MOSAIC_USE_WIDTH(ubatch.n_tokens <= 8 && budget_trial_active() ? int(ubatch.n_tokens) : 0);\n"
                       "    auto * res = get_gf_res_prev();\n    auto * gf  = res->get_gf();\n\n    // the new graph parameters")
        context = edit(context, "    const int64_t t_start_us = ggml_time_us();\n\n    const uint32_t n_seqs = cparams.n_seq_max;",
                       "    MOSAIC_DROP_WIDTHS();\n\n    const int64_t t_start_us = ggml_time_us();\n\n    const uint32_t n_seqs = cparams.n_seq_max;")
        context = edit(context, "    synchronize();\n\n    // the MoE cache reads its counters from the devices\n",
                       "    synchronize();\n    MOSAIC_DROP_WIDTHS();\n\n    // the MoE cache reads its counters from the devices\n")
        link(WORK, result, context=context, graph=edit(graph, "n_tokens >= 1 && n_tokens <= 4 && idx_dim == 128",
                                      "n_tokens >= 1 && n_tokens <= 8 && idx_dim == 128"))
    lowmem.link = wide_link
    mkdir = Path.mkdir
    Path.mkdir = lambda self, *a, **k: None if self == WORK else mkdir(self, *a, **k)
    lowmem.main()


if __name__ == "__main__":
    WORK.mkdir()
    if len(sys.argv) > 1:
        # Only the host code changed. Keep the audited CUDA library of an earlier build.
        prior = ROOT/"artifacts/goal_loop"/sys.argv[1]/"work/libggml-cuda.so.1"
        (WORK/prior.name).write_bytes(prior.read_bytes())
    else:
        kernels()
        compile_gpu()
    host()
