"""Build the paged verifier in isolation, preserving the original dot products."""
import sys
from pathlib import Path
import shlex
import subprocess as sp

from build import BASE, B, DF, H, ROOT, WORK, edit


def pipeline(src):
    # Both graphs replay the same event dependencies. One bit per layer
    # permits overlap only where selected host packets cannot use scratch.
    src = """
static cudaStream_t fill;
static cudaEvent_t selected, resolved;
static uint64_t parallel_layers;
static char *trial_scratch;
extern "C" void budget_pipeline(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, char *);
extern "C" void budget_pipeline(cudaStream_t stream, cudaEvent_t begin, cudaEvent_t end, uint64_t mask, char *scratch) {
    fill=stream; selected=begin; resolved=end; parallel_layers=mask; trial_scratch=scratch;
}
""" + src
    src = edit(src, "ids(ctx.pool(),16*n)", "ids(ctx.pool(),17*n)")
    src = edit(src, "        // Record a cold-first", """        // ids is row-offset. Store one mask beyond both slot arrays.
        const unsigned missing=__ballot_sync(0xff,!table[ids[lane]].gate);
        if (!lane) ids[16*gridDim.x-7*blockIdx.x]=missing&0xff;
        // Record a cold-first""")
    src = edit(src, "            Expert e=table[ids[slot]];", """            Expert e=table[ids[slot]];
            if (!e.gate) return;""")
    src = edit(src, "static void overlap_forward(", '#include "late.cuh"\nstatic void overlap_forward(')
    src = edit(src, "        buf.alloc(n*8*1073152);",
               "        if (!trial_scratch || !trial.routes || n>4) buf.alloc(n*8*1073152);")
    src = edit(src, "    if(n==4) ff_stage<4>", """    char *scratch=buf.get() ? buf.get() : n>1 ? trial_scratch : nullptr;
    if(n==4) ff_stage<4>""")
    src = src.replace("trial,buf.get(),slots.get()", "trial,scratch,slots.get()")
    src = edit(src, "    if (!table) table=prepare_experts(layer,n,ids.get(),weights.get(),s);", """
    const bool split=trial.routes && n>1 && n<=4 && ((parallel_layers>>layer)&1);
    const Expert *updated=nullptr;
    if (split) {
        CUDA_CHECK(cudaEventRecord(selected,s));
        CUDA_CHECK(cudaStreamWaitEvent(fill,selected,0));
        updated=prepare_experts(layer,n,ids.get(),weights.get(),fill);
        CUDA_CHECK(cudaEventRecord(resolved,fill));
    } else table=prepare_experts(layer,n,ids.get(),weights.get(),s);""")
    return edit(src, "#else\n    ff_stage<<<832", """    if (split) {
        // The old table stays immutable until all early readers finish.
        CUDA_CHECK(cudaStreamWaitEvent(s,resolved,0));
        CUDA_CHECK(cudaMemcpyAsync(const_cast<Expert *>(table),updated,
                                   256*sizeof(Expert),cudaMemcpyHostToDevice,s));
        // Only routed stripes, no shared projection. Duplicate experts
        // retain the same owner and original per-token destinations.
        ff_missing<<<dim3(64,n),dim3(32,8),0,s>>>(layer,q.get(),h.get(),table,
            ids.get(),trial,scratch,slots.get());
    }
#else
    ff_stage<<<832""")


def compile_cache():
    sys.path.insert(0, str(H/"zup"))
    from build_studio import direct_cuda, direct_graph

    build = BASE / "build"
    cuda = BASE / "llama/ggml/src/ggml-cuda"
    WORK.mkdir()
    (WORK/"late.cuh").write_bytes(Path(__file__).with_name("late.cuh").read_bytes())
    (WORK/"overlap.cuh").write_text(pipeline((B/"overlap.cuh").read_text()))
    (WORK/"internal.cu").write_bytes((DF/"internal.cu").read_bytes())
    (WORK/"graph.cpp").write_text(direct_graph((DF/"graph.cpp").read_text()))
    reference=ROOT/"artifacts/goal_loop/run-20270101-zup/index4"
    (WORK/"index.cu").write_text(direct_cuda((DF/"index.cu").read_text(),reference))
    cmds = sp.check_output(["ninja","-C",build,"-t","commands"],text=True).splitlines()
    units = {"internal-ops":"internal","ggml-cuda":"core","rope":"rope","lightning-indexer":"index",
             "top-k":"selector","getrows":"gather","template-instances/fattn-vec-instance-q4_0-q4_0":"vec",
             "template-instances/fattn-vec-instance-q8_0-q8_0":"vec8"}
    changed=("internal-ops","lightning-indexer")
    for target in [*(" -c "+str(cuda/(u+".cu"))+" " for u in changed), " -o bin/libggml-cuda.so.1.2.0 "]:
        line = next(c for c in cmds if target in c).removeprefix(": && ").removesuffix(" && :")
        for unit, name in units.items():
            obj = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/"+unit+".cu.o"
            new = str((WORK if unit in changed else DF)/(name+".o"))
            if " -c " not in line:
                line = edit(line, obj, new)
            elif obj in line:
                line = line.replace(obj,new).replace(str(cuda/(unit+".cu")),str(WORK/(name+".cu")))
        args = [a for a in shlex.split(line) if not a.startswith("-Wl,--dependency-file=")]
        if "-c" in args:
            args[1:1] = ["-I"+str(p) for p in (WORK,DF,cuda,B)]
        else:
            args[args.index("-o")+1] = str(WORK/"libggml-cuda.so.1")
        sp.run(args,cwd=build,check=True)


if __name__ == "__main__":
    compile_cache()
