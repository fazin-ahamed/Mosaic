"""Private 8K native verifier, sharing the proven DFlash2 CUDA and graph objects."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parents[1]
ROOT = H.parents[1]
OUT = Path(os.environ["H2_OUTPUT_DIR"])
WORK = OUT/"work"
B = H/"budget45"
DF = B/"build/df120"
BASE = Path(os.getenv("MSC_BUILD",Path.home()/"Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc"))
SRC = BASE/"llama/src"
OBJ = BASE/"build/src/CMakeFiles/llama.dir"


def edit(s,old,new):
    if s.count(old)!=1:
        raise ValueError("unexpected native source near "+old[:70])
    return s.replace(old,new)


def build():
    WORK.mkdir()
    plan = json.loads((ROOT/"artifacts/goal_loop/run-20261231-ora/placementBuild3/policy.json").read_text())
    slots = [n+20 for n in plan["chosen"]["slots"]]
    units = [206]*24+[230]*8+[262]*8
    gpu = sum(n*u*4096 for n,u in zip(slots,units,strict=True))
    host = sum(units)*1048576-gpu
    scratch = max((256-n)*u*4096 for n,u in zip(slots,units))
    if gpu+scratch>5284<<20 or not all(8<=n<256 for n in slots):
        raise ValueError("invalid placement")
    # Do not reuse the final source tree or binaries of another experiment.
    cpp = edit((B/"runtime.cpp").read_text(),"4608ull << 20","5284ull << 20")
    cpp = edit(cpp,"98ull << 20","8ull << 20")
    cpp = edit(cpp,"mp.n_gpu_layers=99;", "CHECK(context==8192); mp.lazy_mode=LLAMA_LAZY_MODE_ON; mp.n_gpu_layers=99;")
    cpp = edit(cpp,"p.n_seq_max=context>8192 && !shared_archive ? 1 : 2;","p.n_seq_max=1;")
    (WORK/"runtime.cpp").write_text(cpp)
    (WORK/"policy.h").write_bytes((B/"policy.h").read_bytes())
    # Cold-only fixed bank. Read eight neighboring experts per projection.
    # 262 -> 8.19 MiB scratch, 98 -> 8 MiB pinned staging. The verifier
    # accesses exactly the same packed packets at their new addresses.
    mapped = (B/"mapped.h").read_text()
    a = mapped.index("    // One sequential pass")
    b = mapped.index("        Layer &s=state[l];",a)
    mapped = mapped[:a]+'''    CHECK(!reused && !independent && cold_bytes>0);
    constexpr int tile=8;
    std::vector<char> block(length(39,1)*tile);
    for(int l=0;l<layers;l++) {
'''+mapped[b:]
    a = mapped.index("        if(!reused) for(int m=0;m<3;m++)")
    b = mapped.index("            int i=l*experts+e",a)
    mapped = mapped[:a]+'''        for(int e=0;e<experts;e++) {
            const int slot=e%tile;
            if(!slot) for(int m=0;m<3;m++){
                const size_t stride=m==2 ? d:g;
                read_at(fd,block.data()+m*g*tile,stride*tile,offsets[l][m]+stride*e);
            }
'''+mapped[b:]
    a = mapped.index("            if(!discard_backup() || q<=1)")
    b = mapped.index("            control->bank[l][e].weights=",a)
    mapped = mapped[:a]+'''            CHECK(q==0 || q==1);
            memcpy(base,block.data()+g*slot,g);
            memcpy(base+g,block.data()+g*(tile+slot),g);
            memcpy(base+2*g,block.data()+g*tile*2+d*slot,d);
'''+mapped[b:]
    mapped = edit(mapped,"        if(reused) block.swap(next);","")
    # Retain at least 200 MiB above the observed overhead of the 140-slot run.
    mapped = edit(mapped,"(1800ull<<20)","(1360ull<<20)")
    (WORK/"mapped.h").write_text(mapped)
    header = (B/"speculation.h").read_text()
    header = edit(header,"==128 && std::count(row,row+experts,0)==128",
                  "==capacity[l] && std::count(row,row+experts,0)==experts-capacity[l]")
    header = edit(header,"    CHECK(layout && heatmap);",
                  "    CHECK(layout && heatmap);\n    static constexpr int capacity[layers]={"+",".join(map(str,slots))+"};")
    header = edit(header," : heat[l][e];"," : heat[l][e]+(on_gpu(bank[e].weights) ? 1. : 0.);")
    (WORK/"speculation.h").write_text(header)
    link(DF,dict(slots=slots,host=host,gpu=gpu,scratch=scratch,overhead=1360<<20))


def link(cuda, result, graph=None, context=None):
    if graph is None:
        graph = edit((DF/"graph.cpp").read_text(),
                     'tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);',
                     'tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_READ_LAZY);')
    (WORK/"graph.cpp").write_text(graph)
    (WORK/"unity.cpp").write_text(edit((DF/"unity.cpp").read_text(),str(DF/"graph.cpp"),str(WORK/"graph.cpp")))
    flags = ["g++","-std=c++17","-O3","-DNDEBUG","-fPIC","-mavx2","-mfma","-DGGML_BACKEND_SHARED",
             "-DGGML_SHARED","-DGGML_USE_CPU","-DLLAMA_SHARED","-DLLAMA_BUILD","-DGGML_USE_CUDA","-I/usr/local/cuda/include"]
    flags += ["-I"+str(x) for x in (B,SRC,SRC/"models",BASE,SRC.parent/"include",SRC.parent/"ggml/include")]
    subprocess.run([*flags,"-c",WORK/"unity.cpp","-o",WORK/"graph.o"],check=True)
    objs = sorted(f for f in OBJ.rglob("*.o") if not f.name.startswith("unity_10_cxx"))
    for unit,repl in (("llama-memory-recurrent","recurrent"),("llama-memory-hybrid-idx","archive-index"),
                      ("llama-context","context")):
        objs[objs.index(OBJ/(unit+".cpp.o"))] = DF/(repl+".o")
    if context:
        (WORK/"context.cpp").write_text(context)
        subprocess.run([*flags,"-c",WORK/"context.cpp","-o",WORK/"context.o"],check=True)
        objs[objs.index(DF/"context.o")] = WORK/"context.o"
    library = WORK/"live.so"
    subprocess.run([*flags,"-DBUDGET45_DENSE","-DBUDGET45_SPECULATIVE","-DBUDGET45_NATIVE_SWAP",
                    "-shared","-o",library,WORK/"runtime.cpp",WORK/"graph.o",*objs,DF/"native_swap.o",
                    "-L"+str(cuda),"-L"+str(BASE/"build/bin"),"-l:libggml-cuda.so.1","-lggml","-lggml-base",
                    "-lggml-cpu","-L/usr/local/cuda/lib64","-lcudart","-lpthread","-ldl","-Wl,-Bsymbolic",
                    "-Wl,-rpath,"+str(cuda)+":"+str(BASE/"build/bin")],check=True)
    files = [library,cuda/"libggml-cuda.so.1",DF/"draft.so"]
    result["hashes"]={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (OUT/"build.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    build()
