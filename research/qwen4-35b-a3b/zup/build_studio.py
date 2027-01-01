"""Build a matched Studio Qwen4 graph and CUDA library in a fresh worker directory."""
import json
import os
from pathlib import Path
import shlex
import subprocess as sp

from audit import DEST, ROOT, need, receipt, save, sha
from index import H, selected_scorer

BASE = Path(os.environ.get("MSC_BUILD", Path.home()/"Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc"))
BUILD = BASE/"build"
CUDA = BASE/"llama/ggml/src/ggml-cuda"
REFRESH = H.parent/"frontier/refresh"
RING = ROOT/"artifacts/goal_loop/run-20261230-serial/ring2"
WARP = ROOT/"artifacts/goal_loop/run-20261230-warp100/build3"
WORK = DEST/"work"


def edit(text, before, after):
    need(text.count(before) == 1, "unexpected source near "+before[:80])
    return text.replace(before, after)


def direct_graph(text):
    # Let GGML's existing lazy CPU backend map this table. Token gathering
    # stays in the original quantization, with only touched rows faulted in.
    text = edit(text, 'tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);',
                'tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_READ_LAZY);')
    # Keep the cell vector and full persistent key bank as graph dependencies.
    # The shape view supplies n_pool to the stock output constructor only.
    old = '    if (mode && (std::strcmp(mode, "ring") == 0 ||'
    text = edit(text, old, '''    const bool direct = pack8 && std::getenv("MOSAIC_DIRECT_INDEX") &&
        n_tokens >= 1 && n_tokens <= 4 && idx_dim == 128 && n_pool > 0 && n_pool <= pk->ne[1] &&
        pk->ne[0] == 128 && pk->nb[1] == 272 && ggml_is_matrix(pk) &&
        ggml_is_vector(cells) && ggml_is_contiguous(cells) && cells->type == GGML_TYPE_I32;
    if (direct) {
        pooled = ggml_view_3d(ctx0, pk, 128, 1, n_pool, 136, 272, 0);
    } else '''+old.lstrip())
    old = '    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);'
    text = edit(text, old, '    if (!direct) '+old.lstrip())
    old = '    cb(score, "indexer_score", il);'
    return edit(text, old, '''    if (direct) {
        score->src[1] = pk;
        score->src[4] = cells;
    }
'''+old)


def direct_cuda(text, reference=DEST.parent/"index4"):
    scorer = selected_scorer((H/"index.cuh").read_text())
    need(sha(scorer.encode()) == receipt(reference,"index.json")["hashes"]["indirect"],
         "scorer changed since differential test")
    mark = "void ggml_cuda_lightning_indexer("
    text = edit(text, mark, scorer+"\n"+mark)
    mark = "    const int device = ggml_cuda_get_device();"
    return edit(text, mark, r'''    if (const auto *cells = dst->src[4]) {
        const int count = dst->ne[0];
        GGML_ASSERT(n_embd == 128 && n_head == 4 && n_stream == 1 && n_batch >= 1 && n_batch <= 4);
        GGML_ASSERT(k->type == GGML_TYPE_Q8_0 && nbk1 == 272 && nbq1 == 512 && nbq2 == 2048 && nbw1 == 16);
        GGML_ASSERT(cells->type == GGML_TYPE_I32 && ggml_is_contiguous(cells) && cells->ne[0] == count);
        GGML_ASSERT(count > 0 && count <= k->ne[1] && m->ne[0] == count);
        static const bool logged = [] { fprintf(stderr, "Mosaic ZUP direct Q8 index\n"); return true; }();
        (void)logged;
        selected_index4<2,GGML_TYPE_Q8_0><<<dim3((count+31)/32,n_batch),dim3(32,8),0,ctx.stream()>>>(
            (const int *)cells->data,(const float4 *)q_d,k_d,w_d,m_d,dst_d,count,nbm1/sizeof(half),nb1/sizeof(float));
        return;
    }
'''+mark)


def compile_unit(db, original, source, obj, includes):
    entry, = [e for e in db if Path(e["file"]) == original]
    args = shlex.split(entry["command"])
    old = args[args.index("-o")+1]
    args[args.index("-o")+1] = str(obj)
    args[args.index("-c")+1] = str(source)
    args[1:1] = ["-I"+str(p) for p in includes]
    sp.run(args, cwd=BUILD, check=True)
    return old


def link(target, output, objects):
    line = sp.check_output(["ninja","-t","commands",target],cwd=BUILD,text=True).splitlines()[-1]
    args = shlex.split(line.removeprefix(": && ").removesuffix(" && :"))
    for name in objects:
        need(args.count(name)==1, name)
    args = [str(objects.get(a,a)) for a in args if not a.startswith("-Wl,--dependency-file=")]
    args[args.index("-o")+1] = str(output)
    sp.run(args, cwd=BUILD, check=True)


def main():
    WORK.mkdir()
    os.environ["TMPDIR"] = str(WORK)
    db = json.loads((BUILD/"compile_commands.json").read_text())
    graph = RING/"src/models/qwen4exp.cpp"
    (WORK/"graph.cpp").write_text(direct_graph(graph.read_text()))
    unity = RING/"unity_10_cxx.cxx"
    (WORK/"unity.cpp").write_text(edit(unity.read_text(),str(graph),str(WORK/"graph.cpp")))
    unit = compile_unit(db,BUILD/"src/CMakeFiles/llama.dir/Unity"/unity.name,
                        WORK/"unity.cpp",WORK/"graph.o",[RING/"src",graph.parent])
    link("bin/libllama.so.1.1.1",WORK/"libllama.so.1", {
        unit: WORK/"graph.o", "src/CMakeFiles/llama.dir/llama-model.cpp.o": RING/"llama-model.cpp.o"})
    print("Graph linked")
    cu = CUDA/"lightning-indexer.cu"
    (WORK/"direct.cu").write_text(direct_cuda(cu.read_text()))
    obj = compile_unit(db,cu,WORK/"direct.cu",WORK/"direct.o",[CUDA])
    prefix = "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/"
    link("bin/libggml-cuda.so.1.2.0",WORK/"libggml-cuda.so.1", {
        obj: WORK/"direct.o", prefix+"ggml-cuda.cu.o": REFRESH/"stage95.o",
        prefix+"mmvq.cu.o": WARP/"mmvq.o", prefix+"fusion.cu.o": WARP/"fusion.o"})
    result = {p.name:sha(p.read_bytes()) for p in WORK.glob("*.so.1")}
    save("libraries.json",result)
    print(result)


if __name__ == "__main__":
    main()
