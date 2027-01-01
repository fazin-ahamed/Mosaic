"""Build private inference libraries. No changes to the installed llama.cpp tree."""
from pathlib import Path
import json, os, shlex, subprocess as sp, sys, textwrap

here = Path(__file__).resolve().parent
edges = os.getenv('BUDGET45_EDGES') == '1'
if edges:
    sys.path.insert(0,str(here.parent/'frontier/refresh/publish/multicast'))
    import packed_index
out = here/os.environ.get('BUDGET45_BUILD','build')
palisade = any(part.startswith('palisade') for part in sys.argv[1:])
if palisade and (out.parent != here/'build' or not out.name.startswith('palisade_')):
    raise ValueError('select a private build/palisade_* directory')
out.mkdir(parents=True,exist_ok=True)
if palisade:
    # nvcc can abort in cudafe when a desktop tmpfs reaches its per-user
    # quota. Keep these large preprocessing files in the private build.
    import tempfile
    scratch = tempfile.TemporaryDirectory(dir=out, prefix='nvcc-')
    os.environ['TMPDIR'] = scratch.name
root = Path(os.getenv('MSC_BUILD', Path.home()/'Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc'))
build = root/'build'
src = root/'llama/src'
cuda = root/'llama/ggml/src/ggml-cuda'
obj = build/'src/CMakeFiles/llama.dir'
def patch(s, old, new):
    if s.count(old) != 1:
        raise ValueError('unsupported build: '+old)
    return s.replace(old, new)

def graph(dense=False, overlap=False, taps=False):
    path = src/'models/qwen4exp.cpp'
    s = patch(path.read_text(), '''tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);''', '''tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags | TENSOR_SKIP);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", il), {n_embd, n_ff_exp, n_expert}, flags | TENSOR_SKIP);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", il), {n_embd, n_ff_exp, n_expert}, flags | TENSOR_SKIP);''')
    # The last layer must contribute all prompt routes, even with only last-row logits.
    s = patch(s, 'if (il == n_layer - 1 && crop_before_nextn(inp_out_ids))', 'if (false)')
    s = patch(s, 'if (crop_after_nextn(inp_out_ids))', 'if (inp_out_ids)')
    # The n-gram embedding rows for the current token are known together.
    # Give the kernel read-ahead hints for misses before the blocking gather.
    s = patch(s, '            reader.gather(idx,rows);', '''
#if defined(__linux__)
            if (n_tokens<=8) {
                std::lock_guard<std::mutex> guard(reader.lock);
                for (auto row : idx) {
                    if (row>=0 && row<reader.n && reader.tags[size_t(row)%reader.slots]!=row &&
                        reader.hot_tags[(uint32_t(row)*0x9e3779b9u)>>19]!=row) {
                        (void)posix_fadvise(reader.fd,reader.offset+size_t(row)*reader.bytes,
                                           reader.bytes,POSIX_FADV_WILLNEED);
                    }
                }
            }
#endif
            reader.gather(idx,rows);''')
    a = s.index('    ggml_tensor * moe_out =', s.index('::build_layer_ffn('))
    b = s.index('    cb(moe_out,', a)
    s = s[:a] + '''
    GGML_ASSERT(n_expert == 256 && n_expert_used == 8 && n_embd == 2048 && il < 40);
    GGML_ASSERT(hparams.expert_weights_scale == 0 || hparams.expert_weights_scale == 1);
    ggml_tensor * scores = ggml_soft_max(ctx0, build_lora_mm(model.layers[il].ffn_gate_inp, cur));
    ggml_tensor * ids = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, scores, 8));
    int64_t rows = cur->ne[1];
    ggml_tensor * w = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, scores, 1, 256, rows), ids);
    w = ggml_reshape_2d(ctx0, w, 8, rows);
    w = ggml_div(ctx0, w, ggml_clamp(ctx0, ggml_sum_rows(ctx0, w), 6.103515625e-5f, INFINITY));
    ggml_tensor * inputs[] = {ggml_cont(ctx0, cur), ids, w};
    ggml_tensor * moe_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2048, rows, 1, 1,
        inputs, 3, nullptr, 1, (void *)"budget45_moe");
    moe_out->op_params[GGML_INTERNAL_OP_PARAMS] = il;
''' + s[b:]
    if dense:
        # The single-row operators have their own CUDA lowering. Keep the
        # ordinary graph for prompt batches and for adapter projections.
        a = s.index('    ggml_tensor * ids = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, scores, 8));')
        b = s.index('    moe_out->op_params', a)
        s = s[:a] + '''
    ggml_tensor * moe_out;
    if (cur->ne[1] == 1) {
        ggml_tensor * inputs[] = {ggml_cont(ctx0, cur), scores};
        moe_out = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2048, 1, 1, 1,
            inputs, 2, nullptr, 1, (void *)"budget45_route");
    } else {
''' + textwrap.indent(s[a:b].replace('ggml_tensor * moe_out =', 'moe_out ='), '    ') + '    }\n' + s[b:]
        anchor = '    cb(xn, "hc_norm", il);'
        s = patch(s, anchor, anchor + '''
    if (nt == 1 && il >= 0 && cparams.fused_dsv4_hc_pre && loras->empty() &&
        n_embd == 2048 && hc == 4 && w_down_inject && w_down_inject->type == GGML_TYPE_Q8_0 &&
        w_down_inject->ne[1] == 260 && w_up->type == GGML_TYPE_Q4_K &&
        w_up->ne[0] == 256 && xn->type == GGML_TYPE_F32) {
        ggml_tensor * inputs[] = {xn, w_down_inject, w_up};
        ggml_tensor * both = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd + hc, 1, 1, 1,
            inputs, 3, nullptr, 1, (void *)"budget45_hc");
        return {ggml_view_2d(ctx0, both, n_embd, 1, both->nb[1], 0),
                ggml_view_2d(ctx0, both, hc, 1, both->nb[1], n_embd*sizeof(float))};
    }''')
        # Prepare the contribution of known predecessors for the next
        # n-gram hash. The callback can issue I/O but cannot select a token.
        s = patch(s, 'class llm_graph_input_qwen4exp_ple :', '#include "' + str(here/'head_hint.h') + '"\nclass llm_graph_input_qwen4exp_ple :')
        anchor = '        for (int64_t n = 2; n <= n_gram; ++n) {'
        s = patch(s, anchor, '''
        if (n_tokens == 1 && n_heads == (n_gram - 1)*per_gram) {
            hint_model = &static_cast<const llama_model_qwen4exp &>(model);
            hint_prefix.resize(n_heads);
            uint64_t mix = 0;
            for (int64_t n = 2; n <= n_gram; ++n) {
                mix ^= uint64_t(ctx[0] == eos ? eos : ctx[n-2]) * hparams.ple_layer_multipliers[n-1];
                for (int64_t g = 0; g < per_gram; ++g) hint_prefix[(n-2)*per_gram+g] = mix;
            }
        } else {
            hint_prefix.clear();
        }
''' + anchor)
    if overlap:
        s = patch(s, 'ggml_tensor * inputs[] = {xn, w_down_inject, w_up};', """
        const bool fused = ggml_is_contiguous(x) && x->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(w_norm) && w_norm->type == GGML_TYPE_F32 &&
            ggml_nelements(w_norm) == n_embd*hc;
        ggml_tensor * inputs[] = {fused ? x : xn, w_down_inject, w_up, w_norm};""")
        s = patch(s, 'inputs, 3, nullptr, 1, (void *)"budget45_hc");', """
            inputs, fused ? 4 : 3, nullptr, 1, (void *)"budget45_hc");
        if (fused) memcpy(&both->op_params[GGML_INTERNAL_OP_PARAMS], &hparams.f_norm_rms_eps, sizeof(float));""")
        anchor = '    ggml_tensor * scores = ggml_soft_max(ctx0, build_lora_mm(model.layers[il].ffn_gate_inp, cur));'
        s = patch(s, anchor, '''
    const auto & ff = model.layers[il];
    if (cur->ne[1] == 1 && loras->empty() && ff.ffn_gate_inp_shexp &&
        ff.ffn_up_shexp && ff.ffn_gate_shexp && ff.ffn_down_shexp &&
        ff.ffn_gate_inp->type == GGML_TYPE_F32 && ff.ffn_gate_inp_shexp->type == GGML_TYPE_F32 &&
        ff.ffn_up_shexp->type == GGML_TYPE_Q8_0 && ff.ffn_gate_shexp->type == GGML_TYPE_Q8_0 &&
        ff.ffn_down_shexp->type == GGML_TYPE_Q8_0 && ff.ffn_up_shexp->ne[1] == 512) {
        ggml_tensor * inputs[] = {ggml_cont(ctx0, cur), ff.ffn_gate_inp, ff.ffn_gate_inp_shexp,
            ff.ffn_gate_shexp, ff.ffn_up_shexp, ff.ffn_down_shexp};
        ggml_tensor * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, 2048, 1, 1, 1,
            inputs, 6, nullptr, 1, (void *)"budget45_overlap");
        out->op_params[GGML_INTERNAL_OP_PARAMS] = il;
        return out;
    }
''' + anchor)
    if taps:
        # A verifier scores every position. Prompt batches only expose their
        # final token and must use the original prefill graph.
        multi = '(cparams.n_rs_seq && n_tokens == n_outputs && n_tokens <= 8)'
        s = patch(s, 'if (nt == 1 && il >= 0', f'if ((nt == 1 || {multi}) && il >= 0')
        s = patch(s, 'n_embd + hc, 1, 1, 1,', 'n_embd + hc, nt, 1, 1,')
        s = patch(s, 'both, n_embd, 1, both->nb[1], 0',
                  'both, n_embd, nt, n_embd*sizeof(float), 0')
        s = patch(s, 'both, hc, 1, both->nb[1], n_embd*sizeof(float)',
                  'both, hc, nt, hc*sizeof(float), nt*n_embd*sizeof(float)')
        s = patch(s, 'if (cur->ne[1] == 1 && loras->empty() && ff.',
                  f'if ((cur->ne[1] == 1 || {multi}) && loras->empty() && ff.')
        s = patch(s, '2048, 1, 1, 1,\n            inputs, 6,',
                  '2048, cur->ne[1], 1, 1,\n            inputs, 6,')
        # DFlash2 needs the first hc_mixed stream at each enabled layer.
        a = s.index('        if ((size_t) il < cparams.embeddings_layer_inp.size()')
        b = s.index('        if (hparams.is_ple(il))', a)
        capture = s[a:b].replace('hc_stream_mean(ctx0, res_hc)', 'cur')
        anchor = '        ggml_tensor * cur = attn_mix.cur;'
        s = patch(s[:a]+s[b:], anchor, anchor+'\n'+capture)
    if taps and edges:
        s=packed_index.patch(s)
    (out/'graph.cpp').write_text(s)
    unit = (obj/'Unity/unity_10_cxx.cxx').read_text()
    (out/'unity.cpp').write_text(patch(unit, str(path), str(out/'graph.cpp')))
    sp.run(flags+['-c',out/'unity.cpp','-o',out/'graph.o'],check=True)

def overlap_headers():
    # Keep the frozen controller as the single source of the admission policy.
    # Expose its warp and tile bodies only to the private single-token build.
    private = out/'overlap_headers'
    private.mkdir(exist_ok=True)
    s = (here/'mapped.cuh').read_text()
    s = patch(s, 'static __global__ void decide(', 'static __device__ __forceinline__ void decide_warp(')
    s = patch(s, '// Read a cold expert exactly once. The exchange completes before GU/down.', """
static __global__ void decide(Control *state, int l, const int *ids, const float *w, Expert *table) {
    decide_warp(state,l,ids,w,table);
}

// Read a cold expert exactly once. Only inactive victims are overwritten.""".lstrip())
    s = patch(s, 'static __global__ void exchange(Control *state,int l) {',
              'static __device__ __forceinline__ void exchange_tiles(Control *state,int l,int blocks) {')
    s = patch(s, 'blockIdx.x*blockDim.x+threadIdx.x;j<state->stride[l]/16;j+=gridDim.x*blockDim.x',
              """(blockIdx.x*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x;
            j<state->stride[l]/16;j+=blocks*blockDim.x*blockDim.y""")
    (private/'mapped.cuh').write_text(s + """
static __global__ void exchange(Control *state,int l) {
    exchange_tiles(state,l,gridDim.x);
}
""")
    # Diagnostics must still point at the original expert kernels.
    src = here/'mixed.cuh'
    (private/'mixed.cuh').write_text(f'#line 1 {json.dumps(str(src))}\n' + src.read_text())

def gpu(dense=False, overlap=False, stationary=False, verifier=False, only=None, wide=False):
    source = cuda/'internal-ops.cu'
    s = patch(source.read_text(), 'static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {',
              '#include "mixed.cuh"\nstatic const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {\n'
              '    { "budget45_moe", budget_supported, budget_forward },')
    if dense:
        s = patch(s, '#include "mixed.cuh"', '#include "mixed.cuh"\n#include "dense.cuh"')
        s = patch(s, '    { "budget45_moe",', '''    { "budget45_route", budget_route_supported, budget_route },
    { "budget45_hc", budget_hc_supported, budget_hc },
    { "budget45_moe",''')
    if overlap:
        overlap_headers()
        s = patch(s, '#include "mixed.cuh"', '#include "overlap_headers/mixed.cuh"')
        s = patch(s, '#include "dense.cuh"', '#include "dense.cuh"\n#include "overlap.cuh"')
        if stationary:
            s = '#define BUDGET45_STATIONARY\n' + s
        s = patch(s, '    { "budget45_route",', '''    { "budget45_overlap", overlap_supported, overlap_forward },
    { "budget45_route",''')
    if verifier:
        s=patch(s,'#include "overlap_headers/mixed.cuh"',
                '#include "overlap_headers/mixed.cuh"\n#include "pool_rows.cuh"')
        s=patch(s,'ggml_cuda_op_top_k_rows','budget_pool_rows')
    (out/'internal.cu').write_text(s)
    # Streamed prompt loads synchronize and do host I/O. Capture only mapped
    # decode and frozen trials, whose pointers stay valid across steps.
    core = cuda/'ggml-cuda.cu'
    gated = patch(core.read_text(), '    if (graph->is_enabled()) {\n        // graph->uid',
        '    if (budget_can_capture() && graph->is_enabled()) {\n        // graph->uid')
    if dense:
        mm = '        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);'
        gated = patch(gated, mm, '''
        extern bool budget_dense(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *);
        if (fold || !budget_can_capture() || !budget_dense(ctx, src0, src1, dst)) {
    ''' + mm + '''
        }''')
    if verifier:
        # The original cache keys by first node. Rebuilding the graph for
        # a shorter trial can reuse the same node address and evict the
        # wider graph. Use distinct bytes of that node as opaque keys,
        # preserving ggml's compatibility and property checks.
        gated=patch(gated,'    return cgraph->nodes[0];',"""
    if (budget_trial_active()) {
        auto *last=cgraph->nodes[cgraph->n_nodes-1];
        if (last->ne[0]==248320 && last->ne[1]>=2 && last->ne[1]<=8)
            return reinterpret_cast<const char *>(cgraph->nodes[0])+last->ne[1]-1;
    }
    return cgraph->nodes[0];""")
        # For 1..4 columns the sm_86 MMVQ template uses four warps. Share
        # the weights, bypassing few-row MMQ's different reduction. Otherwise
        # use separate channels to keep the single-column reduction.
        anchor='    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {'
        gated=patch(gated,anchor,"""
    if (budget_trial_active() && ne11 > 1 && ne11 <= 8 &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_matrix(dst) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] >= 256 && dst->ne[1] == ne11) {
        if (ne11 <= 4 && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
            ggml_is_contiguous(dst) && (src0->type == GGML_TYPE_Q4_K ||
            src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
            src0->type == GGML_TYPE_Q8_0)) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, nullptr);
            return false;
        }
        ggml_tensor x=*src1, y=*dst;
        for (auto * t : {&x, &y}) {
            t->ne[2] = t->ne[1];
            t->ne[1] = 1;
            t->nb[2] = t->nb[1];
        }
        y.src[1] = &x;
        return ggml_cuda_mul_mat(ctx, src0, &x, &y);
    }
""" + anchor)
        # ggml swaps the single-row TopK kernel for a radix selector on
        # larger batches. A tied pool at the cutoff can change the KV list.
        # Keep the serial selector where QSA actually drops pools.
        topk='            ggml_cuda_op_top_k(ctx, dst);'
        gated=patch(gated,topk,"""
            if (budget_trial_active() && dst->ne[1] > 1 &&
                dst->src[0]->ne[0] > dst->ne[0] && ggml_is_matrix(dst)) {
                ggml_tensor x=*dst->src[0], y=*dst;
                GGML_ASSERT(ggml_is_matrix(&x) && x.ne[1] == y.ne[1]);
                x.ne[1] = y.ne[1] = 1;
                y.src[0] = &x;
                for (int i=0; i<dst->ne[1]; ++i) {
                    x.data = (char *) dst->src[0]->data + i*x.nb[1];
                    y.data = (char *) dst->data + i*y.nb[1];
                    ggml_cuda_op_top_k(ctx, &y);
                }
            } else {
                ggml_cuda_op_top_k(ctx, dst);
            }""") if not edges else gated
        gated='extern "C" bool budget_trial_active();\n'+gated+'\n#include "winners.cuh"\n'
    if wide:
        if not edges or not verifier: raise ValueError('wide verifier requires the edge cache')
        gated=patch(gated,'if (ne11 <= 4 && ggml_is_contiguous(src0)',
                         'if (ne11 <= 8 && ggml_is_contiguous(src0)')
    (out/'core.cu').write_text('extern "C" bool budget_can_capture();\n'+gated)
    commands = sp.check_output(['ninja','-C',build,'-t','commands'],text=True).splitlines()
    o = 'ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/internal-ops.cu.o'
    units = {source:'internal', core:'core'}
    if wide:
        # On sm_86 the default 5..8-column launch halves the warp count.
        # Share the matrix across the full block with serial reduction order.
        mmvq=cuda/'mmvq.cu'
        signature='mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {'
        text=patch(mmvq.read_text(),signature,signature+'''
    if (table_id==MMVQ_PARAMETERS_GENERIC && ncols_dst>=5 && ncols_dst<=8 &&
        (type==GGML_TYPE_Q4_K || type==GGML_TYPE_Q5_K || type==GGML_TYPE_Q6_K || type==GGML_TYPE_Q8_0))
        return 4;
''')
        (out/'mmvq.cu').write_text(text)
        units[mmvq]='mmvq'
    if verifier:
        # Fused RMSNorm + IMRoPE changes its reduction tree from 256 to 64
        # threads for batched 256-wide heads. Keep the decode reduction.
        rope = cuda/'rope.cu'
        code = patch(rope.read_text(), '        if (nchannels == 1 && nsamples == 1) {',
                     '        if ((nchannels == 1 || budget_trial_active()) && nsamples == 1) {')
        (out/'rope.cu').write_text('extern "C" bool budget_trial_active();\n'+code)
        units[rope]='rope'
        index = cuda/'lightning-indexer.cu'
        marker = 'void ggml_cuda_lightning_indexer('
        code = patch(index.read_text(), marker,
                     '#include "index.cuh"\nextern "C" bool budget_trial_active();\n'+marker)
        branch = '    if (n_embd == 128 && n_head == 64) {'
        code = patch(code, branch, """
    if (n_embd==128 && n_head==4 && n_stream==1 && n_batch<=4 && n_kv>0 &&
        k->type==GGML_TYPE_Q4_0 && nbk2==72 && nbq1==512 && nbq2==2048 &&
        nbw1==16 && budget_trial_active()) {
        budget_index4<<<dim3((n_kv+31)/32,n_batch),dim3(32,8),0,ctx.stream()>>>(
            (const float4 *)q_d,k_d,w_d,m_d,dst_d,n_kv,nbm1/sizeof(half),nb1/sizeof(float));
        return;
    }
""" + branch)
        if edges:
            # DeviceTopK explicitly permits an arbitrary winner at the
            # cutoff. Select the same set in one- and multi-row QSA, in
            # one dispatch. The radix gather resolves ties by pool ID.
            selector=cuda/'top-k.cu'
            anchor='    if (bitonic_short || bitonic_few_rows) {'
            stable=patch(selector.read_text(),anchor,'''
    if (k==512 && ncols>k && nrows<=8 && ggml_is_matrix(src0)) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }
''' + anchor)
            (out/'selector.cu').write_text(stable)
            units[selector]='selector'
            start=code.index('    if (n_embd==128 && n_head==4')
            end=code.index(branch,start)
            q8=code[start:end].replace('GGML_TYPE_Q4_0','GGML_TYPE_Q8_0').replace('nbk2==72','nbk2==136')
            code=code[:start]+q8.replace('budget_index4<<<','budget_index4<GGML_TYPE_Q8_0><<<')+code[start:]
            gather=cuda/'getrows.cu'
            (out/'gather.cu').write_text(packed_index.cuda_gather(gather.read_text()))
            units[gather]='gather'
        if wide: code=code.replace('n_batch<=4 && n_kv>0','n_batch<=8 && n_kv>0')
        (out/'index.cu').write_text(code)
        units[index]='index'
        # QSA gives each query a separate cell list (Q.ne[3]). Preserve the
        # single-query split-K reduction while launching all lists together.
        # Use a private template name to avoid colliding with other KV types.
        vec = cuda/'template-instances/fattn-vec-instance-q4_0-q4_0.cu'
        fa = patch((cuda/'fattn-common.cuh').read_text(),
            'const int nblocks_total = ntiles_dst * parallel_blocks_test;',
            'const int nblocks_total = (budget_trial_active() && kv_rows ? ntiles_dst / Q->ne[3] : ntiles_dst) * parallel_blocks_test;')
        (out/'trial-fattn.cuh').write_text('extern "C" bool budget_trial_active();\n#define launch_fattn budget_launch_fattn\n'+fa)
        body = patch((cuda/'fattn-vec.cuh').read_text(), '#include "fattn-common.cuh"', '#include "trial-fattn.cuh"')
        (out/'vec.cu').write_text(patch(vec.read_text(), '#include "../fattn-vec.cuh"', body))
        units[vec]='vec'
        if edges:
            vec8=cuda/'template-instances/fattn-vec-instance-q8_0-q8_0.cu'
            (out/'vec8.cu').write_text(patch(vec8.read_text(), '#include "../fattn-vec.cuh"', body))
            units[vec8]='vec8'
        if palisade:
            from palisade_build import prepare
            prepare(build,cuda,out,units,patch)

    targets = [' -c '+str(path)+' ' for path,name in units.items() if only is None or name in only]
    for target in targets + [' -o bin/libggml-cuda.so.1.2.0 ']:
        line = next(x for x in commands if target in x).removeprefix(': && ').removesuffix(' && :')
        for path,name in units.items():
            line = line.replace(o.replace('internal-ops',str(path.relative_to(cuda).with_suffix(''))),str(out/(name+'.o')))
            line = line.replace(str(path),str(out/(name+'.cu')))
        args = [a for a in shlex.split(line) if not a.startswith('-Wl,--dependency-file=')]
        if '-c' in args:
            args[1:1] = ['-I'+str(cuda),'-I'+str(here)]
            if wide: args.insert(1,'-DBUDGET45_WIDE')
        else:
            args[args.index('-o')+1] = str(out/'libggml-cuda.so.1')
        sp.run(args,cwd=build,check=True)

def test():
    sp.run(flags+['-shared','-o',out/'check.so',here/'verify.cpp','-L'+str(out),
                  '-L'+str(build/'bin'),'-l:libggml-cuda.so.1','-lggml','-lggml-base',
                  '-L/usr/local/cuda/lib64','-lcudart','-Wl,-rpath,$ORIGIN:'+str(build/'bin')],check=True)

def archive_reader():
    # Scope translation to our private, read-only import of the legacy
    # single-sequence prefix. Normal serialization and native reads stay intact.
    s=(src/'llama-memory-recurrent.cpp').read_text()
    marker='bool llama_memory_recurrent::state_read_meta('
    s=patch(s,marker,'#include "archive.h"\nextern bool importing_committed_prefix;\n'+marker)
    old='if (rs_replay) {\n                io.read(&rs_pend[i]'
    s=patch(s,old,old.replace('rs_replay','rs_replay && !importing_committed_prefix'))
    a=s.index('bool llama_memory_recurrent::state_read_data(')
    b=s.index('    return true;\n}',a)
    part=s[a:b]
    anchor='        // Read row size of key'
    part=patch(part,anchor,"""        if (rs_replay && importing_committed_prefix) {
            if (cell_count != 1) return false;
            if (!read_committed_row(io, r_l[il], head, hparams.ssm_d_conv - 1, n_rs_seq + 1)) return false;
            const int64_t ple_window = (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size;
            if (p_l[il] && !read_committed_row(io, p_l[il], head, ple_window, n_rs_seq + 1)) return false;
            continue;
        }
""" + anchor)
    part=patch(part,'    if (rs_replay) {','    if (rs_replay && !importing_committed_prefix) {')
    (out/'recurrent.cpp').write_text(s[:a]+part+s[b:])
    sp.run(flags+['-I'+str(here),'-c',out/'recurrent.cpp','-o',out/'recurrent.o'],check=True)

def archive_index():
    # The second slot owns a checkpoint, never a second query. Size the
    # allocation probe for one active list. Real batches still determine
    # every new pool and can grow scratch on restore.
    unit=src/'llama-memory-hybrid-idx.cpp'
    code='extern bool budget_archive_fork();\n'+unit.read_text()
    code=patch(code,'st.n_pool_ub   = st.n_pool_real;', '''st.n_pool_ub   = budget_archive_fork()
            ? idx->get_size()/mem->get_kpool() : st.n_pool_real;''')
    code=patch(code,'if (idx->get_n_seq_max()==1 && mem->get_kpool_by_order())',
               'if ((idx->get_n_seq_max()==1 || budget_archive_fork()) && mem->get_kpool_by_order())')
    # The ordinary order-based row builder already emits the active list
    # in logical rank order. Use it only when every archived cell aliases
    # the identical prefix and no inactive pool needs a scatter.
    a=code.index('    if (by_order && kpool==4 && n_stream_kv==1')
    b=code.index('        GGML_ASSERT(n_pool_real < n_pool);',a)
    fast=code[a:b].replace('st.n_pool_real','active_real')
    code=code[:a]+'''
    const auto & backup = lay.seqs[1];
    const bool alias = budget_archive_fork() && sid==0 && ubatch->n_seqs_unq==1 &&
        st.n_pool_real==st.n_pool_ub+backup.pools.size() &&
        backup.cells.size()<=only.cells.size() &&
        std::equal(backup.cells.begin(),backup.cells.end(),only.cells.begin()) &&
        std::find(st.is_new.begin()+st.n_pool_ub,st.is_new.end(),st.generation)==st.is_new.end();
    const uint32_t active_real=alias ? st.n_pool_ub : st.n_pool_real;
'''+fast+code[b:]
    (out/'archive-index.cpp').write_text(code)
    sp.run(flags+['-c',out/'archive-index.cpp','-o',out/'archive-index.o'],check=True)

def host(vision=False, dense=False, speculative=False):
    objs = sorted(f for f in obj.rglob('*.o') if not f.name.startswith('unity_10_cxx'))
    # libmtmd depends on libllama. Satisfy that dependency with the private
    # model already linked here so two registries don't share destructors.
    extra=['-DBUDGET45_VISION','-I'+str(src.parent/'tools/mtmd'),
           '-Wl,-soname,libllama.so.1','-lmtmd'] if vision else []
    if dense:
        extra.append('-DBUDGET45_DENSE')
    if palisade:
        extra.append('-DBUDGET45_PALISADE')
    if speculative:
        extra.append('-DBUDGET45_SPECULATIVE')
        if edges:
            extra.append('-DBUDGET45_NATIVE_SWAP')
            sp.run(['nvcc','-std=c++17','-O3','-arch=sm_86','-Xcompiler=-fPIC',
                    '-c',here/'native_swap.cu','-o',out/'native_swap.o'],check=True)
            objs.append(out/'native_swap.o')
        archive_reader()
        objs[objs.index(obj/'llama-memory-recurrent.cpp.o')]=out/'recurrent.o'
        archive_index()
        objs[objs.index(obj/'llama-memory-hybrid-idx.cpp.o')]=out/'archive-index.o'
        # Only skip the raw-logit copy for a private greedy block. Keep
        # prefill, hash diagnostics and any other consumers unchanged.
        copy='ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));'
        code=patch((src/'llama-context.cpp').read_text(),copy,
                   '''extern bool budget_read_greedy(ggml_backend_t, const ggml_tensor *);
                if (!budget_read_greedy(backend_res,t_logits)) '''+copy)
        (out/'context.cpp').write_text(code)
        sp.run(flags+['-c',out/'context.cpp','-o',out/'context.o'],check=True)
        objs[objs.index(obj/'llama-context.cpp.o')]=out/'context.o'
    sp.run(flags+['-shared','-o',out/('vision.so' if vision else 'live.so'),here/'runtime.cpp',out/'graph.o',*objs,
                  *extra,
                  '-L'+str(out),'-L'+str(build/'bin'),'-l:libggml-cuda.so.1','-lggml','-lggml-base',
                  '-lggml-cpu','-L/usr/local/cuda/lib64','-lcudart','-lpthread','-ldl','-Wl,-Bsymbolic',
                  '-Wl,-rpath,$ORIGIN:'+str(build/'bin')],check=True)

flags = ['g++','-std=c++17','-O3','-DNDEBUG','-fPIC','-mavx2','-mfma','-DGGML_BACKEND_SHARED',
         '-DGGML_SHARED','-DGGML_USE_CPU','-DLLAMA_SHARED','-DLLAMA_BUILD','-DGGML_USE_CUDA',
         '-I/usr/local/cuda/include'] + ['-I'+str(x) for x in [src,src/'models',root,src.parent/'include',src.parent/'ggml/include']]
def dense(overlap=False, stationary=False):
    graph(True, overlap)
    gpu(True, overlap, stationary)
    host(dense=True)
    test()
    host(vision=True, dense=True)

def speculative():
    graph(True, True, True)
    gpu(True, True, True, True)
    host(dense=True, speculative=True)
    draft()

def draft():
    sp.run(['nvcc','-std=c++17','-O3','-arch=sm_86','-Xcompiler=-fPIC,-mavx2','-shared',
            here/'dflash.cu','-lcublas','-o',out/'draft.so'],check=True)

for part in sys.argv[1:] or ('graph','gpu','host','test'):
    {'graph':graph,'gpu':gpu,'dense':dense,'overlap':lambda:dense(True),
     'stationary':lambda:dense(True, True),
     'speculative':speculative, 'draft':draft, 'palisade':speculative,
     'palisade_gpu':lambda:gpu(True,True,True,True,['core','vec','set_rows','convert','fattn']),
     'palisade_io':lambda:gpu(True,True,True,True,['set_rows','convert','fattn']),
     'palisade_host':lambda:host(dense=True,speculative=True),
     'palisade_vision':lambda:host(vision=True,dense=True),
     'spec_graph':lambda:graph(True,True,True),
     'spec_target':lambda:(graph(True,True,True),gpu(True,True,True,True)),
     'spec_gpu':lambda:gpu(True,True,True,True),
     'spec_wide':lambda:gpu(True,True,True,True,['internal','core','mmvq','index'],wide=True),
     'spec_core':lambda:gpu(True,True,True,True,['core','selector']),
     'spec_internal':lambda:gpu(True,True,True,True,['internal']),
     'spec_index':lambda:gpu(True,True,True,True,['index']),
     'spec_fa':lambda:gpu(True,True,True,True,['core','vec']),
     'spec_rope':lambda:gpu(True,True,True,True,['rope']),
     'spec_host':lambda:host(dense=True,speculative=True),
     'host':host,'test':test,'vision':lambda:host(True)}[part]()
