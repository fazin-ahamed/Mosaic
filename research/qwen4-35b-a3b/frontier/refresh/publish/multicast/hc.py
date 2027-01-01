"""Add the optional HC dispatch to the pinned CUDA fusion unit."""
from pathlib import Path
import hashlib

def patch(source, destination):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != '421a505bf5ab8a9eb3aa9a3746c6dbd1ee9a479f7b64511999c976a214b01f37':
        raise ValueError('Expected the pinned MSC 3060 fusion.cu')
    s = data.decode()
    # Use the backend's existing allocation dependencies for the two
    # branches. Keep this check independent of the current token batch.
    matcher = 'static bool ggml_cuda_match_shared_expert('
    assert s.count(matcher)==1
    s=s.replace(matcher,'''bool mosaic_try_shared_rows(ggml_backend_cuda_context &, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, bool);

static int mosaic_joint_mode() {
    static const int mode=[] {
        const char *v=getenv("MOSAIC_JOINT");
        return v && !strcmp(v,"2") ? 2 : int(v && !strcmp(v,"1"));
    }();
    return mode;
}

static bool mosaic_mixed_pair(const ggml_tensor *w, const ggml_tensor *other) {
    static const bool enabled=[] {
        const auto eq=[](const char *k,const char *expected) {
            const char *v=getenv(k);
            return v && !strcmp(v,expected);
        };
        return eq("MOSAIC_SHARED_ROWS","1") && eq("MOSAIC_MULTICAST","4") &&
               eq("MOSAIC_ROOT_CACHE","1") && eq("MOSAIC_ROOT_OVERLAP","1") &&
               eq("MOSAIC_ROOT_BATCH_LOAD","1") && eq("MOSAIC_Q8_ROWS","1") &&
               eq("MOSAIC_FUSED_PREP","1") &&
               ((eq("MOSAIC_ROOT_TILE","1") && eq("MOSAIC_DENSE","1")) ||
                (eq("MOSAIC_ROOT_TILE","check") && eq("MOSAIC_DENSE","check")));
    }();
    return enabled && (w->type==GGML_TYPE_IQ2_XXS || (mosaic_joint_mode() && w->type==GGML_TYPE_IQ2_XS)) && other->type==GGML_TYPE_Q8_0 &&
           w->ne[0]==2048 && w->ne[1]==512 && w->ne[2]==256 &&
           !strcmp(ggml_backend_buffer_name(w->buffer),"MosaicMapped0");
}

'''+matcher)
    for cond in ('weight->type != shared_weight->type','weight->nb[1] != shared_weight->nb[1]'):
        assert s.count(cond)==1
        s=s.replace(cond,'('+cond+' && !mosaic_mixed_pair(weight,shared_weight))')
    call='            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);'
    block=call+'\n            return 5;'
    assert s.count(block)==1
    s=s.replace(block, '''            if (up->src[0]->type == fusion.shared_up->type) {
    '''+call+'''
                return 5;
            }
            if (mosaic_joint_mode() && i+7<cgraph->n_nodes) {
                auto **n=cgraph->nodes+i;
                const int pair[]={i+6,i+7};
                const ggml_op ops[]={GGML_OP_MUL_MAT_ID,GGML_OP_MUL_MAT};
                if (ggml_can_fuse_subgraph_ext(cgraph,pair,2,ops,pair,2) &&
                    !ggml_get_src_scale(n[6],0) && !ggml_get_src_scale(n[7],0) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph,i+6,2,pair,2) &&
                    mosaic_try_shared_rows(*cuda_ctx,routed,shared,n[6],n[7],mosaic_joint_mode()==2)) return 7;
            }
            if (mosaic_try_shared_rows(*cuda_ctx,routed,shared,nullptr,nullptr,false)) return 5;''')
    # Down weights are independent leaves. Move the shared projection before
    # allocation only when both branches consume this exact pair of GLUs.
    anchor='            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'''
            auto **n=cgraph->nodes+i;
            if (mosaic_joint_mode() && i+7<cgraph->n_nodes &&
                mosaic_mixed_pair(up->src[0],n[5]->src[1]->src[0]) &&
                n[6]->op==GGML_OP_MUL_MAT_ID && n[6]->src[1]==n[2] && n[6]->src[2]==up->src[2]) {
                for (int k=i+7;k<cgraph->n_nodes;k++) {
                    auto *v=cgraph->nodes[k];
                    if (v->op==GGML_OP_MUL_MAT_ID) break;
                    if (v->op==GGML_OP_MUL_MAT && v->src[1]==n[5] && v->src[0]->op==GGML_OP_NONE &&
                        !ggml_get_src_scale(v,0) && !ggml_get_src_scale(n[6],0)) {
                        std::rotate(n+7,cgraph->nodes+k,cgraph->nodes+k+1);
                        params->add_alloc_dep(params->user_data, n[2], n[7]);
                        params->add_alloc_dep(params->user_data, up->src[2], n[7]);
                        break;
                    }
                }
            }''')
    body = Path(__file__).with_suffix('.cuh').read_text()
    body += '\n'+Path(__file__).with_name('qsa.cuh').read_text()
    body += '\n'+Path(__file__).with_name('group.cuh').read_text()
    # Keep the gather inputs live until the score output is allocated.
    anchor='        ggml_cuda_gather_ssm_conv_state(cgraph, i, params);'
    assert s.count(anchor)==1
    s=s.replace(anchor, anchor+'''
        if (mosaic_group_mode() && cgraph->nodes[i]->op==GGML_OP_MUL_MAT &&
            ggml_cuda_info().devices[cuda_ctx->device].cc==GGML_CUDA_CC_AMPERE_GA10X) {
            const int count=mosaic_group_size(cgraph,i,true);
            if (count) add_alloc_deps(i,i+count-1);
        }
        if (cgraph->nodes[i]->op==GGML_OP_GET_ROWS && i+4<cgraph->n_nodes &&
            cgraph->nodes[i+4]->op==GGML_OP_LIGHTNING_INDEXER && cgraph->nodes[i+4]->ne[1]==1 &&
            cgraph->nodes[i]->ne[0]==34 && cgraph->nodes[i]->type==GGML_TYPE_I32) {
            const char *v=getenv("MOSAIC_QSA");
            if (v && !strcmp(v,"1")) add_alloc_deps(i,i+4);
        }''')
    point = 'int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {'
    assert s.count(point) == 1
    destination.write_text(s.replace(point, body+'\n'+point+'''
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT) {
        if (int skip=mosaic_group_fuse(*cuda_ctx,cgraph,i)) return skip;
    }
    if (cgraph->nodes[i]->op == GGML_OP_GET_ROWS || cgraph->nodes[i]->op == GGML_OP_CUSTOM) {
        if (int skip=mosaic_qsa_fuse(*cuda_ctx,cgraph,i)) return skip;
    }
    if (cgraph->nodes[i]->op == GGML_OP_UNARY && mosaic_hc_post_fuse(*cuda_ctx,cgraph,i)) return 7;
    if (cgraph->nodes[i]->op == GGML_OP_SCALE && mosaic_hc_fuse(*cuda_ctx,cgraph,i)) return 3;
'''))
