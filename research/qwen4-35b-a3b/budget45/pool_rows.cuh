// The generic row builder recomputes the same stable rank for each cell
// of a pool. Cooperate across 16 lanes once, then emit its four cells.
template<typename T>
static __global__ void budget_pool_rank(const int *top, const float *scores,
        const int *cells, const int *tail, T *dst, int pools, int n_kv, int n_res) {
    const int t=threadIdx.x, token=blockIdx.y;
    int d, c=-1;
    if (blockIdx.x<32) {
        const int pick=blockIdx.x*16+t/16, lane=t%16;
        top+=512*token;
        __shared__ int ids[512];
        ids[t]=top[t];
        ids[t+256]=top[t+256];
        __syncthreads();
        const int p=ids[pick];
        int rank=0;
#pragma unroll
        for (int j=lane;j<512;j+=16)
            rank+=ids[j]<p || (ids[j]==p && j<pick);
        rank=warp_reduce_sum<16>(rank);
        if (lane>=4) return;
        d=rank*4+lane;
        if (p>=0 && p<pools && scores[token*pools+p]>-INFINITY) c=cells[4*p+lane];
    } else {
        d=2048+t;
        if (d>=n_res) return;
        if (t<3) c=tail[token*3+t];
    }
    if (c<0 || c>=n_kv) c=-1;
    if constexpr (std::is_same_v<T,int>) dst[token*n_res+d]=c;
    else dst[token*n_res+d]=__float2half(c>=0 ? 0.f : -INFINITY);
}

static void budget_pool_rows(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *top=dst->src[0], *scores=dst->src[1], *cells=dst->src[2], *tail=dst->src[3];
    const int n=dst->ne[1], size=dst->ne[0];
    if (!budget_trial_active() || !scores || !cells || !tail ||
        dst->op_params[GGML_INTERNAL_OP_PARAMS+1]!=1 ||
        (dst->type!=GGML_TYPE_I32 && dst->type!=GGML_TYPE_F16) ||
        size<2051 || size>2304 || !ggml_is_matrix(dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_matrix(cells) || !ggml_is_contiguous(cells) || cells->ne[0]!=4 ||
        top->ne[0]!=512 || scores->ne[0]!=cells->ne[1] || tail->ne[0]!=3 ||
        !ggml_is_contiguous(top) || !ggml_is_contiguous(scores) || !ggml_is_contiguous(tail) ||
        ggml_nrows(top)!=n || ggml_nrows(scores)!=n || ggml_nrows(tail)!=n) {
        ggml_cuda_op_top_k_rows(ctx,dst);
        return;
    }
    auto launch=[&](auto *out) {
        budget_pool_rank<<<dim3(33,n),256,0,ctx.stream()>>>(
            (const int *)top->data,(const float *)scores->data,(const int *)cells->data,
            (const int *)tail->data,out,cells->ne[1],dst->op_params[GGML_INTERNAL_OP_PARAMS],size);
    };
    if (dst->type==GGML_TYPE_I32) launch((int *)dst->data);
    else launch((half *)dst->data);
}
