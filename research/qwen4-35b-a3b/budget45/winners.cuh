// Private, single-stream greedy verifier. All vocabulary rows participate.
// Break ties by lowest token ID, including across separate thread blocks.
struct BudgetBest { float value; int id; };

static __device__ BudgetBest budget_best(BudgetBest a, BudgetBest b) {
    return b.value>a.value || (b.value==a.value && b.id<a.id) ? b : a;
}

template<bool Final>
static __global__ void budget_argmax(const float *logits, int vocab, BudgetBest *parts, int *ids) {
    constexpr int chunks=128;
    const int t=threadIdx.x, row=blockIdx.y;
    BudgetBest best={-INFINITY,INT_MAX};
    if constexpr (Final) {
        if (t<chunks) best=parts[row*chunks+t];
    } else {
        for (int i=blockIdx.x*256+t;i<vocab;i+=chunks*256) {
            float v=logits[row*vocab+i];
            // Fail closed on NaN. A masked -inf can never beat a finite ID.
            best=budget_best(best,{isnan(v) ? INFINITY : v,i});
        }
    }
    __shared__ BudgetBest warp[8];
#pragma unroll
    for (int pass=0;pass<2;pass++) {
        if (pass) {
            __syncthreads();
            if (t>=32) return;
            best=warp[t%8];
        }
#pragma unroll
        for (int d=16;d;d/=2) {
            best=budget_best(best,{__shfl_xor_sync(0xffffffff,best.value,d),
                                   __shfl_xor_sync(0xffffffff,best.id,d)});
        }
        if (!pass && t%32==0) warp[t/32]=best;
    }
    if (t==0) {
        if constexpr (Final) ids[row]=isfinite(best.value) ? best.id : -1;
        else parts[row*chunks+blockIdx.x]=best;
    }
}

extern "C" void budget_pick(ggml_backend_t backend, const ggml_tensor *logits, int *ids);
extern "C" void budget_pick(ggml_backend_t backend, const ggml_tensor *logits, int *ids) {
    GGML_ASSERT(ggml_backend_is_cuda(backend) && logits->type==GGML_TYPE_F32 &&
                ggml_is_matrix(logits) && ggml_is_contiguous(logits));
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    const int n=logits->ne[1], vocab=logits->ne[0];
    ggml_cuda_pool_alloc<BudgetBest> parts(ctx->pool(),128*n);
    budget_argmax<false><<<dim3(128,n),256,0,ctx->stream()>>>(
        static_cast<const float *>(logits->data),vocab,parts.get(),nullptr);
    budget_argmax<true><<<dim3(1,n),256,0,ctx->stream()>>>(nullptr,vocab,parts.get(),ids);
    CUDA_CHECK(cudaGetLastError());
}
