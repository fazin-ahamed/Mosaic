// Compiled inside the private ggml-cuda internal-op registry.
#include "vecdotq.cuh"
// MSC also declares uncached dots. Rename those and retain vecdotq's originals.
#define vec_dot_iq2_xxs_q8_1 budget_alt_iq2_xxs
#define vec_dot_iq2_xs_q8_1 budget_alt_iq2_xs
#define vec_dot_iq2_s_q8_1 budget_alt_iq2_s
#define vec_dot_iq3_xxs_q8_1 budget_alt_iq3_xxs
#include "selectors.cuh"
#undef vec_dot_iq2_xxs_q8_1
#undef vec_dot_iq2_xs_q8_1
#undef vec_dot_iq2_s_q8_1
#undef vec_dot_iq3_xxs_q8_1
static constexpr bool budget_selectors = true;
static constexpr bool budget_pairs = true;
#include "quantize.cuh"
#include "expert.h"
#include "mapped.cuh"
static Prepare prepare_experts;
extern "C" void budget_register(Prepare callback) { prepare_experts = callback; }

template<ggml_type T, int K, bool Single>
static __device__ __forceinline__ float projection(const void * a, const block_q8_1 * x, int row) {
    constexpr int lanes = ggml_cuda_type_traits<T>::qi / 2;
    static_assert(32 % lanes == 0 && ggml_cuda_type_traits<T>::qk == 256);
    constexpr bool pair = Single && budget_pairs && K == 512 && T != GGML_TYPE_Q4_K;
    static_assert(!pair || lanes == 8);
    constexpr int width = pair ? 16 : 32;
    const int j = 2*(threadIdx.x % lanes);
    float sum = 0;
#pragma unroll
    for (int k = (threadIdx.x % width)/lanes; k < K/256; k += width/lanes) {
        const int block = row*(K/256) + k;
        const auto * y = x + 8*k;
        if constexpr (T == GGML_TYPE_IQ2_XXS) {
            if constexpr (Single && budget_selectors) sum += cached_dot_iq2_xxs_q8_1(a,y,block,j);
            else sum += vec_dot_iq2_xxs_q8_1(a,y,block,j);
        }
        if constexpr (T == GGML_TYPE_IQ2_XS) {
            if constexpr (Single && budget_selectors) sum += cached_dot_iq2_xs_q8_1(a,y,block,j);
            else sum += vec_dot_iq2_xs_q8_1(a,y,block,j);
        }
        if constexpr (T == GGML_TYPE_IQ2_S)   sum += vec_dot_iq2_s_q8_1(a,y,block,j);
        if constexpr (T == GGML_TYPE_IQ3_XXS) sum += vec_dot_iq3_xxs_q8_1(a,y,block,j);
        if constexpr (T == GGML_TYPE_Q3_K)    sum += vec_dot_q3_K_q8_1(a,y,block,j);
        if constexpr (T == GGML_TYPE_Q4_K)    sum += vec_dot_q4_K_q8_1(a,y,block,j);
    }
    // The baseline first adds the inactive upper 16 lanes' +0.
    if constexpr (pair) sum = __fadd_rn(sum, 0.0f);
    for (int i=width/2; i; i/=2) sum += __shfl_xor_sync(0xffffffff, sum, i, width);
    return sum;
}

template<int K, bool Single>
static __device__ float dot_mixed(int type, const char * a, const block_q8_1 * x, int row) {
    switch (type) {
    case GGML_TYPE_IQ2_XXS: return projection<GGML_TYPE_IQ2_XXS,K,Single>(a,x,row);
    case GGML_TYPE_IQ2_XS:  return projection<GGML_TYPE_IQ2_XS,K,Single>(a,x,row);
    case GGML_TYPE_IQ2_S:   return projection<GGML_TYPE_IQ2_S,K,Single>(a,x,row);
    case GGML_TYPE_IQ3_XXS: return projection<GGML_TYPE_IQ3_XXS,K,Single>(a,x,row);
    case GGML_TYPE_Q3_K:    return projection<GGML_TYPE_Q3_K,K,Single>(a,x,row);
    case GGML_TYPE_Q4_K:    return projection<GGML_TYPE_Q4_K,K,Single>(a,x,row);
    default: __trap(); return 0;
    }
}

template<bool Single>
static __device__ __forceinline__ void budget_gu_row(const Expert * table, const int * ids,
        const block_q8_1 * x, float * y, int slot, int row) {
    const Expert & e = table[ids ? ids[slot] : 0];
    float result = 0;
    if (e.gate) {
        // One slot per CTA, so staging and its barrier are block-uniform.
        if constexpr (Single && budget_selectors) {
            if (e.gu_type == GGML_TYPE_IQ2_XXS) stage_iq2_xxs();
            if (e.gu_type == GGML_TYPE_IQ2_XS)  stage_iq2_xs();
        }
        const auto * v = x + (slot/8)*64;
        float g = dot_mixed<2048,Single>(e.gu_type,e.gate,v,row);
        float u = dot_mixed<2048,Single>(e.gu_type,e.up,v,row);
        result = (g/(1.f + expf(-g)))*u;
    }
    if (!threadIdx.x) y[slot*512+row] = result;
}

template<bool Single>
static __global__ void budget_gu(const Expert * table, const int * ids, const block_q8_1 * x, float * y) {
    budget_gu_row<Single>(table,ids,x,y,blockIdx.y,blockIdx.x*blockDim.y+threadIdx.y);
}

template<bool Single, bool Compact=false>
static __global__ void budget_down(const Expert * table, const int * ids, const block_q8_1 * x,
                                   const float * w, float * y) {
    const int slot = blockIdx.y, row = blockIdx.x*blockDim.y + threadIdx.y;
    const Expert & e = table[ids ? ids[slot] : slot];
    const bool pair = Single && budget_pairs && e.down_type != GGML_TYPE_Q4_K;
    if constexpr (!Compact) {
        if (pair && row >= 1024) return;
    }
    if constexpr (Single && budget_selectors) {
        if (e.down && e.down_type == GGML_TYPE_IQ2_XXS) stage_iq2_xxs();
        if (e.down && e.down_type == GGML_TYPE_IQ2_XS)  stage_iq2_xs();
    }
    const int dst = pair ? 2*row + int(threadIdx.x/16) : row;
    const auto * q = x + slot*16;
    const float v = e.down ? dot_mixed<512,Single>(e.down_type,e.down,q,dst)*w[slot] : 0;
    if (threadIdx.x == 0 || (pair && threadIdx.x == 16)) y[slot*2048+dst] = v;
    if constexpr (Compact) {
        static_assert(Single && budget_pairs);
        // Only Q4_K consumes a whole warp for one 512-wide row.
        if (!pair) {
            const float u = e.down ? projection<GGML_TYPE_Q4_K,512,true>(e.down,q,row+1024)*w[slot] : 0;
            if (!threadIdx.x) y[slot*2048+row+1024]=u;
        }
    }
}

static __global__ void budget_sum(const float * slots, float * out) {
    int row = blockIdx.x*blockDim.x + threadIdx.x;
    float sum = 0;
#pragma unroll
    for (int j=0; j<8; ++j) sum += slots[(blockIdx.y*8+j)*2048+row];
    out[blockIdx.y*2048+row] = sum;
}

static bool budget_supported(const ggml_tensor * op) {
    return op->src[0]->type==GGML_TYPE_F32 && op->src[1]->type==GGML_TYPE_I32 &&
           op->src[2]->type==GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
           ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]) && op->ne[0]==2048;
}

static void budget_experts(ggml_backend_cuda_context &ctx, ggml_tensor * op, const int * ids, const float * w) {
    const int n = op->ne[1];
    auto stream = ctx.stream();
    GGML_ASSERT(prepare_experts && n > 0 && n <= 128);
    const auto * table = prepare_experts(op->op_params[GGML_INTERNAL_OP_PARAMS],n,ids,w,stream);
    if(controller) {
        GGML_ASSERT(n==1);
        decide<<<1,32,0,stream>>>(controller,op->op_params[GGML_INTERNAL_OP_PARAMS],ids,w,const_cast<Expert *>(table));
        exchange<<<128,128,0,stream>>>(controller,op->op_params[GGML_INTERNAL_OP_PARAMS]);
    }
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), n*8*16);
    ggml_cuda_pool_alloc<float> h(ctx.pool(), n*8*512);
    ggml_cuda_pool_alloc<float> down(ctx.pool(), n*8*2048);
    quantize_row_q8_1_cuda(op->src[0]->data,GGML_TYPE_F32,q.get(),2048,2048,0,0,2048,n,1,1,stream);
    if (n == 1 || budget_trial_active()) budget_gu<true><<<dim3(64,n*8),dim3(32,8),0,stream>>>(table,ids,q.get(),h.get());
    else        budget_gu<false><<<dim3(64,n*8),dim3(32,8),0,stream>>>(table,ids,q.get(),h.get());
    quantize_row_q8_1_cuda(h.get(),GGML_TYPE_F32,q.get(),512,512,0,0,512,n*8,1,1,stream);
    if (budget_trial_active()) budget_down<true,true><<<dim3(128,n*8),dim3(32,8),0,stream>>>(table,ids,q.get(),w,down.get());
    else if (n == 1) budget_down<true><<<dim3(256,n*8),dim3(32,8),0,stream>>>(table,ids,q.get(),w,down.get());
    else        budget_down<false><<<dim3(256,n*8),dim3(32,8),0,stream>>>(table,ids,q.get(),w,down.get());
    budget_sum<<<dim3(8,n),256,0,stream>>>(down.get(),(float*)op->data);
}

static void budget_forward(ggml_backend_cuda_context &ctx, ggml_tensor * op) {
    GGML_ASSERT(ggml_nelements(op->src[1]) == op->ne[1]*8);
    budget_experts(ctx, op, (const int *)op->src[1]->data, (const float *)op->src[2]->data);
}
