#include "unary.cuh"
// One vector, sm_86. Reuse the original packed dot and Q8_1 activation.
// Keep the four original warp partials in registers, including the original
// K loop inside each partial. The shared-memory boundary prevented FMA
// contraction between warps, so explicitly round those additions here.
template<ggml_type Q, int K, int Rows>
static __device__ __forceinline__ void mosaic_dense_rows(const void *weights, const block_q8_1 *y, float *out, int tile) {
    constexpr int qk = ggml_cuda_type_traits<Q>::qk;
    constexpr int vdr = get_vdr_mmvq(Q);
    constexpr int lanes = ggml_cuda_type_traits<Q>::qi / vdr;
    constexpr int blocks = K/qk;
    constexpr int width = blocks*lanes < 32 ? blocks*lanes : 32;
    constexpr int warps = (blocks*lanes + 31)/32;
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(Q);
    static_assert(K%qk == 0 && 32%lanes == 0 && (width == 16 || width == 32));
    static_assert(warps <= 4 || blocks*lanes%128 == 0);
    const int lane = threadIdx.x%width;
    const int row = ((tile*blockDim.x + threadIdx.x)/width)*Rows;
    ggml_cuda_pdl_sync();
    float acc[Rows] = {};
    #pragma unroll
    for (int w = 0; w < (warps < 4 ? warps : 4); ++w) {
        float partial[Rows] = {};
        #pragma unroll
        for (int j = w; j < warps; j += 4) {
            const int b = (32*j + lane)/lanes;
            #pragma unroll
            for (int i = 0; i < Rows; ++i)
                partial[i] += dot(weights, y + b*(qk/QK8_1), (row+i)*blocks+b, vdr*(lane%lanes));
        }
        #pragma unroll
        for (int i = 0; i < Rows; ++i)
            acc[i] = __fadd_rn(acc[i], partial[i]);
    }
    ggml_cuda_pdl_lc();
    #pragma unroll
    for (int i = 0; i < Rows; ++i) {
        const float val = warp_reduce_sum<width>(acc[i]);
        if (lane == i) out[row+i] = val;
    }
}

template<ggml_type Q, int K, int Rows>
static __global__ void mosaic_dense(const void *weights, const block_q8_1 *y, float *out) {
    mosaic_dense_rows<Q,K,Rows>(weights,y,out,blockIdx.x);
}

// Four warps own one Q8_0 row. Retain the original dot, the order of
// partial additions and, for the shared expert, the original SwiGLU.
template<int K,bool Gate,int Unroll>
static __device__ __forceinline__ void mosaic_q8_compute(const void *x,const void *gate,const block_q8_1 *y,float *out,int row) {
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    constexpr int blocks=K/32;
    static_assert(K%1024==0);
    ggml_cuda_pdl_sync();
    float a=0, b=0;
    #pragma unroll Unroll
    for(int j=0;j<blocks;j+=32){
        const int k=j+warp*8+lane/4;
        a+=vec_dot_q8_0_q8_1(x,y+k,row*blocks+k,2*(lane%4));
        if constexpr(Gate)b+=vec_dot_q8_0_q8_1(gate,y+k,row*blocks+k,2*(lane%4));
    }
    __shared__ float partial[Gate?2:1][3][32];
    if(warp){
        partial[0][warp-1][lane]=a;
        if constexpr(Gate)partial[1][warp-1][lane]=b;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
    if(warp)return;
    #pragma unroll
    for(int i=0;i<3;i++){
        a=__fadd_rn(a,partial[0][i][lane]);
        if constexpr(Gate)b=__fadd_rn(b,partial[1][i][lane]);
    }
    a=warp_reduce_sum<32,true>(a);
    if constexpr(Gate){
        b=warp_reduce_sum<32,true>(b);
        if(!lane)out[row]=(a+0.f)*ggml_cuda_op_silu_single(b+0.f);
    }else if(!lane)out[row]=a;
}

template<int K,bool Gate,int Unroll>
static __global__ void mosaic_q8_row(const void *x,const void *gate,const block_q8_1 *y,float *out) {
    mosaic_q8_compute<K,Gate,Unroll>(x,gate,y,out,blockIdx.x);
}

// The HC prologue supplies the same eight Q8_1 blocks as the dense path.
void mosaic_hc_up(cudaStream_t stream, const void *w, const block_q8_1 *q, float *out) {
    mosaic_dense<GGML_TYPE_Q4_K,256,2><<<512,128,0,stream>>>(w,q,out);
}

void mosaic_hc_down(cudaStream_t stream, const void *w, const block_q8_1 *q, float *out) {
    mosaic_q8_row<8192,false,4><<<260,128,0,stream>>>(w,nullptr,q,out);
}

// Attention uses one quantized vector for Q, K and V. Linear-attention
// layers pair the large QKV projection with their smaller beta/alpha rows.
template<bool Linear>
static __global__ void mosaic_attention_rows(const void *a,const void *b,const void *c,
        const block_q8_1 *q,float *x,float *y,float *z) {
    const int t=blockIdx.x;
    if constexpr (Linear) {
        if (t<64) mosaic_q8_compute<2048,false,1>(b,nullptr,q,y,t);
        else mosaic_dense_rows<GGML_TYPE_Q4_K,2048,1>(a,q,x,t-64);
    } else {
        if (t<128) mosaic_dense_rows<GGML_TYPE_Q6_K,2048,1>(b,q,y,t);
        else if (t<256) mosaic_dense_rows<GGML_TYPE_Q6_K,2048,1>(c,q,z,t-128);
        else mosaic_dense_rows<GGML_TYPE_Q6_K,2048,1>(a,q,x,t-256);
    }
}

void mosaic_attention_launch(cudaStream_t stream,ggml_tensor **n,float **out,const block_q8_1 *q) {
    const void *a=n[0]->src[0]->data,*b=n[1]->src[0]->data;
    if (n[0]->ne[0]==12288)
        mosaic_attention_rows<true><<<3136,128,0,stream>>>(a,b,nullptr,q,out[0],out[1],nullptr);
    else
        mosaic_attention_rows<false><<<2304,128,0,stream>>>(a,b,n[2]->src[0]->data,q,out[0],out[1],out[2]);
}
