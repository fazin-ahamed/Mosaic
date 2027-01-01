// Score four packed 128-wide keys per warp. Each lane owns the same four
// coordinates as the vector indexer. Split the first two XOR reductions
// across the four keys so no shuffle is spent replicating a finished half.
template<ggml_type Type=GGML_TYPE_Q4_0>
static __global__ void budget_index4(const float4 *q, const char *k, const float *w,
                                     const half *mask, float *out, int rows,
                                     size_t mask_stride, size_t out_stride) {
    const int lane=threadIdx.x, row=(blockIdx.x*blockDim.y+threadIdx.y)*4;
    if (row>=rows) return;
    const int token=blockIdx.y;
    constexpr auto unpack=get_dequantize_V<Type,float,4>();
    constexpr int stride=Type==GGML_TYPE_Q8_0 ? 136 : 72;
    float4 keys[4];
#pragma unroll
    for (int i=0;i<4;++i) {
        unpack(k+stride*min(row+i,rows-1),&keys[i],4*lane);
    }
    float score=0;
#pragma unroll
    for (int h=0;h<4;++h) {
        const float4 x=q[(4*token+h)*32+lane];
        float a[4]={};
#pragma unroll
        for (int i=0;i<4;++i) {
            ggml_cuda_mad(a[i],x.x,keys[i].x);
            ggml_cuda_mad(a[i],x.y,keys[i].y);
            ggml_cuda_mad(a[i],x.z,keys[i].z);
            ggml_cuda_mad(a[i],x.w,keys[i].w);
        }
        float b[2];
#pragma unroll
        for (int i=0;i<2;++i) {
            const float other=__shfl_xor_sync(0xffffffff,lane&16 ? a[i] : a[i+2],16);
            b[i]=(lane&16 ? a[i+2] : a[i])+other;
        }
        const float other=__shfl_xor_sync(0xffffffff,lane&8 ? b[0] : b[1],8);
        float sum=(lane&8 ? b[1] : b[0])+other;
        sum=warp_reduce_sum<8,true>(sum);
        score+=(sum>0 ? sum : 0.f)*w[4*token+h];
    }
    const int key=row+lane/8;
    if (lane%8==0 && key<rows) {
        out[token*out_stride+key]=score+__half2float(mask[token*mask_stride+key]);
    }
}
