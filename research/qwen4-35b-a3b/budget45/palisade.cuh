#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// PALISADE v1. The physical block is one 256-wide head. For each group,
// lanes 0..15 are in the low nibble and lanes 16..31 in the high nibble.
struct alignas(4) PalValue {
    uint8_t codes[128];
    uint16_t header[8];
};
static_assert(sizeof(PalValue)==144);

static __device__ __forceinline__ float pal_scale(uint16_t m) {
    return __half2float(__ushort_as_half((m & 2047u)<<4));
}
static __device__ __forceinline__ uint16_t pal_header(float s, int z) {
    unsigned bits=__half_as_ushort(__float2half_rn(fmaxf(s,0x1p-20f)));
    return (min(0x7befU,bits+8)>>4) | (z<<11);
}
static __device__ __forceinline__ float pal_value(const PalValue &v, int i) {
    const unsigned m=v.header[i/32];
    const int q=(v.codes[16*(i/32)+i%16] >> ((i&16)/4)) & 15;
    return (q-int(m>>11))*pal_scale(m);
}
// The regular ggml MMA prefill converter requests pairs a half head apart.
static __device__ __forceinline__ void pal_pair(const void *p, int64_t row, int i, float2 &v) {
    const PalValue &r=static_cast<const PalValue *>(p)[row];
    v=make_float2(pal_value(r,i),pal_value(r,i+128));
}
// The sm86 FlashAttention vector path consumes four consecutive values
// without materializing a half cache or changing the accumulation order.
template<class T,int N>
static __device__ __forceinline__ void pal_vec(const void *p, void *dst, int64_t i) {
    static_assert(N==4);
    const PalValue &v=*static_cast<const PalValue *>(p);
    unsigned m=v.header[i/32];
    unsigned q=*(const uint32_t *)(v.codes+(i/32)*16+i%16);
    q=__vsub4((q>>((i&16)/4))&0x0f0f0f0fU,(m>>11)*0x01010101U);
    const int8_t *a=(const int8_t *)&q;
    const float s=pal_scale(m);
#pragma unroll
    for(int j=0;j<N;j++) static_cast<T *>(dst)[j]=T(s*a[j]);
}

// One warp per group. Match fitFast's four FMA updates in each of eight
// lanes, then its ordered horizontal sum. Do not reassociate the fit.
static __device__ __forceinline__ float pal_sum(float x) {
    float sum=0;
#pragma unroll
    for(int k=0;k<8;k++) sum=__fadd_rn(sum,__shfl_sync(0xffffffff,x,k));
    return sum;
}
static __device__ __forceinline__ bool pal_fit(const float *in, PalValue &dst, int group) {
    const int lane=threadIdx.x&31;
    float x=in[lane];
    if (__any_sync(0xffffffff,!isfinite(x))) return false;
    float lo=fminf(x,0.f), hi=fmaxf(x,0.f);
#pragma unroll
    for(int k=16;k;k/=2) {
        lo=fminf(lo,__shfl_xor_sync(0xffffffff,lo,k));
        hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,k));
    }
    float span=fmaxf(__fdiv_rn(hi-lo,15.f),0x1p-20f);
    int az=min(15,max(0,int(roundf(__fdiv_rn(-lo,span)))));
    float best=0x1.fffffep127f;
    uint16_t header=0;
    int chosen=0;
#pragma unroll
    for(int zi=0;zi<2;zi++) {
        int z=zi ? az : 8;
        float s=zi ? span : __fdiv_rn(fmaxf(hi,-lo),7.f);
#pragma unroll
        for(int pass=0;pass<2;pass++) {
            uint16_t m=pal_header(s,z);
            s=pal_scale(m);
            if(!(s>0 && isfinite(s))) return false;
            float scaled=__fmul_rn(x,__fdiv_rn(1.f,s));
            int code=__float2int_rn(fmaxf(-float(z),fminf(15.f-z,scaled)))+z;
            float q=code-z;
            float e=__fsub_rn(x,__fmul_rn(q,s));
            float err=0,dot=0,norm=0;
#pragma unroll
            for(int k=0;k<32;k+=8) {
                float r=__shfl_sync(0xffffffff,e,lane%8+k);
                float a=__shfl_sync(0xffffffff,q,lane%8+k);
                float b=__shfl_sync(0xffffffff,x,lane%8+k);
                err=__fmaf_rn(r,r,err);
                dot=__fmaf_rn(a,b,dot);
                norm=__fmaf_rn(a,a,norm);
            }
            err=pal_sum(err);
            if(err<best) { best=err; header=m; chosen=code; }
            if(pass==0) {
                norm=pal_sum(norm);
                dot=pal_sum(dot);
                if(norm>0) s=__fdiv_rn(dot,norm);
            }
        }
    }
    if(!header) return false;
    int upper=__shfl_xor_sync(0xffffffff,chosen,16);
    if(lane<16) dst.codes[16*group+lane]=chosen|(upper<<4);
    if(lane==0) dst.header[group]=header;
    return true;
}

template<class Index>
static __global__ void pal_set_rows(const float *src, int64_t stride, const Index *index,
                                    PalValue *dst, int64_t capacity, int *bad=nullptr) {
    int t=blockIdx.x, h=blockIdx.y, g=threadIdx.x/32;
    int64_t row=index[t];
    if(row<0 || row>=capacity ||
       !pal_fit(src+t*stride+h*256+g*32,dst[row*gridDim.y+h],g)) {
        if(bad) atomicExch(bad,1);
        else __trap();
    }
}
