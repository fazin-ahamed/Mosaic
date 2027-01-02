// Proposal FFN only. One warp consumes a 128-element group. Weights and
// activations use separate scales. Nothing here can commit a token.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
namespace draft8 {
struct Matrix { int *words; float *scales; };
constexpr int group=128;
constexpr int warps=4;
constexpr unsigned all=0xffffffff;

static __global__ void pack(const __nv_bfloat16 *input, Matrix dst, int groups) {
    int i=blockIdx.x*warps+threadIdx.x/32, lane=threadIdx.x%32;
    if(i>=groups) return;
    float v[4], a=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        v[j]=float(input[i*group+lane+j*32]);
        a=fmaxf(a,fabsf(v[j]));
    }
    for(int d=16;d;d>>=1) a=fmaxf(a,__shfl_xor_sync(all,a,d));
    float scale=a/127.f;
    unsigned word=0;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int q=scale>0 ? __float2int_rn(v[j]/scale) : 0;
        word|=(unsigned(max(-127,min(127,q)))&255u)<<(8*j);
    }
    dst.words[i*32+lane]=int(word);
    if(!lane) dst.scales[i]=scale;
}

template<int Rows>
static __global__ void product(Matrix w, Matrix x, __nv_bfloat16 *y, int cols, int groups) {
    const int column=blockIdx.x*warps+threadIdx.x/32, lane=threadIdx.x%32;
    if(column>=cols) return;
    float acc[Rows]={};
    for(int g=0;g<groups;g++) {
        int offset=column*groups+g;
        int q=w.words[offset*32+lane];
        float scale=w.scales[offset];
        #pragma unroll
        for(int r=0;r<Rows;r++) {
            int index=r*groups+g;
            int sum=__dp4a(q,x.words[index*32+lane],0);
            acc[r]=fmaf(float(sum),scale*x.scales[index],acc[r]);
        }
    }
    #pragma unroll
    for(int r=0;r<Rows;r++) {
        float v=acc[r];
        for(int d=16;d;d>>=1) v+=__shfl_down_sync(all,v,d);
        if(!lane) y[r*cols+column]=__float2bfloat16_rn(v);
    }
}

static void encode(const __nv_bfloat16 *src, Matrix dst, int elements) {
    const int groups=elements/group;
    pack<<<(groups+warps-1)/warps,warps*32>>>(src,dst,groups);
}
static int multiply(Matrix w, Matrix x, __nv_bfloat16 *y, int rows, int cols, int width) {
    if(width%group || width<=0 || cols<=0) return -1;
    const int blocks=(cols+warps-1)/warps;
    #define DOT(N) case N: product<N><<<blocks,warps*32>>>(w,x,y,cols,width/group); break
    switch(rows){DOT(1);DOT(2);DOT(3);DOT(4);DOT(5);DOT(6);DOT(7);DOT(8);default:return -1;}
    #undef DOT
    return int(cudaGetLastError());
}
}
