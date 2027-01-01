// Proposal-only selector for sm_86. One warp retains the best 16 of 256.
// A discarded candidate already has 16 predecessors in its own tile,
// so reducing the survivors in the same total order is lossless.
#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>

struct DraftPick { float score; int id; };

template<bool First>
static __global__ void draft_reduce(const float *logits, const DraftPick *prev,
                                    DraftPick *out, int width, int tiles) {
    constexpr unsigned mask=0xffffffff;
    int lane=threadIdx.x%32, tile=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(tile>=tiles) return;
    int row=blockIdx.y;
    DraftPick local[8];
    #pragma unroll
    for(int j=0;j<8;j++){
        int i=tile*256+32*j+lane;
        DraftPick v={-CUDART_INF_F,INT_MAX};
        if(i<width) {
            if(First) v={logits[row*width+i],i};
            else v=prev[row*width+i];
        }
        // Match the old strict '>' insertion scan, including +/- zero,
        // NaNs and ID-order tie breaks across tile boundaries.
        if(!(v.score > -CUDART_INF_F)) v={-CUDART_INF_F,INT_MAX};
        local[j]=v;
    }
    #pragma unroll 1
    for(int rank=0;rank<16;rank++) {
        DraftPick best={-CUDART_INF_F,INT_MAX};
        #pragma unroll
        for(int j=0;j<8;j++){
            auto v=local[j];
            if(v.score>best.score || (v.score==best.score && v.id<best.id)) best=v;
        }
        unsigned key=__float_as_uint(best.score==0.f ? 0.f : best.score);
        key^=(key>>31 ? 0xffffffffu : 0x80000000u);
        unsigned winner=__reduce_max_sync(mask,key);
        int id=__reduce_min_sync(mask,key==winner ? best.id : INT_MAX);
        if(best.id==id && (id!=INT_MAX || lane==0))
            out[(row*tiles+tile)*16+rank]=best;
        #pragma unroll
        for(int j=0;j<8;j++)
            if(local[j].id==id) local[j]={-CUDART_INF_F,INT_MAX};
    }
}

inline int draft_scratch(int width) { return ((width+255)/256)*16; }

inline DraftPick *draft_top16(const float *logits, DraftPick *a, DraftPick *b, int rows, int width) {
    DraftPick *prev=nullptr;
    do {
        int tiles=(width+255)/256;
        DraftPick *out=prev==a ? b : a;
        dim3 grid((tiles+3)/4,rows);
        if(!prev) draft_reduce<true><<<grid,128>>>(logits,nullptr,out,width,tiles);
        else draft_reduce<false><<<grid,128>>>(nullptr,prev,out,width,tiles);
        prev=out;
        width=16*tiles;
    } while(width>16);
    return prev;
}
