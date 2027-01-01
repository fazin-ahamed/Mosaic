// Direct MLX Q4, group size 64. One warp computes two adjacent output rows.
// Both layouts use identical FP32 operations in identical order.
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

using Byte = uint8_t;

struct Matrix {
    const Byte *weights;
    int rows, groups, batch, entries;
    const float *input;
    float *output;
};

template<bool Dict>
__device__ __forceinline__ unsigned meta(const Matrix& m, int i) {
    const int n=m.rows*m.groups;
    const Byte *tail=m.weights+32*n;
    if constexpr (Dict) {
        const Byte *p=tail+4*m.entries+(3*i)/2;
        const unsigned id=((unsigned(p[0]) | unsigned(p[1])<<8)>>(4*(i&1)))&4095;
        return reinterpret_cast<const unsigned*>(tail)[id];
    } else {
        const auto *p=reinterpret_cast<const uint16_t*>(tail);
        return unsigned(p[i]) | (unsigned(p[i+n])<<16);
    }
}

__device__ __forceinline__ float apply(unsigned sc, int q, float x, float acc) {
    const float scale=__uint_as_float(sc<<16), bias=__uint_as_float(sc&0xffff0000u);
    return __fmaf_rn(__fadd_rn(__fmul_rn(float(q),scale),bias),x,acc);
}

template<bool Paired, bool Dict, int Groups=0>
__global__ void project(Matrix m) {
    if constexpr(Groups!=0) m.groups=Groups;
    const int row=2*((blockIdx.x*blockDim.x+threadIdx.x)/32);
    if (row>=m.rows) return;
    const int lane=threadIdx.x&31;
    const bool two=row+1<m.rows;
    float a=0, b=0;
    const float2 *x=reinterpret_cast<const float2*>(m.input)+blockIdx.y*m.groups*32;
    // Each lane owns the exact scale/bias pair for one of up to 32 groups.
    // Load adjacent indices together and keep the palette out of the loop.
    const int group=row*m.groups+lane;
    const unsigned first=Dict && lane<m.groups ? meta<Dict>(m,group) : 0;
    const unsigned second=Dict && two && lane<m.groups ? meta<Dict>(m,group+m.groups) : 0;
    #pragma unroll 8
    for(int j=0;j<m.groups;++j) {
        int i=row*m.groups+j;
        float2 v=x[j*32+lane];
        unsigned l,h=0;
        if(Paired && two) {
            auto code=reinterpret_cast<const uchar2*>(m.weights+32*(i+j))[lane];
            l=(code.x&15) | ((code.y&15)<<4);
            h=(code.x>>4) | (code.y&240);
        } else {
            l=m.weights[32*i+lane];
            if(two) h=m.weights[32*(i+m.groups)+lane];
        }
        unsigned s=Dict ? __shfl_sync(~0u,first,j) : meta<false>(m,i);
        a=apply(s,l&15,v.x,a);
        a=apply(s,l>>4,v.y,a);
        if(two) {
            unsigned t=Dict ? __shfl_sync(~0u,second,j) : meta<false>(m,i+m.groups);
            b=apply(t,h&15,v.x,b);
            b=apply(t,h>>4,v.y,b);
        }
    }
    for (int d=16;d;d/=2) {
        a=__fadd_rn(a,__shfl_down_sync(~0u,a,d));
        b=__fadd_rn(b,__shfl_down_sync(~0u,b,d));
    }
    if(!lane) {
        m.output[blockIdx.y*m.rows+row]=a;
        if(two) m.output[blockIdx.y*m.rows+row+1]=b;
    }
}

#define TRY(expr) do { if (auto rc=(expr); rc!=cudaSuccess) return int(rc); } while(0)
static std::vector<Matrix> suite[3];

template<int G>
static void dispatch(Matrix m,int arm) {
    dim3 shape((m.rows+7)/8,m.batch);
    if (arm==2 && m.entries) project<false,true,G><<<shape,128>>>(m);
    else if (arm!=1) project<false,false,G><<<shape,128>>>(m);
    else if(m.entries) project<true,true,G><<<shape,128>>>(m);
    else project<true,false,G><<<shape,128>>>(m);
}

static void launch(Matrix m,int arm) {
    if (m.groups==8) dispatch<8>(m,arm);
    else if (m.groups==32) dispatch<32>(m,arm);
    else dispatch<0>(m,arm);
}

// Inputs come only from the checked Python packer. Retain complete sweeps
// so that the working set exceeds L2. Transient differential tests free it.
extern "C" int check(int rows,int g,int batch,int entries,const Byte *raw,
                     const Byte *paired,const float *x,float *out,int retain) {
    const int n=rows*g, words=rows*batch;
    for(int arm=0;arm<3;++arm) {
        const size_t bytes=32*n+(arm && entries ? 4*entries+(3*n+1)/2 : n*4);
        Byte *w;
        float *dx,*dy;
        TRY(cudaMalloc(&w,bytes));
        TRY(cudaMalloc(&dx,batch*g*64*4));
        TRY(cudaMalloc(&dy,words*4));
        TRY(cudaMemcpy(w,arm ? paired : raw,bytes,cudaMemcpyHostToDevice));
        // Third arm isolates metadata savings without transposing the nibbles.
        if(arm==2) TRY(cudaMemcpy(w,raw,n*32,cudaMemcpyHostToDevice));
        TRY(cudaMemcpy(dx,x,batch*g*64*4,cudaMemcpyHostToDevice));
        Matrix m{w,rows,g,batch,arm ? entries : 0,dx,dy};
        launch(m,arm);
        TRY(cudaGetLastError());
        TRY(cudaMemcpy(out+arm*words,dy,words*4,cudaMemcpyDeviceToHost));
        if(retain) suite[arm].push_back(m);
        else {
            TRY(cudaFree(w));
            TRY(cudaFree(dx));
            TRY(cudaFree(dy));
        }
    }
    return 0;
}

extern "C" int bench(int pairs,int sweeps,float *times) {
    for(const auto& arm:suite) if(arm.size()!=15) return -1;
    cudaEvent_t begin,end;
    TRY(cudaEventCreate(&begin));
    TRY(cudaEventCreate(&end));
    // Each arm appears equally often in every position, in both orders.
    for(int r=-2;r<pairs;r++) for(int k=0;k<3;k++) {
        int arm=(r+3+(r&1 ? 2-k : k))%3;
        TRY(cudaEventRecord(begin));
        for(int it=0;it<sweeps;it++) for(auto m:suite[arm]) launch(m,arm);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(end));
        TRY(cudaEventSynchronize(end));
        if(r>=0) TRY(cudaEventElapsedTime(times+3*r+arm,begin,end));
    }
    for(auto& arm:suite) {
        for(auto m:arm) {
            TRY(cudaFree(const_cast<Byte*>(m.weights)));
            TRY(cudaFree(const_cast<float*>(m.input)));
            TRY(cudaFree(m.output));
        }
        arm.clear();
    }
    TRY(cudaEventDestroy(begin));
    TRY(cudaEventDestroy(end));
    return 0;
}
