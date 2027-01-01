// Frozen Qwen4 edge-index test only. Same four-head scorer in both arms.
#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "index.cuh"
#include "selected.cuh"
#include "copy_q8.cuh"
#include <vector>
#include <cmath>

namespace {
constexpr int N=130048, pools=N/4, L=10, width=136;
constexpr size_t interleaved=N*2*width;
constexpr size_t split=(N+pools+1)*width+8;  // exception ID and padding
char *original,*frozen;
#define CUDA(call) do {if (auto rc=(call); rc!=cudaSuccess) return int(rc);} while(0)

// Compare all bytes in place without allocating a reconstituted cache.
__global__ void compare_bank(const unsigned *base,const unsigned *packed,int *errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*34) return;
    int r=i/34, k=i%34;
    const unsigned *rep=packed+N*34;
    int extra=int(rep[(pools+1)*34]);
    unsigned pool=(r%4==3) ? rep[(r/4)*34+k] : (r==extra ? rep[pools*34+k] : 0);
    if(base[r*68+k]!=packed[i] || base[r*68+k+34]!=pool) atomicAdd(errors,1);
}
}

extern "C" int allocate_index(size_t *free) {
    size_t total;
    CUDA(cudaMemGetInfo(free,&total));
    CUDA(cudaMalloc(&original,L*interleaved));
    CUDA(cudaMemGetInfo(free+1,&total));
    CUDA(cudaMalloc(&frozen,L*split));
    CUDA(cudaMemGetInfo(free+2,&total));
    return 0;
}

extern "C" int add_layer(int layer,const char *a,const char *b) {
    if(layer<0 || layer>=L) return -1;
    auto *x=original+layer*interleaved, *y=frozen+layer*split;
    CUDA(cudaMemcpy(x,a,interleaved,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(y,b,split,cudaMemcpyHostToDevice));
    int *errors,count;
    CUDA(cudaMalloc(&errors,sizeof(int)));
    CUDA(cudaMemset(errors,0,sizeof(int)));
    compare_bank<<<(N*34+255)/256,256>>>((unsigned*)x,(unsigned*)y,errors);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(&count,errors,sizeof(int),cudaMemcpyDeviceToHost));
    CUDA(cudaFree(errors));
    return count ? -2 : 0;
}

extern "C" int scores(int batch, int count, const int *order, const float *queries,
                      float *output,float *ms) {
    if((batch!=1 && batch!=4) || count<=0 || count>pools) return -1;
    const bool direct=count==pools;
    std::vector<int> ids(count);
    for(int i=0;i<count;++i) {
        if(order[i]<0 || order[i]>=pools || (direct && order[i]!=i)) return -2;
        ids[i]=4*order[i]+3;
    }
    int *cells,*subset;
    float *q,*weights,*out;
    half *mask;
    int2 *gathered;
    const size_t words=L*batch*count;
    const int qsize=L*batch*512;
    CUDA(cudaMalloc(&cells,count*4));
    CUDA(cudaMalloc(&subset,count*4));
    CUDA(cudaMalloc(&q,qsize*4));
    CUDA(cudaMalloc(&weights,4*batch*4));
    CUDA(cudaMalloc(&mask,count*batch*2));
    CUDA(cudaMalloc(&out,words*4));
    CUDA(cudaMalloc(&gathered,count*width));
    std::vector<float> factors(4*batch,1.f/std::sqrt(128.f));
    CUDA(cudaMemcpy(cells,ids.data(),count*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(subset,order,count*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(q,queries,qsize*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(weights,factors.data(),4*batch*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemset(mask,0,count*batch*2));
    // Each scored layer uses the same stream. The gather buffer belongs
    // to this stream until its last reader completes. No layer is recycled.
    auto sweep=[&](int arm) {
        for(int l=0;l<L;++l) {
            auto *data=arm==1 ? frozen+l*split+N*width : original+l*interleaved+width;
            const dim3 grid((count+31)/32,batch),block(32,8);
            const auto *query=(const float4*)(q+l*batch*512);
            auto *scores=out+l*batch*count;
            if(!arm) {
                mosaic_pool_copy_q8<<<(count+7)/8,128>>>((const int2*)data,
                    cells,gathered,count,34);
                data=(char*)gathered;
            }
            if(!arm || (arm==1 && direct)) {
                budget_index4<GGML_TYPE_Q8_0><<<grid,block>>>(
                    query,data,weights,mask,scores,count,count,count);
            } else if(arm==1) {
                selected_index4<1,GGML_TYPE_Q8_0><<<grid,block>>>(
                    subset,query,data,weights,mask,scores,count,count,count);
            } else {
                selected_index4<2,GGML_TYPE_Q8_0><<<grid,block>>>(
                    cells,query,data,weights,mask,scores,count,count,count);
            }
        }
    };
    for(int arm=0;arm<3;++arm) {
        CUDA(cudaMemset(out,0xff,words*4));
        sweep(arm);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(output+arm*words,out,words*4,cudaMemcpyDeviceToHost));
    }
    cudaEvent_t start,stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    for(int i=0;i<12;++i) for(int j=0;j<3;++j) {
        int arm=(i+j)%3;
        CUDA(cudaEventRecord(start));
        for(int k=0;k<16;++k) sweep(arm);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        CUDA(cudaEventElapsedTime(ms+3*i+arm,start,stop));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFree(cells));
    CUDA(cudaFree(subset));
    CUDA(cudaFree(q));
    CUDA(cudaFree(weights));
    CUDA(cudaFree(mask));
    CUDA(cudaFree(out));
    CUDA(cudaFree(gathered));
    return 0;
}

// Two readers share the frozen plane. Each owns only its padded tail.
// The monolithic gather is the differential control, never a prerequisite
// of the direct path. A split on a 32-pool boundary preserves warp grouping.
extern "C" int branches(const int *extra, const float *query, const half *masks, float *host) {
    constexpr int tail=256, total=pools+tail, batch=4;
    static_assert(pools%32==0 && tail%32==0);
    constexpr size_t words=total*batch*L;
    std::vector<int> full(2*total),ids(2*tail);
    for(int b=0;b<2;++b) {
        for(int i=0;i<pools;++i) full[b*total+i]=i*4+3;
        for(int i=0;i<tail;++i) {
            int id=extra[b*tail+i];
            if(id<0 || id>=pools) return -1;
            ids[b*tail+i]=id;
            full[b*total+pools+i]=id*4+3;
        }
    }
    float *out,*q,*weights;
    half *mask;
    int *cells,*selected;
    int2 *tmp,*suffix;
    constexpr size_t output_bytes=2*3*words*sizeof(float);
    CUDA(cudaMalloc(&out,output_bytes));
    CUDA(cudaMalloc(&q,2*batch*512*4));
    CUDA(cudaMalloc(&weights,4*batch*4));
    CUDA(cudaMalloc(&mask,2*total*batch*2));
    CUDA(cudaMalloc(&cells,full.size()*4));
    CUDA(cudaMalloc(&selected,ids.size()*4));
    CUDA(cudaMalloc(&tmp,2*total*width));
    CUDA(cudaMalloc(&suffix,2*tail*width));
    std::vector<float> factors(4*batch,1.f/std::sqrt(128.f));
    CUDA(cudaMemset(out,0xff,output_bytes));
    CUDA(cudaMemcpy(q,query,2*batch*512*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(weights,factors.data(),4*batch*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(mask,masks,2*total*batch*2,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(cells,full.data(),full.size()*4,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(selected,ids.data(),ids.size()*4,cudaMemcpyHostToDevice));
    cudaEvent_t ready,done[2];
    cudaStream_t streams[2];
    CUDA(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    CUDA(cudaEventRecord(ready));
    for(int b=0;b<2;++b) {
        CUDA(cudaStreamCreateWithFlags(&streams[b],cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&done[b],cudaEventDisableTiming));
        auto s=streams[b];
        CUDA(cudaStreamWaitEvent(s,ready,0));
        for(int l=0;l<L;++l) {
            const char *src=original+l*interleaved+width, *base=frozen+l*split+N*width;
            int2 *all=tmp+b*total*17, *own=suffix+b*tail*17;
            mosaic_pool_copy_q8<<<total/8,128,0,s>>>((const int2*)src,cells+b*total,all,total,34);
            mosaic_pool_copy_q8<<<tail/8,128,0,s>>>((const int2*)base,selected+b*tail,own,tail,17);
            auto score=[&](const char *keys,int offset,int count,int arm) {
                budget_index4<GGML_TYPE_Q8_0><<<dim3(count/32,batch),dim3(32,8),0,s>>>(
                    (float4*)(q+b*batch*512),keys,weights,mask+b*batch*total+offset,
                    out+(3*b+arm)*words+l*batch*total+offset,count,total,total);
            };
            score((const char*)all,0,total,0);
            score(base,0,pools,1);
            score((const char*)own,pools,tail,1);
            selected_index4<2,GGML_TYPE_Q8_0><<<dim3(total/32,batch),dim3(32,8),0,s>>>(
                cells+b*total,(float4*)(q+b*batch*512),src,weights,mask+b*batch*total,
                out+(3*b+2)*words+l*batch*total,total,total,total);
        }
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(done[b],s));
    }
    for(int b=0;b<2;++b) {
        CUDA(cudaEventSynchronize(done[b]));
        CUDA(cudaStreamDestroy(streams[b]));
        CUDA(cudaEventDestroy(done[b]));
    }
    CUDA(cudaEventDestroy(ready));
    CUDA(cudaMemcpy(host,out,output_bytes,cudaMemcpyDeviceToHost));
    CUDA(cudaFree(out)); CUDA(cudaFree(q)); CUDA(cudaFree(weights)); CUDA(cudaFree(mask));
    CUDA(cudaFree(cells)); CUDA(cudaFree(selected)); CUDA(cudaFree(tmp)); CUDA(cudaFree(suffix));
    return 0;
}

extern "C" int release_index() {
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaFree(original));
    CUDA(cudaFree(frozen));
    return 0;
}
