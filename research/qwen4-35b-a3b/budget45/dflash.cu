// Greedy, proposal-only Qwen4 DFlash2. BF16 GEMM unless the packed draft
// FFN is selected. Only committed target features enter the ring.
#ifdef MOSAIC_DRAFT_Q8
#include "draft_q8.cuh"
#endif
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef MOSAIC_DRAFT_TOP
#include "draft_top.cuh"
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

using B = __nv_bfloat16;
constexpr int D=2048, W=2048, H=128, K=256, M=6144, Max=8, Batch=128, V=248320;
#define TRY(x) do { auto err=(x); if(err!=0){fprintf(stderr,"draft line %d error %d\n",__LINE__,int(err)); return __LINE__;} } while(0)
#define REQUIRE(x) do {if(!(x)) return __LINE__;} while(0)

__device__ float sum32(float v) {
    for(int j=16;j;j>>=1) v+=__shfl_xor_sync(0xffffffff,v,j);
    return v;
}
template<int N> __global__ void rms(const B *x,const B *scale,B *y) {
    int t=threadIdx.x;
    x+=blockIdx.x*N; y+=blockIdx.x*N;
    float s=0;
    for(int i=t;i<N;i+=128) s+=float(x[i])*float(x[i]);
    __shared__ float partial[4];
    s=sum32(s);
    if(!(t&31)) partial[t>>5]=s;
    __syncthreads();
    float inv=rsqrtf((partial[0]+partial[1]+partial[2]+partial[3])/N+1.e-6f);
    for(int i=t;i<N;i+=128) y[i]=float(x[i])*inv*float(scale[i]);
}
__global__ void rotate(B *x,int heads,int start) {
    int i=blockIdx.x*H+threadIdx.x;
    float s,c;
    sincosf((start+blockIdx.x/heads)*powf(1.e7f,-float(threadIdx.x)/64),&s,&c);
    float a=x[i],b=x[i+64];
    x[i]=a*c-b*s;
    x[i+64]=a*s+b*c;
}
__global__ void convert(const float *f,B *x,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) x[i]=f[i];
}
__global__ void scatter(B *cache,const B *rows,int start) {
    cache[((start+blockIdx.x)%W)*K+threadIdx.x]=rows[blockIdx.x*K+threadIdx.x];
}
template<bool Residual> __global__ void conv(const B *x,B *y,const B *delta,const B *base) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, j=i%D, t=i/D;
    base+=Residual*2*D+j;
    delta+=t*512+Residual*256+j/16;
    float a=float(base[0])+float(delta[0]), b=float(base[D])+float(delta[128]);
    float v=a*float(x[i])+(t ? b*float(x[i-D]) : 0);
    if(Residual) v+=float(y[i]);
    y[i]=v;
}
__global__ void silu(B *gate,const B *up) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=gate[i];
    gate[i]=(a/(1+expf(-a)))*float(up[i]);
}

// One CTA per query head. The triangle uses the current trial's KV
// without publishing any of it into the committed context.
__global__ void attention(const B *q,const B *keys,const B *vals,
                          const B *tk,const B *tv,B *result,int past) {
    int t=threadIdx.x, row=blockIdx.x/16, head=blockIdx.x%16;
    int first=max(0,past+row+1-W), n=past+row+1-first;
    q+=blockIdx.x*H;
    int off=(head/8)*H;
    __shared__ float a[W],part[8];
    int warp=t/32,lane=t%32;
    float best=-INFINITY;
    for(int j=warp;j<n;j+=8) {
        int r=j+first;
        const B *k=(r<past ? keys+(r%W)*K : tk+(r-past)*K)+off;
        float s=0;
        for(int i=lane;i<H;i+=32) s+=float(q[i])*float(k[i]);
        s=sum32(s)*0.08838834765f;
        if(!lane) a[j]=s;
        best=fmaxf(best,s);
    }
    if(!lane) part[warp]=best;
    __syncthreads();
    for(int j=0;j<8;j++) best=fmaxf(best,part[j]);
    __syncthreads();
    float total=0;
    for(int j=t;j<n;j+=256) {float e=expf(a[j]-best); a[j]=e; total+=e;}
    total=sum32(total);
    if(!lane) part[warp]=total;
    __syncthreads();
    if(t<H) {
        float norm=0,s=0;
        for(int j=0;j<8;j++) norm+=part[j];
        for(int j=0;j<n;j++){
            int r=j+first;
            const B *v=(r<past ? vals+(r%W)*K : tv+(r-past)*K)+off;
            s+=a[j]*float(v[t]);
        }
        result[blockIdx.x*H+t]=s/norm;
    }
}

// Each packed word is fetched once for all positions. Affine groups
// contain 64 columns, with the low nibble first.
template<int N> __global__ void head(const uint32_t *w,const B *scale,const B *bias,
                                     const B *x,float *logits) {
    int t=threadIdx.x, r=blockIdx.x;
    uint2 pair=reinterpret_cast<const uint2*>(w+r*256)[t];
    float s=scale[r*32+t/4], b=bias[r*32+t/4];
    float acc[N]={};
    #pragma unroll
    for(int half=0;half<2;half++){
        // Load eight adjacent BF16 features at once. The sixteen multiply
        // adds for each row retain the original order.
        const uint32_t packed=half ? pair.y : pair.x;
        #pragma unroll
        for(int l=0;l<N;l++){
            uint4 v=*reinterpret_cast<const uint4 *>(x+l*D+16*t+8*half);
            #pragma unroll
            for(int j=0;j<8;j++){
                float a=float((packed>>(4*j))&15)*s+b;
                acc[l]+=a*float(reinterpret_cast<const B *>(&v)[j]);
            }
        }
    }
    __shared__ float sums[N][4];
    for(int l=0;l<N;l++){
        float v=sum32(acc[l]);
        if(!(t&31)) sums[l][t/32]=v;
    }
    __syncthreads();
    if(t<N) logits[t*gridDim.x+r]=sums[t][0]+sums[t][1]+sums[t][2]+sums[t][3];
}

struct Layer {
    B *in,*ab,*ap,*qw,*kw,*vw,*qn,*kn,*ow,*post,*mb,*mp;
#ifdef MOSAIC_DRAFT_Q8
    draft8::Matrix gate,up,down;
#else
    B *gate,*up,*down;
#endif
};
struct Model {
    cublasHandle_t handle{};
    B *fc,*hidden,*norm,*edge;
    Layer l[5];
    B *cache[5][2];
    B *input,*x,*z,*a,*q,*k,*v,*att,*delta,*gate,*up,*h,*features;
    B *edge_out,*scale,*bias;
    float *raw,*logits;
    uint32_t *weight;
    int past=0, vocab=0;
    std::vector<void*> buffers;
#ifdef MOSAIC_DRAFT_TOP
    DraftPick *picks,*merge;
#else
    std::vector<float> scores;
#endif
    float margin[Max];
    const B *pred,*succ;
    template<class T> int buf(T *&p,size_t n,const void *cpu=nullptr) {
        TRY(cudaMalloc(&p,n*sizeof(T)));
        buffers.push_back(p);
        if(cpu) TRY(cudaMemcpy(p,cpu,n*sizeof(T),cudaMemcpyHostToDevice));
        return 0;
    }
    ~Model(){
        for(void *p:buffers) cudaFree(p);
        if(handle) cublasDestroy(handle);
    }
#ifdef MOSAIC_DRAFT_Q8
    draft8::Matrix activations;
    int reserve8(draft8::Matrix &matrix,int n) {
        REQUIRE(n%draft8::group==0);
        TRY(buf(matrix.words,n/4));
        TRY(buf(matrix.scales,n/draft8::group));
        return 0;
    }
    int load8(draft8::Matrix &matrix,const void *src) {
        constexpr int chunk=Batch*D*5;
        TRY(reserve8(matrix,D*M));
        // Share the ingest workspace before the first prompt. No second
        // full FFN copy on the host or device, even at startup.
        for(int i=0;i<D*M;i+=chunk) {
            int n=std::min(chunk,D*M-i);
            TRY(cudaMemcpy(features,static_cast<const B *>(src)+i,n*sizeof(B),cudaMemcpyHostToDevice));
            draft8::encode(features,{matrix.words+i/4,matrix.scales+i/draft8::group},n);
            TRY(cudaGetLastError());
        }
        return 0;
    }
#endif
    int init(const void **p,int rows) {
        REQUIRE(rows>=16 && rows<=V);
        TRY(cublasCreate(&handle));
        TRY(cublasSetMathMode(handle,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
        vocab=rows;
        auto copy=[&](B *&v,int n){return buf(v,n,*p++);};
        TRY(copy(fc,D*5*D)); TRY(copy(hidden,D)); TRY(copy(norm,D)); TRY(copy(edge,K*D));
        TRY(buf(features,Batch*D*5));
#ifdef MOSAIC_DRAFT_Q8
        TRY(reserve8(activations,Max*M));
#endif
        for(auto &r:l){
            TRY(copy(r.in,D)); TRY(copy(r.ab,4*D)); TRY(copy(r.ap,512*D));
            TRY(copy(r.qw,D*D)); TRY(copy(r.kw,K*D)); TRY(copy(r.vw,K*D));
            TRY(copy(r.qn,H)); TRY(copy(r.kn,H)); TRY(copy(r.ow,D*D));
            TRY(copy(r.post,D)); TRY(copy(r.mb,4*D)); TRY(copy(r.mp,512*D));
#ifdef MOSAIC_DRAFT_Q8
            TRY(load8(r.gate,*p++)); TRY(load8(r.up,*p++)); TRY(load8(r.down,*p++));
#else
            TRY(copy(r.gate,D*M)); TRY(copy(r.up,D*M)); TRY(copy(r.down,M*D));
#endif
        }
        pred=(const B*)*p++; succ=(const B*)*p++;
        TRY(buf(weight,rows*256,*p++)); TRY(copy(scale,rows*32)); TRY(copy(bias,rows*32));
        for(auto &pair:cache) for(auto &b:pair) TRY(buf(b,W*K));
        TRY(buf(raw,Batch*D*5));
        TRY(buf(x,Batch*D)); TRY(buf(z,Batch*D)); TRY(buf(a,Max*D));
        TRY(buf(q,Max*D)); TRY(buf(k,Batch*K)); TRY(buf(v,Batch*K));
        TRY(buf(att,Max*D)); TRY(buf(delta,Max*512)); TRY(buf(gate,Max*M));
        TRY(buf(up,Max*M)); TRY(buf(h,Max*D)); TRY(buf(edge_out,Max*K));
        TRY(buf(logits,Max*rows));
#ifdef MOSAIC_DRAFT_TOP
        TRY(buf(picks,Max*draft_scratch(rows)));
        TRY(buf(merge,Max*draft_scratch(draft_scratch(rows))));
#else
        scores.resize(Max*rows);
#endif
        return 0;
    }
    int mm(const B *w,const B *src,B *dst,int n,int out,int in=D) {
        float one=1,zero=0;
        TRY(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,out,n,in,&one,w,CUDA_R_16BF,in,
            src,CUDA_R_16BF,in,&zero,dst,CUDA_R_16BF,out,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        return 0;
    }
    int kv(int i,B *src,int n) {
        auto &r=l[i];
        TRY(mm(r.kw,src,k,n,K)); TRY(mm(r.vw,src,v,n,K));
        rms<H><<<n*2,128>>>(k,r.kn,k);
        rotate<<<n*2,64>>>(k,2,past);
        return 0;
    }
    int ingest(const float *f,int n){
        REQUIRE(n>0 && n<=Batch);
        TRY(cudaMemcpy(raw,f,n*D*5*sizeof(float),cudaMemcpyHostToDevice));
        convert<<<n*D*5/256,256>>>(raw,features,n*D*5);
        TRY(mm(fc,features,x,n,D,5*D));
        rms<D><<<n,128>>>(x,hidden,x);
        for(int i=0;i<5;i++){
            TRY(kv(i,x,n));
            scatter<<<n,K>>>(cache[i][0],k,past);
            scatter<<<n,K>>>(cache[i][1],v,past);
        }
        past+=n;
        TRY(cudaGetLastError());
        return 0;
    }
    int propose(const float *emb,int anchor,int n,int *out,float *debug) {
        REQUIRE(past>0 && anchor>=0 && anchor<V && n>=1 && n<Max);
        int rows=n+1;
        TRY(cudaMemcpy(raw,emb,2*D*sizeof(float),cudaMemcpyHostToDevice));
        convert<<<2*D/256,256>>>(raw,x,2*D);
        for(int j=2;j<rows;j++) TRY(cudaMemcpyAsync(x+j*D,x+D,D*sizeof(B),cudaMemcpyDeviceToDevice));
        for(int i=0;i<5;i++){
            auto &r=l[i];
            rms<D><<<rows,128>>>(x,r.in,z);
            TRY(mm(r.ap,z,delta,rows,512));
            conv<false><<<rows*D/256,256>>>(z,a,delta,r.ab);
            TRY(mm(r.qw,a,q,rows,D));
            rms<H><<<rows*16,128>>>(q,r.qn,q);
            rotate<<<rows*16,64>>>(q,16,past);
            TRY(kv(i,a,rows));
            attention<<<rows*16,256>>>(q,cache[i][0],cache[i][1],k,v,att,past);
            TRY(mm(r.ow,att,a,rows,D));
            conv<true><<<rows*D/256,256>>>(a,x,delta,r.ab);
            rms<D><<<rows,128>>>(x,r.post,z);
            TRY(mm(r.mp,z,delta,rows,512));
            conv<false><<<rows*D/256,256>>>(z,a,delta,r.mb);
#ifdef MOSAIC_DRAFT_Q8
            draft8::encode(a,activations,rows*D);
            TRY(draft8::multiply(r.gate,activations,gate,rows,M,D));
            TRY(draft8::multiply(r.up,activations,up,rows,M,D));
#else
            TRY(mm(r.gate,a,gate,rows,M)); TRY(mm(r.up,a,up,rows,M));
#endif
            silu<<<rows*M/256,256>>>(gate,up);
#ifdef MOSAIC_DRAFT_Q8
            draft8::encode(gate,activations,rows*M);
            TRY(draft8::multiply(r.down,activations,a,rows,D,M));
#else
            TRY(mm(r.down,gate,a,rows,D,M));
#endif
            conv<true><<<rows*D/256,256>>>(a,x,delta,r.mb);
        }
        rms<D><<<n,128>>>(x+D,norm,h);
        TRY(mm(edge,h,edge_out,n,K));
        #define RUN(N) case N: head<N><<<vocab,128>>>(weight,scale,bias,h,logits);break
        switch(n){RUN(1);RUN(2);RUN(3);RUN(4);RUN(5);RUN(6);RUN(7);}
        #undef RUN
        B e[Max*K];
#ifdef MOSAIC_DRAFT_TOP
        DraftPick result[Max*16];
        auto shortlist=draft_top16(logits,picks,merge,n,vocab);
        TRY(cudaMemcpy(result,shortlist,n*16*sizeof(DraftPick),cudaMemcpyDeviceToHost));
#else
        TRY(cudaMemcpy(scores.data(),logits,n*vocab*sizeof(float),cudaMemcpyDeviceToHost));
#endif
        TRY(cudaMemcpy(e,edge_out,n*K*sizeof(B),cudaMemcpyDeviceToHost));
        if(debug) {
            std::vector<B> values(n*D);
            TRY(cudaMemcpy(values.data(),h,n*D*sizeof(B),cudaMemcpyDeviceToHost));
            for(int i=0;i<n*D;i++) debug[i]=float(values[i]);
        }
        for(int j=0;j<n;j++){
            int ids[16]={}; float vals[16]; std::fill_n(vals,16,-INFINITY);
#ifdef MOSAIC_DRAFT_TOP
            for(int t=0;t<16;t++){
                ids[t]=result[j*16+t].id;
                vals[t]=result[j*16+t].score;
            }
#else
            const float *s=scores.data()+j*vocab;
            auto insert=[&](int t){
                if(!(s[t]>vals[15])) return;
                int idx=15;
                while(idx && s[t]>vals[idx-1]){vals[idx]=vals[idx-1];ids[idx]=ids[idx-1];--idx;}
                ids[idx]=t; vals[idx]=s[t];
            };
            int t=0;
#ifdef __AVX2__
            // The cutoff only rises. Skip losing lanes and recheck survivors
            // in ID order to retain the original top-16 tie behaviour.
            for(;t+8<=vocab;t+=8){
                unsigned mask=_mm256_movemask_ps(_mm256_cmp_ps(
                    _mm256_loadu_ps(s+t),_mm256_set1_ps(vals[15]),_CMP_GT_OQ));
                for(;mask;mask&=mask-1) insert(t+__builtin_ctz(mask));
            }
#endif
            for(;t<vocab;t++) insert(t);
#endif
            REQUIRE(std::isfinite(vals[15]));
            float best=-INFINITY, second=-INFINITY;
            for(int t=0;t<16;t++){
                float score=vals[t];
                for(int d=0;d<K;d++) score+=float(e[j*K+d])*float(pred[anchor*K+d])*float(succ[ids[t]*K+d]);
                if(score>best){second=best;best=score;out[j]=ids[t];}
                else if(score>second) second=score;
            }
            REQUIRE(std::isfinite(best));
            margin[j]=best-second;
            anchor=out[j];
        }
        return 0;
    }
};

extern "C" int draft_open(Model **m,const void **weights,int rows){
    *m=new Model();
    int status=(*m)->init(weights,rows);
    if(status){delete *m;*m=nullptr;}
    return status;
}
extern "C" void draft_close(Model *m){delete m;}
extern "C" void draft_reset(Model *m){m->past=0;}
extern "C" const float *draft_margins(Model *m){return m->margin;}
extern "C" int draft_sync(){TRY(cudaStreamSynchronize(nullptr));return 0;}
extern "C" int draft_ingest(Model *m,const float *features,int n){return m->ingest(features,n);}
extern "C" int draft_propose(Model *m,const float *emb,int anchor,int n,int *out,float *debug){
    return m->propose(emb,anchor,n,out,debug);
}
