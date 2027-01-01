// Independent GGML CUDA graph versus one eight-way packed operation.
// Each nonzero operand is a real on-disk expert, including its scales.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <cuda_runtime.h>
#include "expert.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

static Expert *device;
static const Expert *table(int,int,const int *,const float *,cudaStream_t) {return device;}
extern "C" int compare_expert(int gu,int down,char *data,float *input,int rows,double *out) {
    budget_register(table);
    auto backend=ggml_backend_cuda_init(0);
    auto ctx=ggml_init({8u<<20,nullptr,true});
    auto gf=ggml_new_graph(ctx);
    auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,2048,rows);
    auto g=ggml_new_tensor_2d(ctx,(ggml_type)gu,2048,512);
    auto u=ggml_new_tensor_2d(ctx,(ggml_type)gu,2048,512);
    auto d=ggml_new_tensor_2d(ctx,(ggml_type)down,512,2048);
    auto h=ggml_mul(ctx,ggml_silu(ctx,ggml_mul_mat(ctx,g,x)),ggml_mul_mat(ctx,u,x));
    auto ref=ggml_mul_mat(ctx,d,h);
    ggml_build_forward_expand(gf,ref);
    auto ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,8,rows);
    auto w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,8,rows);
    ggml_tensor *args[]={x,ids,w};
    auto test=ggml_custom_4d(ctx,GGML_TYPE_F32,2048,rows,1,1,args,3,nullptr,1,(void*)"budget45_moe");
    ggml_build_forward_expand(gf,test);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,backend);
    ggml_backend_tensor_set(x,input,0,ggml_nbytes(x));
    for(auto *a:{g,u,d}) {
        ggml_backend_tensor_set(a,data,0,ggml_nbytes(a));
        data+=ggml_nbytes(a);
    }
    int id[8*128]; float wt[8*128];
    for(int i=0;i<8*rows;i++){id[i]=i%8; wt[i]=i%8==3 ? 1.f : .25f;}
    ggml_backend_tensor_set(ids,id,0,ggml_nbytes(ids));
    ggml_backend_tensor_set(w,wt,0,ggml_nbytes(w));
    Expert slots[8]{};
    slots[3]={(char*)g->data,(char*)u->data,(char*)d->data,gu,down};
    if(cudaMalloc(&device,sizeof(slots))!=cudaSuccess ||
       cudaMemcpy(device,slots,sizeof(slots),cudaMemcpyHostToDevice)!=cudaSuccess) return 1;
    if(ggml_backend_graph_compute(backend,gf)!=GGML_STATUS_SUCCESS) return 2;
    float a[2048*128],b[2048*128];
    ggml_backend_tensor_get(ref,a,0,ggml_nbytes(ref));
    ggml_backend_tensor_get(test,b,0,ggml_nbytes(test));
    double energy=0,error=0,peak=0;
    for(int i=0;i<rows*2048;i++){
        double diff=a[i]-b[i];
        energy+=a[i]*a[i]; error+=diff*diff; peak=std::max(peak,std::abs(diff));
    }
    out[0]=std::sqrt(error/energy); out[1]=peak;
    cudaFree(device);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
