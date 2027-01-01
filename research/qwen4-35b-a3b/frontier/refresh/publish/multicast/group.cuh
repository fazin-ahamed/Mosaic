// Only combine independent matrix products with a common activation.
// All output tensors remain visible in the original graph.
static int mosaic_group_mode() {
    static const int mode=[] {
        const char *v=getenv("MOSAIC_GROUPED"), *dense=getenv("MOSAIC_DENSE");
        if (!v || strcmp(v,"1") || !dense) return 0;
        return !strcmp(dense,"check") ? 2 : int(!strcmp(dense,"1"));
    }();
    return mode;
}

static bool mosaic_group_member(const ggml_tensor *t,const ggml_tensor *input,ggml_type type,int rows) {
    if (t->op!=GGML_OP_MUL_MAT || t->src[1]!=input || ggml_get_src_scale(t,0) ||
        ggml_get_src_scale(t,1) || t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
        t->ne[0]!=rows || !ggml_is_matrix(t)) return false;
    auto *w=t->src[0];
    return w && w->op==GGML_OP_NONE && w->type==type && w->ne[0]==2048 && w->ne[1]==rows &&
           ggml_is_matrix(w) && ggml_is_contiguous(w) && w->buffer &&
           ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

// Before allocation the matching rule must be independent of the batch size.
// Only move matmuls whose other argument is an immutable weight.
static int mosaic_group_size(ggml_cgraph *g,int i,bool arrange) {
    auto **n=g->nodes+i;
    auto *input=n[0]->src[1];
    if (!input || input->ne[0]!=2048 || input->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(input) || !ggml_is_contiguous(input)) return 0;
    const bool router=mosaic_group_member(n[0],input,GGML_TYPE_F32,256);
    const bool linear=mosaic_group_member(n[0],input,GGML_TYPE_Q4_K,12288);
    if (!router && !linear && !mosaic_group_member(n[0],input,GGML_TYPE_Q6_K,8192)) return 0;
    const ggml_type type=router?GGML_TYPE_F32:linear?GGML_TYPE_Q8_0:GGML_TYPE_Q6_K;
    const int rows=router?1:linear?64:512;
    const int count=router||linear?2:3;
    int pos[3]={}, found=1;
    const int end=std::min(g->n_nodes-i,arrange?72:count);
    for (int j=1;j<end && found<count;++j)
        if (mosaic_group_member(n[j],input,type,rows)) pos[found++]=j;
    if (found!=count) return 0;
    if (arrange) for (int j=1;j<count;++j) std::rotate(n+j,n+pos[j],n+pos[j]+1);
    return count;
}

// Mirror mmvf's float2 traversal, first warp tree and zero-padded second tree.
// The last block computes the scalar gate in parallel with the router.
static __global__ void mosaic_router_rows(const float2 *router,const float2 *gate,
        const float2 *y,float *out,float *scalar) {
    const int row=blockIdx.x, lane=threadIdx.x;
    const float2 *x=row==256?gate:router+row*1024;
    float sum=0;
    #pragma unroll
    for (int j=lane;j<1024;j+=256) {
        const float2 a=x[j], b=y[j];
        ggml_cuda_mad(sum,a.x,b.x);
        ggml_cuda_mad(sum,a.y,b.y);
    }
    __shared__ float partial[8];
    sum=warp_reduce_sum<32,true>(sum);
    if (!(lane%32)) partial[lane/32]=sum;
    __syncthreads();
    if (lane<32) {
        sum=warp_reduce_sum<32,true>(lane<8?partial[lane]:0.f);
        if (!lane) *(row==256?scalar:out+row)=sum;
    }
}

void mosaic_attention_launch(cudaStream_t,ggml_tensor **,float **,const block_q8_1 *);

static int mosaic_group_fuse(ggml_backend_cuda_context &ctx,ggml_cgraph *g,int i) {
    const int mode=mosaic_group_mode();
    if (!mode || !ggml_is_vector(g->nodes[i]) || !ctx.stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx.device].cc!=GGML_CUDA_CC_AMPERE_GA10X) return 0;
    const int count=mosaic_group_size(g,i,false);
    if (!count) return 0;
    auto **n=g->nodes+i;
    auto *input=n[0]->src[1];
    const int outputs[]={i,i+1,i+2};
    const ggml_op ops[]={GGML_OP_MUL_MAT,GGML_OP_MUL_MAT,GGML_OP_MUL_MAT};
    if (!ggml_is_vector(input) || uintptr_t(input->data)%8 ||
        !ggml_can_fuse_subgraph_ext(g,outputs,count,ops,outputs,count) ||
        !ggml_cuda_check_fusion_memory_ranges(g,i,count,outputs,count)) return 0;
    const bool router=n[0]->ne[0]==256;
    int total=0;
    for (int j=0;j<count;++j) {
        if (!ggml_is_vector(n[j]) || uintptr_t(n[j]->src[0]->data)%8 ||
            ggml_backend_buffer_get_type(n[j]->src[0]->buffer)!=ggml_backend_cuda_buffer_type(ctx.device) ||
            (!router && !ggml_cuda_should_fuse_mul_mat_vec_q(n[j])) ||
            mosaic_qsa_overlap(input,n[j])) return 0;
        for (int k=0;k<j;++k) if (mosaic_qsa_overlap(n[k],n[j])) return 0;
        total+=n[j]->ne[0];
    }
    auto stream=ctx.stream();
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (mode==2) {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
        GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
        tmp.alloc(total);
    }
    float *out[3]={};
    for(int j=0,offset=0;j<count;++j) {
        out[j]=mode==2?tmp.get()+offset:(float *)n[j]->data;
        offset+=n[j]->ne[0];
    }
    if (router) {
        mosaic_router_rows<<<257,256,0,stream>>>((const float2 *)n[0]->src[0]->data,
            (const float2 *)n[1]->src[0]->data,(const float2 *)input->data,out[0],out[1]);
    } else {
        ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),64);
        quantize_row_q8_1_cuda(input->data,input->type,q.get(),2048,2048,2048,2048,2048,1,1,1,stream);
        mosaic_attention_launch(stream,n,out,q.get());
    }
    CUDA_CHECK(cudaGetLastError());
    if (mode==2) {
        for(int j=0;j<count;++j) {
            if (router) ggml_cuda_mul_mat_vec_f(ctx,n[j]->src[0],input,nullptr,n[j]);
            else ggml_cuda_mul_mat_vec_q(ctx,n[j]->src[0],input,nullptr,n[j],nullptr);
            mosaic_hc_compare(stream,out[j],n[j]->data,n[j]->ne[0]*sizeof(float));
        }
        fprintf(stderr,"MSC group check %s %d OK\n",n[0]->src[0]->name,total);
    } else {
        static bool seen[3]={};
        int slot=router?0:count-1;
        if (!seen[slot]) fprintf(stderr,"MSC group enabled rows=%d\n",total);
        seen[slot]=true;
    }
    return count-1;
}
