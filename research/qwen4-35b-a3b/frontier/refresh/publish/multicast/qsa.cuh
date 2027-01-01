// One-token Qwen4 pooled attention, sm_86. Keep the reference's four
// sequential FP32 products per lane, XOR reduction and ordered head sum.
#include "getrows.cuh"
#include "fill.cuh"
#include "lightning-indexer.cuh"
#include "top-k-mask.cuh"
#include "internal-ops.cuh"

static __global__ void mosaic_index_score(
        const float4 *q, const char *keys, const int *cells, const half *mask,
        float weight, float *out, int count, int pitch, int capacity) {
    constexpr int rows=4;
    const int lane=threadIdx.x%32;
    const int first=(blockIdx.x*4+threadIdx.x/32)*rows;
    if (first>=count) return;
    float4 query[4], key[rows];
    #pragma unroll
    for (int h=0; h<4; ++h) query[h]=q[h*32+lane];
    #pragma unroll
    for (int r=0; r<rows; ++r) {
        const int p=cells[min(first+r,count-1)];
        // Even masked pools have a valid dummy cell. Never dereference a
        // corrupt index or silently substitute a different attention key.
        if (unsigned(p)>=unsigned(capacity)) __trap();
        const auto *k=(const block_q8_0 *)(keys+int64_t(p)*pitch)+lane/8;
        const float d=__half2float(k->d);
        const int8_t *v=k->qs+4*(lane%8);
        key[r]=make_float4(d*v[0],d*v[1],d*v[2],d*v[3]);
    }
    float score[rows]={};
    #pragma unroll
    for (int h=0; h<4; ++h) {
        #pragma unroll
        for (int r=0; r<rows; ++r) {
            float s=0.f;
            ggml_cuda_mad(s,query[h].x,key[r].x);
            ggml_cuda_mad(s,query[h].y,key[r].y);
            ggml_cuda_mad(s,query[h].z,key[r].z);
            ggml_cuda_mad(s,query[h].w,key[r].w);
            s=warp_reduce_sum<32,true>(s);
            score[r]+=(s>0.f ? s : 0.f)*weight;
        }
    }
    #pragma unroll
    for (int r=0; r<rows; ++r)
        if (!lane && first+r<count) out[first+r]=score[r]+__half2float(mask[first+r]);
}

// Each warp ranks one picked block once. Equal picks retain their original
// order. Row IDs and the half mask share the same validity and tail checks.
static __global__ void mosaic_selected_rows(
        const int *picks, const float *scores, const int *blocks, const int *tail,
        int *ids, half *mask, int n, int width, int pools, int extra, int limit, int rows) {
    const int k=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    int pos,cell=-1;
    if (k<n) {
        const int p=picks[k];
        int rank=0;
        for (int start=0; start<n; start+=32) {
            const int j=start+lane;
            const int a=j<n ? picks[j] : INT_MAX;
            rank+=__popc(__ballot_sync(0xffffffffu,j<n && (a<p || (a==p && j<k))));
        }
        if (lane>=width) return;
        pos=rank*width+lane;
        if (unsigned(p)<unsigned(pools) && scores[p]>-INFINITY) cell=blocks[p*width+lane];
    } else {
        const int i=(k-n)*32+lane;
        pos=n*width+i;
        if (pos>=rows) return;
        if (i<extra) cell=tail[i];
    }
    if (unsigned(cell)>=unsigned(limit)) cell=-1;
    ids[pos]=cell;
    mask[pos]=__float2half(cell>=0 ? 0.f : -INFINITY);
}

static bool mosaic_qsa_overlap(const ggml_tensor *a,const ggml_tensor *b) {
    return uintptr_t(a->data)<uintptr_t(b->data)+ggml_nbytes(b) &&
           uintptr_t(b->data)<uintptr_t(a->data)+ggml_nbytes(a);
}

static bool mosaic_qsa_score(ggml_backend_cuda_context &ctx,ggml_cgraph *graph,int i,bool check) {
    if (i+4>=graph->n_nodes) return false;
    auto **n=graph->nodes+i;
    auto *g=n[0], *v=n[1], *k=n[2], *w=n[3], *out=n[4];
    if (g->ne[0]!=34 || g->type!=GGML_TYPE_I32) return false;
    const ggml_op ops[]={GGML_OP_GET_ROWS,GGML_OP_VIEW,GGML_OP_RESHAPE,GGML_OP_FILL,GGML_OP_LIGHTNING_INDEXER};
    const int last=i+4;
    if (out->op!=GGML_OP_LIGHTNING_INDEXER || v->src[0]!=g || k->src[0]!=v ||
        out->src[1]!=k || out->src[2]!=w || v->data!=g->data || k->data!=g->data ||
        !ggml_can_fuse_subgraph(graph,i,5,ops,&last,1) ||
        !ggml_cuda_check_fusion_memory_ranges(graph,i,5,&last,1)) return false;
    auto *src=g->src[0], *cells=g->src[1], *q=out->src[0], *mask=out->src[3];
    const int64_t count=out->ne[0];
    if (!mask || !q || !src || !cells || !ggml_is_vector(out) || count<=0 || count>131072 ||
        src->type!=GGML_TYPE_I32 || !ggml_is_matrix(src) || src->ne[0]!=34 ||
        src->nb[0]!=4 || src->nb[1]!=272 || uintptr_t(src->data)%2 || src->ne[1]>INT_MAX ||
        cells->type!=GGML_TYPE_I32 || !ggml_is_vector(cells) || cells->ne[0]!=count ||
        k->type!=GGML_TYPE_Q8_0 || k->ne[0]!=128 || k->ne[1]!=1 || k->ne[2]!=count ||
        q->type!=GGML_TYPE_F32 || q->ne[0]!=128 || q->ne[1]!=4 || !ggml_is_matrix(q) ||
        uintptr_t(q->data)%16 || w->type!=GGML_TYPE_F32 || ggml_nelements(w)!=4 ||
        mask->type!=GGML_TYPE_F16 || mask->nb[0]!=2 || mask->ne[0]!=count ||
        out->type!=GGML_TYPE_F32 || !ggml_is_contiguous(out) || !ggml_is_contiguous(q) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(k) || !ggml_is_contiguous(cells)) return false;
    // The generic range check exempts graph leaves. Check those too.
    for (auto *input:{src,cells,q,mask}) if (mosaic_qsa_overlap(out,input)) return false;
    auto launch=[&](float *dst){
        mosaic_index_score<<<(count+15)/16,128,0,ctx.stream()>>>((const float4 *)q->data,(const char *)src->data,
            (const int *)cells->data,(const half *)mask->data,ggml_get_op_params_f32(w,0),dst,count,src->nb[1],src->ne[1]);
        CUDA_CHECK(cudaGetLastError());
    };
    if (check) {
        ggml_cuda_pool_alloc<float> ref(ctx.pool(),count);
        launch(ref.get());
        ggml_cuda_op_get_rows(ctx,g);
        ggml_cuda_op_fill(ctx,w);
        ggml_cuda_lightning_indexer(ctx,out);
        mosaic_hc_compare(ctx.stream(),ref.get(),out->data,count*sizeof(float));
        fprintf(stderr,"MSC index check %lld scores equal\n",(long long)count);
    } else {
        launch((float *)out->data);
        static const bool shown=[] { fprintf(stderr,"MSC index fusion enabled\n"); return true; }();
        (void)shown;
    }
    return true;
}

static int mosaic_qsa_rows(ggml_backend_cuda_context &ctx,ggml_cgraph *graph,int i,bool check) {
    auto *a=graph->nodes[i];
    const char *id=ggml_internal_op_id(a);
    if (!id || strcmp(id,"ggml_internal_top_k_rows") || !ggml_is_vector(a)) return 0;
    int next=i+1;
    // The mask may be reshaped for attention between the two custom ops.
    // Only cross a metadata-only view. Both real outputs remain live.
    if (next<graph->n_nodes &&
           (graph->nodes[next]->op==GGML_OP_VIEW || graph->nodes[next]->op==GGML_OP_RESHAPE ||
            graph->nodes[next]->op==GGML_OP_PERMUTE || graph->nodes[next]->op==GGML_OP_TRANSPOSE)) ++next;
    if (next>=graph->n_nodes) return 0;
    auto *b=graph->nodes[next];
    const char *other=ggml_internal_op_id(b);
    if (!other || strcmp(id,other)) return 0;
    if (a->type==GGML_TYPE_F16) std::swap(a,b);
    if (a->type!=GGML_TYPE_I32 || b->type!=GGML_TYPE_F16 || !ggml_is_vector(a) ||
        !ggml_are_same_shape(a,b) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        ggml_get_op_params_i32(a,GGML_INTERNAL_OP_PARAMS+1)!=1 ||
        ggml_get_op_params_i32(b,GGML_INTERNAL_OP_PARAMS+1)!=1) return 0;
    for (int j=0;j<4;++j)
        if (!a->src[j] || a->src[j]!=b->src[j] || !ggml_is_contiguous(a->src[j])) return 0;
    auto *k=a->src[0], *s=a->src[1], *blocks=a->src[2], *tail=a->src[3];
    const int kv=ggml_get_op_params_i32(a,GGML_INTERNAL_OP_PARAMS);
    if (kv<=0 || kv!=ggml_get_op_params_i32(b,GGML_INTERNAL_OP_PARAMS) ||
        k->type!=GGML_TYPE_I32 || s->type!=GGML_TYPE_F32 || blocks->type!=GGML_TYPE_I32 ||
        tail->type!=GGML_TYPE_I32 || !ggml_is_vector(k) || !ggml_is_vector(s) ||
        !ggml_is_matrix(blocks) || !ggml_is_vector(tail) || blocks->ne[0]>32 ||
        blocks->ne[1]!=s->ne[0] || s->ne[0]>131072 || k->ne[0]>2048 ||
        a->ne[0]>131072 || a->ne[0]<k->ne[0]*blocks->ne[0]+tail->ne[0]) return 0;
    if (mosaic_qsa_overlap(a,b)) return 0;
    for (auto *input:{k,s,blocks,tail})
        if (mosaic_qsa_overlap(a,input) || mosaic_qsa_overlap(b,input)) return 0;
    const int outputs[]={i,next};
    const ggml_op ops[]={GGML_OP_CUSTOM,GGML_OP_CUSTOM};
    if (!ggml_can_fuse_subgraph_ext(graph,outputs,2,ops,outputs,2) ||
        !ggml_cuda_check_fusion_memory_ranges(graph,i,next-i+1,outputs,2)) return 0;
    const int n=k->ne[0], width=blocks->ne[0], rows=a->ne[0];
    const int warps=n+(rows-n*width+31)/32;
    auto launch=[&](int *ids,half *mask) {
        mosaic_selected_rows<<<(warps+3)/4,128,0,ctx.stream()>>>(
            (const int *)k->data,(const float *)s->data,(const int *)blocks->data,(const int *)tail->data,
            ids,mask,n,width,s->ne[0],tail->ne[0],kv,rows);
        CUDA_CHECK(cudaGetLastError());
    };
    if (check) {
        ggml_cuda_pool_alloc<int> ids(ctx.pool(),rows);
        ggml_cuda_pool_alloc<half> mask(ctx.pool(),rows);
        launch(ids.get(),mask.get());
        ggml_cuda_op_top_k_rows(ctx,a);
        ggml_cuda_op_top_k_rows(ctx,b);
        mosaic_hc_compare(ctx.stream(),ids.get(),a->data,rows*sizeof(int));
        mosaic_hc_compare(ctx.stream(),mask.get(),b->data,rows*sizeof(half));
        fprintf(stderr,"MSC rows check %d picks %d width %d rows equal\n",n,width,rows);
    } else {
        launch((int *)a->data,(half *)b->data);
        static const bool shown=[] { fprintf(stderr,"MSC row fusion enabled\n"); return true; }();
        (void)shown;
    }
    return next-i;
}

static int mosaic_qsa_fuse(ggml_backend_cuda_context &ctx,ggml_cgraph *graph,int i) {
    static const int mode=[](){
        const char *v=getenv("MOSAIC_QSA");
        if (!v || !strcmp(v,"0")) return 0;
        const char *d=getenv("MOSAIC_DENSE");
        if (strcmp(v,"1") || !d) return 0;
        return !strcmp(d,"check") ? 2 : int(!strcmp(d,"1"));
    }();
    if (!mode || !ctx.stream_context().concurrent_events.empty() ||
        ggml_cuda_info().devices[ctx.device].cc!=GGML_CUDA_CC_AMPERE_GA10X) return 0;
    if (mode==2) {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(),&capture));
        GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
    }
    if (graph->nodes[i]->op==GGML_OP_GET_ROWS && mosaic_qsa_score(ctx,graph,i,mode==2)) return 4;
    if (graph->nodes[i]->op==GGML_OP_CUSTOM) return mosaic_qsa_rows(ctx,graph,i,mode==2);
    return 0;
}
