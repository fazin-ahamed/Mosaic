// Qwen4 single-token HC bottleneck. Keep both visible tensors in the original
// graph. The four injection values at the end of scaled bypass SiLU.
#include "ggml-cuda.h"
#include "quantize.cuh"
#include "scale.cuh"

void mosaic_hc_up(cudaStream_t, const void *, const block_q8_1 *, float *);

static __global__ void mosaic_hc_prepare(const float *src, float *scaled, float *activated,
                                        block_q8_1 *packed, float scale, float bias) {
    static_assert(QK8_1 == 32);
    const int i = threadIdx.x;
    const int lane = i % 32;
    const float x = src[i]*scale + bias;
    scaled[i] = x;
    if (i < 4) scaled[256+i] = src[256+i]*scale + bias;

    const float v = ggml_cuda_op_silu_single(x);
    activated[i] = v;
    const float amax = warp_reduce_max<32>(fabsf(v));
    const float d = amax/127.f;
    const int8_t q = amax == 0.f ? 0 : roundf(v/d);
    const int sum = warp_reduce_sum<32,true>((int)q);
    packed[i/32].qs[lane] = q;
    if (!lane) packed[i/32].ds = make_half2(d,d*sum);
}

static void mosaic_hc_compare(cudaStream_t stream, const void *a, const void *b, size_t size) {
    std::vector<char> lhs(size),rhs(size);
    CUDA_CHECK(cudaMemcpyAsync(lhs.data(),a,size,cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaMemcpyAsync(rhs.data(),b,size,cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GGML_ASSERT(lhs == rhs);
}

static bool mosaic_hc_fuse(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i) {
    static const int mode = [] {
        const char *hc = getenv("MOSAIC_HC_PREP"), *dense = getenv("MOSAIC_DENSE");
        if (!hc || strcmp(hc,"1") || !dense) return 0;
        return !strcmp(dense,"check") ? 2 : int(!strcmp(dense,"1"));
    }();
    if (!mode || i+3 >= graph->n_nodes || !ctx.stream_context().concurrent_events.empty()) return false;
    auto **n = graph->nodes+i;
    auto *s = n[0], *view = n[1], *act = n[2], *mm = n[3];
    if (view->op != GGML_OP_VIEW || act->op != GGML_OP_UNARY || mm->op != GGML_OP_MUL_MAT ||
        view->src[0] != s || view->data != s->data || act->src[0] != view || mm->src[1] != act ||
        ggml_get_unary_op(act) != GGML_UNARY_OP_SILU || ggml_get_src_scale(mm,0) || ggml_get_src_scale(mm,1)) return false;
    auto *input = s->src[0], *w = mm->src[0];
    auto row = [](const ggml_tensor *t, int count) {
        return t->type == GGML_TYPE_F32 && t->ne[0] == count && ggml_nelements(t) == count &&
               ggml_is_contiguous(t);
    };
    if (!row(input,260) || !row(s,260) || !row(view,256) || !row(act,256) || !row(mm,8192) ||
        w->type != GGML_TYPE_Q4_K || w->ne[0] != 256 || w->ne[1] != 8192 || !ggml_is_matrix(w) ||
        !ggml_is_contiguous(w) || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_AMPERE_GA10X ||
        !ggml_cuda_should_fuse_mul_mat_vec_q(mm)) return false;
    // Scale can be in place. Do not let any activation store race another
    // lane's input or the four live injection values. The MM runs afterwards.
    auto overlaps = [](const ggml_tensor *a, const ggml_tensor *b) {
        return uintptr_t(a->data) < uintptr_t(b->data)+ggml_nbytes(b) &&
               uintptr_t(b->data) < uintptr_t(a->data)+ggml_nbytes(a);
    };
    if ((s->data != input->data && overlaps(s,input)) || overlaps(act,input) || overlaps(act,s)) return false;
    const cudaStream_t stream = ctx.stream();
    const float scale = ggml_get_op_params_f32(s,0), bias = ggml_get_op_params_f32(s,1);
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),8);
    auto launch = [&](float *a, float *b, float *c) {
        mosaic_hc_prepare<<<1,256,0,stream>>>((const float *)input->data,a,b,q.get(),scale,bias);
        mosaic_hc_up(stream,w->data,q.get(),c);
        CUDA_CHECK(cudaGetLastError());
    };
    if (mode == 1) {
        launch((float *)s->data,(float *)act->data,(float *)mm->data);
        static const bool shown = [] { fprintf(stderr,"MSC HC preparation enabled\n"); return true; }();
        (void)shown;
    } else {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
        GGML_ASSERT(capture == cudaStreamCaptureStatusNone);
        ggml_cuda_pool_alloc<float> tmp(ctx.pool(),260+256+8192);
        launch(tmp.get(),tmp.get()+260,tmp.get()+516);
        ggml_cuda_op_scale(ctx,s);
        ggml_cuda_op_silu(ctx,act);
        ggml_cuda_pool_alloc<block_q8_1> ref(ctx.pool(),8);
        quantize_row_q8_1_cuda(act->data,act->type,ref.get(),256,256,256,256,256,1,1,1,stream);
        mosaic_hc_compare(stream,tmp.get(),s->data,260*sizeof(float));
        mosaic_hc_compare(stream,tmp.get()+260,act->data,256*sizeof(float));
        mosaic_hc_compare(stream,q.get(),ref.get(),8*sizeof(block_q8_1));
        ggml_cuda_mul_mat_vec_q(ctx,w,act,nullptr,mm);
        mosaic_hc_compare(stream,tmp.get()+516,mm->data,8192*sizeof(float));
        fprintf(stderr,"MSC HC check %s 260 256 288 8192 OK\n",w->name);
    }
    return true;
}

// Optional second stage. Each CTA owns one complete stream. Keep the
// component order and 512-thread tree of the vectorized RMSNorm kernel.
void mosaic_hc_down(cudaStream_t, const void *, const block_q8_1 *, float *);

static __global__ void mosaic_hc_post_norm(const float4 *x, const float4 *residual,
        const float *inject, const float4 *gamma, float4 *post, float4 *normalized,
        block_q8_1 *packed, float gate_scale, float eps) {
    const int i = blockIdx.x*512+threadIdx.x;
    const float p = gate_scale*(1.f/(1.f+expf(-inject[blockIdx.x])));
    const float4 v = x[threadIdx.x], r = residual[i], m = gamma[i];
    const float4 h = make_float4(v.x*p+r.x,v.y*p+r.y,v.z*p+r.z,v.w*p+r.w);
    post[i] = h;
    __shared__ float sums[32];
    float ss = h.x*h.x+h.y*h.y+h.z*h.z+h.w*h.w;
    ss = block_reduce<block_reduce_method::SUM,512>(ss,sums);
    const float scale = rsqrtf(ss/2048.f+eps);
    const float4 y = make_float4(scale*h.x*m.x,scale*h.y*m.y,scale*h.z*m.z,scale*h.w*m.w);
    normalized[i] = y;
    // Eight adjacent lanes own 32 floats. Only max and integer sum are
    // regrouped. Float dot products still run in the regular Q8_0 kernel.
    float amax = fmaxf(fmaxf(fabsf(y.x),fabsf(y.y)),fmaxf(fabsf(y.z),fabsf(y.w)));
    amax = warp_reduce_max<8>(amax);
    const float d = amax/127.f;
    const char4 q = amax == 0.f ? make_char4(0,0,0,0) :
            make_char4(roundf(y.x/d),roundf(y.y/d),roundf(y.z/d),roundf(y.w/d));
    const int sum = warp_reduce_sum<8>(int(q.x)+q.y+q.z+q.w);
    auto &b = packed[i/8];
    reinterpret_cast<char4 *>(b.qs)[i%8] = q;
    if (i%8 == 0) b.ds = make_half2(d,d*sum);
}

static bool mosaic_hc_post_fuse(ggml_backend_cuda_context &ctx, ggml_cgraph *graph, int i) {
    static const int mode = [] {
        const char *hc = getenv("MOSAIC_HC_POST"), *dense = getenv("MOSAIC_DENSE"), *rows = getenv("MOSAIC_Q8_ROWS");
        if (!hc || strcmp(hc,"1") || !dense || !rows || strcmp(rows,"1")) return 0;
        return !strcmp(dense,"check") ? 2 : int(!strcmp(dense,"1"));
    }();
    if (!mode || i+7 >= graph->n_nodes || !ctx.stream_context().concurrent_events.empty()) return false;
    auto **n = graph->nodes+i;
    auto *post=n[2], *norm=n[3], *mul=n[4], *view=n[5], *streams=n[6], *mm=n[7];
    if (post->op != GGML_OP_DSV4_HC_POST || norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL ||
        // The second reshape is the view used later by HC_PRE. It has no
        // kernel. Both views must still point at the materialized MUL result.
        view->op != GGML_OP_RESHAPE || streams->op != GGML_OP_RESHAPE ||
        streams->src[0]!=view || streams->data!=mul->data || view->data!=mul->data ||
        mm->op != GGML_OP_MUL_MAT || norm->src[0]!=post || post->src[3] ||
        mul->src[0]!=norm || view->src[0]!=mul || mm->src[1]!=view || mm->ne[0]!=260 ||
        ggml_get_src_scale(mm,0) || ggml_get_src_scale(mm,1) ||
        !ggml_cuda_can_fuse(graph,i,{GGML_OP_UNARY,GGML_OP_SCALE,GGML_OP_DSV4_HC_POST},{GGML_UNARY_OP_SIGMOID}) ||
        !ggml_cuda_can_fuse(graph,i+3,{GGML_OP_RMS_NORM,GGML_OP_MUL},{})) return false;
    auto *x=post->src[0], *res=post->src[1], *gate=n[0]->src[0], *gamma=mul->src[1], *w=mm->src[0];
    auto matrix=[](const ggml_tensor *a, int k, int rows) {
        return a->type==GGML_TYPE_F32 && ggml_is_matrix(a) && a->ne[0]==k && a->ne[1]==rows &&
               ggml_is_contiguous(a) && (k==4 || ggml_cuda_is_aligned(a,16));
    };
    if (!matrix(x,2048,1) || !matrix(res,2048,4) || !matrix(gate,4,1) || !matrix(gamma,2048,4) ||
        !matrix(post,2048,4) || !matrix(mul,2048,4) || !matrix(view,8192,1) || !matrix(mm,260,1) ||
        w->type!=GGML_TYPE_Q8_0 || w->ne[0]!=8192 || w->ne[1]!=260 || !ggml_is_matrix(w) ||
        !ggml_is_contiguous(w) || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
        ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc!=GGML_CUDA_CC_AMPERE_GA10X ||
        !ggml_cuda_should_fuse_mul_mat_vec_q(mm)) return false;
    // Each thread loads its own residual element before either store. A
    // partial overlap is unsafe even when both tensors have the same shape.
    const int outputs[]={i+2,i+4};
    for (auto *dst : {post,mul}) {
        if (dst->data != res->data && uintptr_t(dst->data)<uintptr_t(res->data)+ggml_nbytes(res) &&
            uintptr_t(res->data)<uintptr_t(dst->data)+ggml_nbytes(dst)) return false;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(graph,i,5,outputs,2,res) ||
        (uintptr_t(post->data)<uintptr_t(mul->data)+ggml_nbytes(mul) &&
         uintptr_t(mul->data)<uintptr_t(post->data)+ggml_nbytes(post))) return false;
    auto stream=ctx.stream();
    const float scale=ggml_get_op_params_f32(n[1],0), eps=ggml_get_op_params_f32(norm,0);
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),256);
    auto launch=[&](void *a,void *b,void *c) {
        mosaic_hc_post_norm<<<4,512,0,stream>>>((const float4 *)x->data,(const float4 *)res->data,
            (const float *)gate->data,(const float4 *)gamma->data,(float4 *)a,(float4 *)b,q.get(),scale,eps);
        mosaic_hc_down(stream,w->data,q.get(),(float *)c);
        CUDA_CHECK(cudaGetLastError());
    };
    if (mode==1) {
        launch(post->data,mul->data,mm->data);
        static const bool shown=[] { fprintf(stderr,"MSC HC post enabled\n"); return true; }();
        (void)shown;
    } else {
        cudaStreamCaptureStatus capture;
        CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
        GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
        ggml_cuda_pool_alloc<float> tmp(ctx.pool(),2*8192+260);
        launch(tmp.get(),tmp.get()+8192,tmp.get()+16384);
        ggml_cuda_op_dsv4_hc_post(ctx,post,nullptr,n[1]);
        ggml_cuda_op_rms_norm_fused(ctx,norm,mul);
        ggml_cuda_pool_alloc<block_q8_1> ref(ctx.pool(),256);
        quantize_row_q8_1_cuda(mul->data,mul->type,ref.get(),8192,8192,8192,8192,8192,1,1,1,stream);
        mosaic_hc_compare(stream,tmp.get(),post->data,8192*sizeof(float));
        mosaic_hc_compare(stream,tmp.get()+8192,mul->data,8192*sizeof(float));
        mosaic_hc_compare(stream,q.get(),ref.get(),256*sizeof(block_q8_1));
        ggml_cuda_mul_mat_vec_q(ctx,w,view,nullptr,mm);
        mosaic_hc_compare(stream,tmp.get()+16384,mm->data,260*sizeof(float));
        fprintf(stderr,"MSC post check %s 8192 8192 9216 260 OK\n",w->name);
    }
    return true;
}
