#include "ggml-cuda.h"
// Plan all three maps concurrently with input quantization. No block reads a
// slot until this kernel has finished on the projection stream.
static __global__ void mosaic_prepare_joint(mosaic_entry up,mosaic_entry gate,mosaic_entry down,
        const int *ids,bool keep,const float *x,block_q8_1 *q) {
    if (blockIdx.x<3) {
        // mosaic_plan_warp selects its second entry for every nonzero block.
        mosaic_plan_warp(up,ids,8,8,blockIdx.x==1?gate:down,nullptr,keep);
    } else {
        mosaic_pack_block(x,q,blockIdx.x-3);
    }
}

static __global__ void mosaic_pack_down(const float *routed,const float *shared,block_q8_1 *q) {
    if (blockIdx.x<128) mosaic_pack_block(routed,q,blockIdx.x);
    else mosaic_pack_block(shared,q+128,blockIdx.x-128);
}

// 8 routed tiles of 16 rows plus two shared Q8 tiles of 8 rows per group.
// Each output retains the original packed dot and warp reduction order.
template<ggml_type Q,bool Early>
static __global__ void mosaic_down_rows(const void *w,const void *sw,const block_q8_1 *q,
        const int *ids,unsigned key,float *out,float *shared) {
    const int group=blockIdx.x/10, channel=blockIdx.x%10;
    if (channel<8) {
        mosaic_root_compute<Q,true,false,!Early,!Early>(w,nullptr,q,ids,out,16,key,channel,group);
    } else {
        mosaic_dense_rows<GGML_TYPE_Q8_0,512,2>(sw,q+128,shared,group*2+channel-8);
    }
}

// One 2048-element input feeds both the shared Q8_0 pair and eight routed
// routed pairs. Interleave independent blocks so the dense rows can execute
// while the routed blocks wait for mapped expert stripes. No cross-CTA reads.
template<ggml_type Q,bool Early>
static __global__ void mosaic_shared_rows(
        const void *up, const void *gate, const void *shared_up, const void *shared_gate,
        const block_q8_1 *q, const int *ids, unsigned keys, float *routed, float *shared) {
    if constexpr (Early) {
        // A unique leader owns each fill. Later calls see complete rows through
        // stream ordering, even for duplicate IDs. Hits never read host weights.
        if (blockIdx.x<256) {
            const auto &d=mosaic_table[keys>>16];
            const int job=blockIdx.x%8;
            if(job>=d.map->jobs) return;
            const unsigned id=ids[__ffs(d.map->groups[job])-1];
            if(id>=256 || !d.map->counts[id]) return;
            const int slot=d.map->slot[id]-1;
            if(unsigned(slot)>=unsigned(d.capacity)) __trap();
            const auto *src=(const uint4 *)((const char *)d.origin+id*d.stride);
            auto *dst=(uint4 *)(d.rows+slot*d.stride);
            for (int j=(blockIdx.x/8)*128+threadIdx.x;j<d.stride/16;j+=4096) dst[j]=src[j];
            return;
        }
    }
    const int group=blockIdx.x/16-(Early?16:0), channel=blockIdx.x%16;
    if (channel<8) {
        mosaic_root_compute<Q,false,true,true,true>(
            up,gate,q,ids,routed,0,keys,channel,group);
    } else {
        mosaic_q8_compute<2048,true,1>(shared_up,shared_gate,q,shared,group*8+channel-8);
    }
}

bool mosaic_try_shared_rows(ggml_backend_cuda_context &ctx, ggml_tensor *routed, ggml_tensor *shared,
        ggml_tensor *down, ggml_tensor *sd, bool early) {
    const auto *up=routed->src[1], *gate=routed->src[0];
    const auto *x=up->src[0], *g=gate->src[0], *y=up->src[1], *ids=up->src[2];
    const auto *sx=shared->src[1]->src[0], *sg=shared->src[0]->src[0];
    auto on=[](const char *k){ const char *v=getenv(k); return v && !strcmp(v,"1"); };
    static const bool keep=on("MOSAIC_ROOT_KEEP");
    static const bool check=[] {
        const char *v=getenv("MOSAIC_ROOT_TILE");
        return v && !strcmp(v,"check");
    }();
    const bool extra=x->type==GGML_TYPE_IQ2_XS;
    if (ggml_cuda_info().devices[ctx.device].cc!=GGML_CUDA_CC_AMPERE_GA10X ||
        !ids || ids->type!=GGML_TYPE_I32 || !ggml_is_vector(ids) || ids->ne[0]!=8 || ids->nb[0]!=sizeof(int) ||
        y->type!=GGML_TYPE_F32 || !ggml_is_vector(y) || y->ne[0]!=2048 || !ggml_is_contiguous(y) ||
        y->data!=shared->src[1]->src[1]->data || routed->type!=GGML_TYPE_F32 || shared->type!=GGML_TYPE_F32 ||
        !ggml_is_matrix(routed) || routed->ne[0]!=512 || routed->ne[1]!=8 ||
        !ggml_is_vector(shared) || shared->ne[0]!=512 || ggml_get_glu_op(routed)!=GGML_GLU_OP_SWIGLU ||
        (x->type!=GGML_TYPE_IQ2_XXS && (!extra || !down)) || g->type!=x->type || x->ne[0]!=2048 || x->ne[1]!=512 ||
        x->ne[2]!=256 || x->ne[3]!=1 || !ggml_is_contiguous(x) || !ggml_is_contiguous(g) ||
        sx->type!=GGML_TYPE_Q8_0 || sg->type!=sx->type || sx->ne[0]!=2048 || sx->ne[1]!=512 ||
        !ggml_is_matrix(sx) || !ggml_are_same_shape(sx,sg) ||
        !sx->buffer || !sg->buffer ||
        ggml_backend_buffer_get_type(sx->buffer)!=ggml_backend_cuda_buffer_type(ctx.device) ||
        ggml_backend_buffer_get_type(sg->buffer)!=ggml_backend_cuda_buffer_type(ctx.device) ||
        ((uintptr_t(x->data)|uintptr_t(g->data))&15)) return false;

    const unsigned ku=mosaic_key(x->data), kg=mosaic_key(g->data);
    const auto a=mosaic_host[ku], b=mosaic_host[kg];
    if (a.origin!=x->data || b.origin!=g->data || !a.map || !b.map || a.map==b.map ||
        !a.rolling || !b.rolling || !a.priority || !b.priority || a.verify || b.verify ||
        a.stride!=(extra?303104:270336) || b.stride!=a.stride) return false;
    unsigned kd=0;
    mosaic_entry d{};
    if (down) {
        auto *dw=down->src[0], *sw=sd->src[0];
        if (down->src[1]!=routed || sd->src[1]!=shared || down->src[2]!=ids ||
            !dw || !sw || !dw->buffer || !sw->buffer || (uintptr_t(dw->data)&15) ||
            dw->type!=(extra?GGML_TYPE_IQ2_S:GGML_TYPE_IQ2_XS) || sw->type!=GGML_TYPE_Q8_0 ||
            dw->ne[0]!=512 || dw->ne[1]!=2048 || dw->ne[2]!=256 || dw->ne[3]!=1 ||
            sw->ne[0]!=512 || sw->ne[1]!=2048 || !ggml_is_matrix(sw) ||
            !ggml_is_contiguous(dw) || !ggml_is_contiguous(sw) ||
            ggml_backend_buffer_get_type(sw->buffer)!=ggml_backend_cuda_buffer_type(ctx.device) ||
            down->type!=GGML_TYPE_F32 || sd->type!=GGML_TYPE_F32 ||
            !ggml_is_contiguous(down) || !ggml_is_contiguous(sd) ||
            !ggml_is_matrix(down) || !ggml_is_vector(sd) ||
            down->ne[0]!=2048 || down->ne[1]!=8 || sd->ne[0]!=2048) return false;
        kd=mosaic_key(dw->data);
        d=mosaic_host[kd];
        if (d.origin!=dw->data || !d.map || d.map==a.map || d.map==b.map || !d.rolling ||
            !d.priority || d.verify || d.bypass || d.stride!=(extra?335872:303104)) return false;
    }
    const auto stream=ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),down?144:64);
    const auto *idx=(const int *)ids->data;
    if (down) mosaic_prepare_joint<<<67,32,0,stream>>>(a,b,d,idx,keep,(const float *)y->data,q.get());
    else mosaic_prepare_root<<<66,32,0,stream>>>(a,b,idx,2,keep,(const float *)y->data,q.get());
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if(check) tmp.alloc(4096+512+(down?16384+2048:0));
    float *dst=(float *)routed->data, *sh=(float *)shared->data;
    auto launch=[&](auto type,auto preload) {
        constexpr bool pre=decltype(preload)::value;
        constexpr ggml_type up_type=decltype(type)::value;
        constexpr ggml_type down_type=up_type==GGML_TYPE_IQ2_XXS?GGML_TYPE_IQ2_XS:GGML_TYPE_IQ2_S;
        float *r=check?tmp.get():dst, *s=check?tmp.get()+4096:sh;
        mosaic_shared_rows<up_type,pre><<<pre?1280:1024,128,0,stream>>>(
            x->data,g->data,sx->data,sg->data,q.get(),idx,ku|(kg<<8)|(kd<<16),r,s);
        if (down) {
            mosaic_pack_down<<<144,32,0,stream>>>(r,s,q.get());
            mosaic_down_rows<down_type,pre><<<1280,128,0,stream>>>(down->src[0]->data,sd->src[0]->data,
                q.get(),idx,kd,check?tmp.get()+4608:(float *)down->data,check?tmp.get()+20992:(float *)sd->data);
        }
    };
    auto dispatch=[&](auto type) {
        if (early) launch(type,std::true_type{});
        else launch(type,std::false_type{});
    };
    if (extra) dispatch(std::integral_constant<ggml_type,GGML_TYPE_IQ2_XS>{});
    else dispatch(std::integral_constant<ggml_type,GGML_TYPE_IQ2_XXS>{});
    CUDA_CHECK(cudaGetLastError());
    if(check) {
        // Re-run the original calls only in diagnostic mode. Both dispatches
        // perform their native MMVQ bit checks, including the cache row check.
        ggml_cuda_mm_fusion_args_host ref{};
        ref.glu_op=GGML_GLU_OP_SWIGLU;
        ref.glu_limit=ggml_get_op_params_f32(routed,3);
        ref.gate=g;
        ggml_cuda_mul_mat_vec_q(ctx,x,y,ids,routed,&ref);
        ref.gate=sg;
        ggml_cuda_mul_mat_vec_q(ctx,sx,shared->src[1]->src[1],nullptr,shared,&ref);
        if (down) {
            ggml_cuda_mul_mat_vec_q(ctx,down->src[0],routed,ids,down,nullptr);
            ggml_cuda_mul_mat_vec_q(ctx,sd->src[0],shared,nullptr,sd,nullptr);
        }
        ggml_cuda_pool_alloc<unsigned> errors(ctx.pool(),2);
        CUDA_CHECK(cudaMemsetAsync(errors.get(),0,2*sizeof(unsigned),stream));
        mosaic_check_bits<<<16,256,0,stream>>>(tmp.get(),dst,4096,errors.get());
        mosaic_check_bits<<<2,256,0,stream>>>(tmp.get()+4096,sh,512,errors.get()+1);
        if (down) {
            mosaic_check_bits<<<64,256,0,stream>>>(tmp.get()+4608,(const float *)down->data,16384,errors.get());
            mosaic_check_bits<<<8,256,0,stream>>>(tmp.get()+20992,(const float *)sd->data,2048,errors.get()+1);
        }
        unsigned bad[2];
        CUDA_CHECK(cudaMemcpyAsync(bad,errors.get(),sizeof(bad),cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        fprintf(stderr,"MSC shared check %s %u %u\n",x->name,bad[0],bad[1]);
        GGML_ASSERT(!bad[0] && !bad[1]);
        if(down) fprintf(stderr,"MSC joint check %s 16384 2048 OK\n",down->src[0]->name);
    } else {
        static const bool reported=[] { fprintf(stderr,"MSC shared rows enabled\n"); return true; }();
        (void)reported;
        if (down) {
            static bool logged[2]={};
            if(!logged[extra]) fprintf(stderr,"MSC joint enabled type=%d early=%d\n",int(x->type),int(early));
            logged[extra]=true;
        }
    }
    return true;
}
