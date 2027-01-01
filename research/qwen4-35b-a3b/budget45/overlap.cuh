// Qwen4 decode and trial FFN. Trial slots keep their original output order
// even when we schedule mapped reads before resident projections.
static bool overlap_supported(const ggml_tensor * op) {
    constexpr int k[] = {2048,2048,2048,2048,2048,512};
    const int m[] = {int(op->ne[1]),256,1,512,512,2048};
    for (int i=0; i<6; ++i) {
        const auto * t = op->src[i];
        if (!t || t->type != (i<3 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0) ||
            !ggml_is_contiguous(t) || !ggml_is_matrix(t) ||
            t->ne[0] != k[i] || t->ne[1] != m[i]) return false;
    }
    return op->type==GGML_TYPE_F32 && ggml_is_matrix(op) && op->ne[0]==2048 && op->ne[1]<=8;
}

// Keep the 256-thread, float2 accumulation order of the original F32 router.
// Eight extra blocks per input quantize one activation for all nine experts.
template<int Rows>
static __global__ void ff_inputs(const float * x, const float * router, const float * shared,
                                 float * logits, block_q8_1 * q) {
    x+=blockIdx.y*2048;
    logits+=blockIdx.y*257;
    q+=blockIdx.y*64;
    const int row=blockIdx.x, t=threadIdx.x;
    if (row>=257) {
        const int i=(row-257)*256+t;
        const float v=x[i], peak=warp_reduce_max<32>(fabsf(v)), scale=peak/127.f;
        const int8_t value=peak==0 ? 0 : roundf(v/scale);
        const int sum=warp_reduce_sum<32,true>(int(value));
        q[i/32].qs[i%32]=value;
        if (i%32==0) q[i/32].ds=make_half2(scale,scale*sum);
        return;
    }
    const auto * a=reinterpret_cast<const float2 *>(row==256 ? shared : router+2048*row);
    const auto * v=reinterpret_cast<const float2 *>(x);
    float dot[Rows]={};
#pragma unroll
    for (int i=t;i<1024;i+=256) {
        const float2 pair=a[i];
#pragma unroll
        for(int r=0;r<Rows;r++) {
            ggml_cuda_mad(dot[r],pair.x,v[1024*r+i].x);
            ggml_cuda_mad(dot[r],pair.y,v[1024*r+i].y);
        }
    }
    __shared__ float partial[Rows][32];
#pragma unroll
    for(int r=0;r<Rows;r++) {
        const float sum=block_reduce<block_reduce_method::SUM,256>(dot[r],partial[r]);
        if (t==0) logits[257*r+row]=row==256 ? 1.f/(1.f+expf(-sum)) : sum;
    }
}

static __global__ void ff_select(const float * logits, int * ids, float * weights,
                                 Control * ctl, int layer, Expert * table, Trial info={}) {
    __shared__ float buf[32];
    logits+=blockIdx.x*257;
    ids+=blockIdx.x*8;
    weights+=blockIdx.x*8;
    const float v=logits[threadIdx.x];
    const float peak=block_reduce<block_reduce_method::MAX,256>(v,buf);
    const float p=expf(v-peak);
    __syncthreads();
    const float total=block_reduce<block_reduce_method::SUM,256>(p,buf);
    budget_order_value(p*(1.f/total),ids,weights);
    if (info.routes && threadIdx.x<8) {
        const int lane=threadIdx.x, j=blockIdx.x*8+lane;
        info.routes[layer].id[j]=ids[lane];
        info.routes[layer].prob[j]=weights[lane];
        // Record a cold-first permutation without editing the actual route.
        const bool cold=uintptr_t(table[ids[lane]].gate)-uintptr_t(info.host)<info.bytes;
        const unsigned mask=__ballot_sync(0xff,cold);
        const int before=__popc(mask & ((1u<<lane)-1));
        const int rank=cold ? before : __popc(mask)+lane-before;
        ids[8*gridDim.x+rank]=j;
    }
    // Only warp zero writes the top eight, and it owns the complete decision.
    if (ctl && threadIdx.x<32) {
        __syncwarp();
        decide_warp(ctl,layer,ids,weights,table);
#ifdef BUDGET45_STATIONARY
        // Reorder work only. Arithmetic and output indexing use the original
        // slot, including the ordered reduction in ff_finish.
        __syncwarp();
        const int j=threadIdx.x;
        const bool miss=j<8 && ctl->result[layer].exchanged[j]>=0;
        const unsigned mask=__ballot_sync(0xffffffff,miss);
        if (j<8) {
            int before=__popc(mask & ((1u<<j)-1));
            ids[8+(miss ? before : __popc(mask)+j-before)]=j;
        }
#endif
    }
}

#ifdef BUDGET45_STATIONARY
// Each CTA owns exactly 8 of the 512 gate/up rows and 1/64 of down.
// Exchange the three matching stripes directly into the victim's final
// addresses. A CTA only needs its own gate/up stripe before computing.
static __device__ __forceinline__ void ff_exchange_stripe(Control * ctl, int layer,
                                                        int slot, int tile, int victim) {
    const auto & src=ctl->bank[layer][ctl->result[layer].id[slot]].weights;
    const auto & dst=ctl->bank[layer][victim].weights;
    const int gu=(dst.up-dst.gate)/(64*16);
    const int down=ctl->stride[layer]/(64*16)-2*gu;
    if (down<gu || src.gu_type!=dst.gu_type || src.down_type!=dst.down_type) __trap();
    const int t=threadIdx.y*32+threadIdx.x;
    auto * a=(uint4 *)src.gate+tile*gu;
    auto * b=(uint4 *)src.up+tile*gu;
    auto * c=(uint4 *)src.down+tile*down;
    auto * x=(uint4 *)dst.gate+tile*gu;
    auto * y=(uint4 *)dst.up+tile*gu;
    auto * z=(uint4 *)dst.down+tile*down;
    // Issue independent PCIe reads together. The shipped IQ formats have
    // a wider down stripe. No word belongs to two CTAs.
    for (int i=t;i<down;i+=256) {
        uint4 next=c[i], old=z[i];
        if (i<gu) {
            uint4 g=a[i], u=b[i], old_g=x[i], old_u=y[i];
            x[i]=g; y[i]=u;
            a[i]=old_g; b[i]=old_u;
        }
        z[i]=next; c[i]=old;
    }
    __syncthreads();
}
#endif

// Stage a cold slot in 64 independent stripes. Each CTA consumes only its
// own gate/up rows. Down uses all stripes after the stream dependency.
static __device__ void ff_trial_stripe(Trial t, Expert &e, char *buf, int slot, int tile, int layer) {
    if (uintptr_t(e.gate)-uintptr_t(t.host) >= t.bytes) return;
    const int g=(e.up-e.gate)/(64*16), d=(layer<24 ? 74 : layer<32 ? 82 : 98)*4;
    char *base=buf+slot*(2*g+d)*64*16;
    const int j=threadIdx.y*32+threadIdx.x;
    auto *a=(const uint4 *)e.gate, *b=(const uint4 *)e.up, *c=(const uint4 *)e.down;
    auto *out=(uint4 *)base;
    // All native stripes contain 264..392 vectors. Issue the short tails
    // alongside the first 256 reads instead of waiting another PCIe trip.
    const int gi=tile*g+j, di=tile*d+j;
    const uint4 gate=a[gi], up=b[gi], down=c[di];
    uint4 gt,ut,dt;
    if (j+256<g) { gt=a[gi+256]; ut=b[gi+256]; }
    if (j+256<d) dt=c[di+256];
    asm volatile("" ::: "memory");
    out[gi]=gate;
    out[64*g+gi]=up;
    out[128*g+di]=down;
    if (j+256<g) { out[gi+256]=gt; out[64*g+gi+256]=ut; }
    if (j+256<d) out[128*g+di+256]=dt;
    __syncthreads();
    e.gate=base; e.up=base+g*64*16; e.down=base+g*128*16;
}

template<int Rows=1>
static __global__ void ff_stage(Control * ctl, int layer, const void * gate, const void * up,
                               const block_q8_1 * x, float * h, const Expert * table, const int * ids,
                               Trial tinfo={}, char *buf=nullptr, Expert *slots=nullptr) {
    const int bid=blockIdx.x;
#ifdef BUDGET45_STATIONARY
    if (bid<512) {
        // Mix small groups of PCIe stripes with resident work. Keep the
        // original slot and row for all arithmetic and ordered reduction.
        const int count=gridDim.y, linear=int(blockIdx.y)*512+bid;
        const int packet=8;
        const int job=buf ? (linear/packet)%(8*count) : linear/64;
        const int tile=buf ? (linear/(8*count*packet))*packet+linear%packet : bid%64;
        const int slot=ctl ? ids[8+bid/64] :
            buf ? ids[8*count+(job%count)*8+job/count] : job;
        const int victim=ctl ? ctl->result[layer].exchanged[slot] : -1;
        if (victim>=0) ff_exchange_stripe(ctl,layer,slot,bid%64,victim);
        if (buf) {
            Expert e=table[ids[slot]];
            // One owner per mapped expert. Keep the second ballot separate
            // so the four-row path still uses a single mask.
#ifdef BUDGET45_WIDE
            unsigned long long peers=0;
            if (uintptr_t(e.gate)-uintptr_t(tinfo.host)<tinfo.bytes) {
                const int j=threadIdx.x;
                peers=__ballot_sync(0xffffffff,j<8*count && ids[j]==ids[slot]);
                if(count>4) peers|=static_cast<unsigned long long>(
                    __ballot_sync(0xffffffff,j+32<8*count && ids[j+32]==ids[slot]))<<32;
                if (__ffsll(peers)-1!=slot) return;
                peers&=peers-1;
            }
#else
            unsigned peers=0;
            if (count<=4 && uintptr_t(e.gate)-uintptr_t(tinfo.host)<tinfo.bytes) {
                const int j=threadIdx.x;
                peers=__ballot_sync(0xffffffff,j<8*count && ids[j]==ids[slot]);
                if (__ffs(peers)-1!=slot) return;
                peers&=peers-1;
            }
#endif
            ff_trial_stripe(tinfo,e,buf,slot,tile,layer);
            int dest=slot;
            for (;;) {
                if (tile==0 && !threadIdx.x && !threadIdx.y) slots[dest]=e;
                budget_gu_row<true>(&e,nullptr,x,h,dest,tile*8+threadIdx.y);
                if (!peers) break;
                __syncthreads();
                dest=__ffsll(peers)-1;
                peers&=peers-1;
            }
        } else budget_gu_row<true>(table,ids,x,h,slot,(bid%64)*8+threadIdx.y);
        return;
    }
    const int half=threadIdx.y/4, row=(bid-512)*2+half+(Rows==4 ? blockIdx.y*128 : 0);
#else
    if (bid<64) {
        if (ctl) exchange_tiles(ctl,layer,64);
        return;
    }
    if (bid>=320) {
        const int slot=(bid-320)/64;
        if (!ctl || ctl->result[layer].exchanged[slot]<0)
            budget_gu_row<true>(table,ids,x,h,slot,((bid-320)%64)*8+threadIdx.y);
        return;
    }
    const int half=threadIdx.y/4, row=(bid-64)*2+half;
#endif
    // Routed intermediates come first for all tokens, then one shared row per token.
    x+=(Rows==4 ? 0 : blockIdx.y*64);
    h+=gridDim.y*4096+(Rows==4 ? 0 : blockIdx.y*512);
    const int lane=threadIdx.x, warp=threadIdx.y%4, t=warp*32+lane;
    // Reuse shared-expert weights across all four inputs. Each input
    // retains its own quantization, accumulation and nonlinearity.
    float g[Rows]={}, u[Rows]={};
#pragma unroll
    for (int i=t/4; i<64; i+=32) {
#pragma unroll
        for(int r=0;r<Rows;r++) {
            g[r]+=vec_dot_q8_0_q8_1(gate,x+64*r+i,row*64+i,2*(t%4));
            u[r]+=vec_dot_q8_0_q8_1(up,x+64*r+i,row*64+i,2*(t%4));
        }
    }
    __shared__ float gs[Rows][2][3][32], us[Rows][2][3][32];
#pragma unroll
    for(int r=0;r<Rows;r++) if (warp) {
        gs[r][half][warp-1][lane]=g[r];
        us[r][half][warp-1][lane]=u[r];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for(int r=0;r<Rows;r++) {
#pragma unroll
        for (int w=0; w<3; ++w) {
            g[r]=__fadd_rn(g[r],gs[r][half][w][lane]);
            u[r]=__fadd_rn(u[r],us[r][half][w][lane]);
        }
        g[r]=warp_reduce_sum<32,true>(g[r]);
        u[r]=warp_reduce_sum<32,true>(u[r]);
        if (!lane) h[512*r+row]=(g[r]/(1.f+expf(-g[r])))*u[r];
    }
}

static __global__ void ff_cold_gu(Control * ctl, int layer, const Expert * table, const int * ids,
                                  const block_q8_1 * x, float * h) {
    if (ctl->result[layer].exchanged[blockIdx.y]>=0)
        budget_gu_row<true>(table,ids,x,h,blockIdx.y,blockIdx.x*8+threadIdx.y);
}

// The two old ggml nodes multiply the shared result by a sigmoid, then add
// it to the ordered sum. Do not contract the final multiply and add.
template<int Rows=1>
static __global__ void ff_finish(const void * down, const block_q8_1 * x,
                                 const float * slots, const float * scale, float * out) {
    x+=blockIdx.y*16;
    slots+=blockIdx.y*8*2048;
    out+=blockIdx.y*2048;
    scale+=blockIdx.y*257;
    const int t=threadIdx.x, lane=t%32, part=t/64;
    const int row=blockIdx.x*2+part, i=(t%64)/4;
    float sum[Rows];
    __shared__ float hi[Rows][2][32];
#pragma unroll
    for(int r=0;r<Rows;r++) {
        sum[r]=vec_dot_q8_0_q8_1(down,x+16*r+i,row*16+i,2*(t%4));
        if (t&32) hi[r][part][lane]=sum[r];
    }
    __syncthreads();
    if (t&32) return;
#pragma unroll
    for(int r=0;r<Rows;r++) {
        sum[r]=__fadd_rn(sum[r],hi[r][part][lane]);
        sum[r]=warp_reduce_sum<32,true>(__fadd_rn(sum[r],0.f));
        if (!lane) {
            float routed=0;
#pragma unroll
            for (int j=0; j<8; ++j) routed+=slots[2048*(8*r+j)+row];
            out[2048*r+row]=__fadd_rn(routed,__fmul_rn(sum[r],scale[257*r]));
        }
    }
}

static void overlap_forward(ggml_backend_cuda_context & ctx, ggml_tensor * op) {
    auto s=ctx.stream();
    const int layer=op->op_params[GGML_INTERNAL_OP_PARAMS];
    const int n=op->ne[1];
    GGML_ASSERT(n==1 || (budget_trial_active() && !controller));
    ggml_cuda_pool_alloc<float> logits(ctx.pool(),257*n), weights(ctx.pool(),8*n);
#ifdef BUDGET45_STATIONARY
    ggml_cuda_pool_alloc<int> ids(ctx.pool(),16*n);
#else
    ggml_cuda_pool_alloc<int> ids(ctx.pool(),8);
#endif
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(),9*16*n);
    ggml_cuda_pool_alloc<float> h(ctx.pool(),9*512*n), down(ctx.pool(),8*2048*n);
    if(n==4) ff_inputs<4><<<257+8*4,256,0,s>>>((const float *)op->src[0]->data,(const float *)op->src[1]->data,
                              (const float *)op->src[2]->data,logits.get(),q.get());
    else ff_inputs<1><<<dim3(265,n),256,0,s>>>((const float *)op->src[0]->data,(const float *)op->src[1]->data,
                              (const float *)op->src[2]->data,logits.get(),q.get());
    GGML_ASSERT(prepare_experts);
    // Mapped replay only needs a pointer to this layer's persistent lookup.
    // Prefill and host-managed execution must wait for the ordered IDs.
    auto * table=budget_can_capture() ? prepare_experts(layer,n,nullptr,nullptr,s) : nullptr;
    ff_select<<<n,256,0,s>>>(logits.get(),ids.get(),weights.get(),controller,layer,const_cast<Expert *>(table),trial);
    if (!table) table=prepare_experts(layer,n,ids.get(),weights.get(),s);
    ggml_cuda_pool_alloc<Expert> slots(ctx.pool());
    ggml_cuda_pool_alloc<char> buf(ctx.pool());
#ifdef BUDGET45_STATIONARY
    if (n>1) {
        slots.alloc(n*8);
        buf.alloc(n*8*1073152);
    }
    if(n==4) ff_stage<4><<<dim3(576,4),dim3(32,8),0,s>>>(controller,layer,op->src[3]->data,op->src[4]->data,q.get(),h.get(),table,ids.get(),trial,buf.get(),slots.get());
    else ff_stage<1><<<dim3(768,n),dim3(32,8),0,s>>>(controller,layer,op->src[3]->data,op->src[4]->data,q.get(),h.get(),table,ids.get(),trial,buf.get(),slots.get());
#else
    ff_stage<<<832,dim3(32,8),0,s>>>(controller,layer,op->src[3]->data,op->src[4]->data,q.get(),h.get(),table,ids.get());
    if (controller) ff_cold_gu<<<dim3(64,8),dim3(32,8),0,s>>>(controller,layer,table,ids.get(),q.get(),h.get());
#endif
    quantize_row_q8_1_cuda(h.get(),GGML_TYPE_F32,q.get(),512,512,0,0,512,9*n,1,1,s);
    budget_down<true,true><<<dim3(128,8*n),dim3(32,8),0,s>>>(slots.get()?slots.get():table,slots.get()?nullptr:ids.get(),q.get(),weights.get(),down.get());
    if(n==4) ff_finish<4><<<1024,128,0,s>>>(op->src[5]->data,q.get()+128*n,down.get(),logits.get()+256,(float *)op->data);
    else ff_finish<1><<<dim3(1024,n),128,0,s>>>(op->src[5]->data,q.get()+128*n,down.get(),logits.get()+256,(float *)op->data);
}
