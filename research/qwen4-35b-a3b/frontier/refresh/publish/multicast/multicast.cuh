// Reserve slots before the projection. A winning warp fills each tile on a miss.
// The next invocation sees the completed rows through stream ordering.
static __forceinline__ __device__ void mosaic_plan_warp(mosaic_entry e,const int *ids,int pitch,int n,mosaic_entry second,const int *omit,bool keep_root){
    if(blockIdx.x)e=second;
    auto *m=e.map;
    // One warp handles up to 32 selections, independent of the number of cached slots.
    const int t=threadIdx.x;
    const int id=t<n?ids[t/8*pitch+t%8]:-1;
    const unsigned same=__match_any_sync(0xffffffff,id);
    // The only host-owned position is a cold singleton. Never reserve its cache slot.
    const bool leader=id>=0 && __ffs(same)==t+1 && (!omit || *omit!=t);
    const int resident=leader?m->slot[id]:0;
    const bool ring=e.priority || e.capacity>=32;
    const unsigned misses=__ballot_sync(0xffffffff,leader && !resident);
    if(ring){
        // Compact unique experts once. Each negative route still owns its zero output.
        const unsigned jobs=__ballot_sync(0xffffffff,t<n && (leader || id<0));
        if(t==0)m->jobs=__popc(jobs);
        if(jobs & (1u<<t)){
            // Queue host reads first. Keep the original route bits for writes and arithmetic.
            const unsigned early=e.priority?misses:0;
            const unsigned prior=(1u<<t)-1;
            const int job=(early & (1u<<t))?__popc(early & prior):
                __popc(early)+__popc((jobs & ~early) & prior);
            m->groups[job]=id<0?1u<<t:same;
        }
    }
    const int pos=ring?m->seen:0;
    int bit=resident-1-pos;
    if(bit<0)bit+=e.capacity;
    const unsigned before=(1u<<t)-1;
    int rank=__popc(misses & before),fills,slot=resident-1;
    const bool wide=e.capacity>64;
    if(wide){
        // Four rotated bitmaps. All requested hits are ineligible for eviction.
        const unsigned now=m->epoch+1;
        const unsigned lifetime=keep_root ? 24u : 4u;
        const bool strong=t<8 || __popc(same)>1;
        unsigned cold[4],warm[4];
        int free_count=0;
        #pragma unroll
        for(int w=0;w<4;w++){
            const int r=32*w+t;
            int p=pos+r;
            if(p>=e.capacity)p-=e.capacity;
            const unsigned live=__reduce_or_sync(0xffffffff,
                resident && bit/32==w ? 1u<<(bit&31) : 0u);
            const bool valid=r<e.capacity && !(live & (1u<<t));
            const bool keep=valid && m->owners[p] && unsigned(m->expires[p]-now)<lifetime;
            cold[w]=__ballot_sync(0xffffffff,valid && !keep);
            warm[w]=__ballot_sync(0xffffffff,keep);
            free_count+=__popc(cold[w]);
        }
        fills=__popc(misses);
        if(e.bypass){
            const unsigned high=misses & __ballot_sync(0xffffffff,strong);
            rank=strong?__popc(high & before):__popc(high)+__popc((misses & ~high) & before);
            fills=min(fills,max(free_count,__popc(high)));
        }
        if(leader && !resident && rank<fills){
            int skip=rank<free_count?rank:rank-free_count;
            #pragma unroll
            for(int w=3;w>=0;w--){
                unsigned mask=rank<free_count?cold[w]:warm[w];
                const int count=__popc(mask);
                if(skip>=0 && skip<count){
                    for(int j=0;j<skip;j++)mask^=1u<<(31-__clz(mask));
                    slot=pos+32*w+31-__clz(mask);
                    if(slot>=e.capacity)slot-=e.capacity;
                }
                skip-=count;
            }
        }
        __syncwarp();
        if(t==0)m->epoch=now;
        if(leader && slot>=0)m->expires[slot]=now+(resident?lifetime:strong?1u:0u);
    }else{
        const unsigned lo=__reduce_or_sync(0xffffffff,resident && bit<32?1u<<bit:0u);
        const unsigned hi=e.capacity>32?__reduce_or_sync(0xffffffff,resident && bit>=32?1u<<(bit-32):0u):0u;
        unsigned long long available=(~0ull>>(64-e.capacity)) & ~(lo | ((unsigned long long)hi<<32));
        fills=min(__popc(misses),__popcll(available));
        int select=rank;
        if(e.priority){
            // Keep likely reuse for one extra packet, but never evict a live route.
            auto prev=m->favor;
            const unsigned now=m->epoch+1;
            if(keep_root && !e.retain && !e.bypass){
                // A hit buys up to 24 subsequent steps. Prefer unprotected
                // victims, then fall back to protected slots, never live rows.
                prev=0;
                #pragma unroll
                for(int w=0;w<2;w++){
                    const int p=t+32*w;
                    const bool warm=p<e.capacity && m->owners[p] && unsigned(m->expires[p]-now)<24;
                    prev|=(unsigned long long)__ballot_sync(0xffffffff,warm)<<(32*w);
                }
            }
            if(e.retain){
                prev=0;
                #pragma unroll
                for(int w=0;w<2;w++){
                    const int p=t+32*w;
                    const int owner=p<e.capacity?m->owners[p]:0;
                    const unsigned until=owner?m->recent[owner-1]:0;
                    const unsigned keep=__ballot_sync(0xffffffff,until && unsigned(until-now)<2);
                    prev|=(unsigned long long)keep<<(32*w);
                }
            }
            const auto protected_bits=pos?(prev>>pos)|(prev<<(e.capacity-pos)):prev;
            const auto cold=available & ~protected_bits;
            const int cold_count=__popcll(cold);
            if(e.bypass || e.retain){
                // Previously bypassed rows can earn admission on a second appearance.
                const unsigned until=e.retain && leader?m->recent[id]:0;
                const bool strong=__popc(same)>1 || (e.retain ? until && unsigned(now+2-until)<=4 : t<8);
                const unsigned high=misses & __ballot_sync(0xffffffff,strong);
                rank=strong?__popc(high & before):__popc(high)+__popc((misses & ~high) & before);
                fills=min(fills,max(cold_count,__popc(high)));
                select=rank;
                if(e.retain){
                    __syncwarp();
                    if(t==0)m->epoch=now;
                    if(leader)m->recent[id]=now+(resident || __popc(same)>1?2:0);
                }
            }
            if(rank<cold_count)available=cold;
            else {available&=protected_bits;select-=cold_count;}
        }
        if(leader && !resident && rank<fills){
            const unsigned top=unsigned(available>>32);
            const bool upper=select<__popc(top);
            unsigned mask=upper?top:unsigned(available);
            int skip=select-(upper?0:__popc(top));
            for(int i=0;i<skip;i++)mask^=1u<<(31-__clz(mask));
            slot=(upper?63:31)-__clz(mask);
            slot+=pos;
            if(slot>=e.capacity)slot-=e.capacity;
        }
        if(keep_root && e.priority && !e.retain && !e.bypass){
            const unsigned now=m->epoch+1;
            __syncwarp();
            if(t==0)m->epoch=now;
            if(leader && slot>=0)m->expires[slot]=now+(resident?24u:1u);
        }
    }
    const bool fill=leader && !resident && rank<fills;
    if(e.priority){
        const bool protect=!wide && leader && slot>=0 && (resident || t<8 || __popc(same)>1);
        const unsigned a=__reduce_or_sync(0xffffffff,protect && slot<32?1u<<slot:0u);
        const unsigned b=__reduce_or_sync(0xffffffff,protect && slot>=32?1u<<(slot-32):0u);
        const int requests=__popc(__ballot_sync(0xffffffff,leader));
        __syncwarp();
        if(t==0){
            m->favor=a|((unsigned long long)b<<32);
            m->demand+=requests;
            m->misses+=__popc(misses);
            m->bypassed+=__popc(misses)-fills;
            m->lookups+=requests;
            m->hits+=requests-__popc(misses);
        }
        // Signed, one-based slot for each first occurrence. Negative fills, zero streams from the source.
        if(leader)m->location[t]=fill?-(slot+1):resident;
    }
    if(t==0)m->ready=1;
    if(!leader)return;
    m->counts[id]=fill;
    if(!fill)return;
    if(ring && rank==fills-1)m->seen=slot;
    const int old=m->owners[slot]-1;
    if(old>=0)m->slot[old]=0;
    if(e.seed){
        if(old>=0)m->pointers[old]=nullptr;
        m->pointers[id]=(const char *)e.rows+slot*e.stride;
    }
    m->owners[slot]=id+1;
    m->slot[id]=slot+1;
}
static __global__ void mosaic_plan(mosaic_entry e,const int *ids,int pitch,int n,mosaic_entry second,const int *omit,bool keep_root=false){
    mosaic_plan_warp(e,ids,pitch,n,second,omit,keep_root);
}
// Stage only admitted misses. Each CTA reads a contiguous stripe and the
// consumer runs on the same stream after every CTA has finished its copy.
static __global__ void mosaic_stage_packet(mosaic_entry e,const int *ids,int pitch,mosaic_entry second){
    if(blockIdx.z)e=second;
    auto *m=e.map;
    if(blockIdx.y>=unsigned(m->jobs))return;
    const int first=__ffs(m->groups[blockIdx.y])-1;
    const int id=ids[first/8*pitch+first%8];
    if(unsigned(id)>=256 || !m->counts[id])return;
    const int slot=m->slot[id];
    if(slot<=0 || slot>e.capacity)return;
    const size_t width=e.stride/sizeof(uint4);
    auto *dst=reinterpret_cast<uint4 *>(e.rows)+(slot-1)*width;
    const auto *src=mosaic_read(e,id);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<width;j+=blockDim.x*gridDim.x)
        dst[j]=src[j];
    if(!blockIdx.x && !threadIdx.x)m->location[first]=slot;
}
static __device__ __forceinline__ uint4 *mosaic_fill(const void *p,int id,size_t stride){
    const auto &e=mosaic_table[mosaic_key(p)];
    if(e.origin!=p || e.stride!=stride || !e.rolling || !e.map->counts[id])return nullptr;
    return (uint4*)(e.rows+(e.map->slot[id]-1)*stride);
}
static __device__ __forceinline__ bool msc_source(const void *&p,int id,size_t stride,int first,
        const mosaic_map *plan,unsigned key,uint4 *&fill,bool &pipeline){
    const auto &e=mosaic_table[key];
    if(plan && e.origin==p && e.stride==stride && e.rolling && e.priority){
        pipeline|=e.pipeline;
        const int loc=e.map->location[first];
        if(loc>0){
            p=e.rows+(loc-1)*stride;
            return true;
        }
        if(!loc && e.ahead){
            if(const auto *row=mosaic_staged(e,id)){p=row;return true;}
        }
        if(loc<0)fill=(uint4*)(e.rows+(-loc-1)*stride);
        p=mosaic_read(e,id);
    }else{
        fill=mosaic_fill(p,id,stride);
        p=fill?(const char*)p+id*stride:mosaic_expert(p,id,stride,true);
    }
    return false;
}
// Diagnostic only. Never read the candidate mirror as its own reference.
static __global__ void mosaic_check_rows(mosaic_entry e,const int *ids,int pitch,unsigned *bad){
    const unsigned id=ids[blockIdx.y/8*pitch+blockIdx.y%8];
    if(id>=256)return;
    const unsigned slot=e.map->slot[id];
    if(!slot)return;
    if(slot>unsigned(e.capacity) || e.map->owners[slot-1]!=int(id+1)){
        atomicExch(bad,1u);
        return;
    }
    const size_t i=blockIdx.x*blockDim.x+threadIdx.x, width=e.stride/sizeof(uint4);
    if(i>=width)return;
    const uint4 a=static_cast<const uint4 *>(e.origin)[id*width+i];
    const uint4 b=reinterpret_cast<const uint4 *>(e.rows)[(slot-1)*width+i];
    if(a.x!=b.x || a.y!=b.y || a.z!=b.z || a.w!=b.w)atomicExch(bad,1u);
}
static __global__ void mosaic_check_bits(const float *a,const float *b,size_t count,unsigned *bad){
    const size_t i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count && __float_as_uint(a[i])!=__float_as_uint(b[i]))atomicAdd(bad,1u);
}
// The sm_86 build only enters here with aligned uint4 tiles and 16-byte expert strides.
static __device__ __forceinline__ void msc_copy16(uint4 *tile,const void *src,int index){
    const unsigned dst=static_cast<unsigned>(__cvta_generic_to_shared(tile));
    const auto *p=static_cast<const uint4 *>(src)+index;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst),"l"(p) : "memory");
}
// One warp owns every occurrence of a routed expert in a verification packet.
// Same row pairs, per-lane accumulation order and reduction widths as MSC.
struct msc_lane { int a,b; float scale; int levels; };

template<bool down>
static __device__ __forceinline__ msc_lane msc_read(const void *ptr, int block, int q) {
    using weight = typename std::conditional<down,block_iq2_xs,block_iq2_xxs>::type;
    const weight &w=static_cast<const weight *>(ptr)[block];
    int levels=0;
    if constexpr (down) levels=w.scales[q/2];
    return {get_int_b2(w.qs,q),get_int_b2(w.qs,q+1),__half2float(w.d),levels};
}

// DOT_HELPERS

// Decode each IQ2 selector once for all matching routes in a short packet.
template<bool down, bool fused, int N>
static __device__ __forceinline__ void msc_group_dot(msc_lane w, const block_q8_1 *const (&v)[N],
        int q, int offset, float (&values)[N]) {
    int sums[N][2]={};
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned sel;
        if constexpr(down){
            unsigned code=(unsigned(j<2?w.a:w.b)>>(16*(j&1)))&65535u;
            sel=cache_iq2_xs()[code&511] | cache_iq2_xs()[512+(code>>9)];
        }else{
            sel=cache_iq2_xxs()[(unsigned(w.a)>>(8*j))&255] |
                cache_iq2_xxs()[256+((unsigned(w.b)>>(7*j))&127)];
        }
        int lo,hi;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(0x002b1908u),"r"(0x00d5e7f8u),"r"(sel));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(0x002b1908u),"r"(0x00d5e7f8u),"r"(sel>>16));
        #pragma unroll
        for(int i=0;i<N;i++){
            int &s=sums[i][down?j/2:0];
            s=ggml_cuda_dp4a(lo,get_int_b4(v[i][offset+q/2].qs,2*j),s);
            s=ggml_cuda_dp4a(hi,get_int_b4(v[i][offset+q/2].qs,2*j+1),s);
        }
    }
    #pragma unroll
    for(int i=0;i<N;i++){
        const int l=sums[i][0],h=sums[i][1];
        int value;
        if constexpr(down)value=(l*(w.levels&15)+h*(w.levels>>4)+(l+h)/2)/4;
        else value=l*int((unsigned(w.b)>>27)|1u)/8;
        const float d=w.scale*__low2float(v[i][offset+q/2].ds);
        float &a=values[i];
        if constexpr(down)a=d*value;
        else if constexpr(fused)a=__fmaf_rn(d,float(value),a);
        else a=__fadd_rn(__fmul_rn(d,float(value)),a);
    }
}


template<bool down, bool gate, bool staged, bool split=false, bool triples=false>
static __global__ void msc_multicast(const void *x, const block_q8_1 *y,
        const int *ids, float *dst, ggml_cuda_mm_fusion_args_device f,
        int sx, int sy, int sd, int cy, int cd, int pitch, int ny, const mosaic_map *plan, unsigned keys) {
    constexpr int depth=down?1:2, span=down?16:32, blocks=down?2:8;
    ggml_cuda_pdl_sync();
    const int first=blockIdx.y*blockDim.y;
    // Only a whole block can leave before the codebook barrier.
    if(plan && first>=plan->jobs)return;
    if constexpr (down) stage_iq2_xs(); else stage_iq2_xxs();
    const int lane=threadIdx.x, job=first+threadIdx.y;
    if(plan && job>=plan->jobs)return;
    unsigned mask=plan?plan->groups[job]:0u;
    const int slot=plan?__ffs(mask)-1:int(blockIdx.y+8*threadIdx.y);
    const int id=ids[(slot/8)*pitch+slot%8];
    constexpr int tiles=down?512:256;
    if(id<0){
        for(int i=blockIdx.x;i<tiles;i+=gridDim.x){
            const int row=down?4*i+2*(lane/16):2*i;
            if(lane%span<2)dst[slot/8*sd+slot%8*cd+row+lane%span]=0.f;
        }
        return;
    }
    if(!plan){
        mask=__ballot_sync(0xffffffffu,lane<8*blockDim.y && ids[lane/8*pitch+lane%8]==id);
        if(__ffs(mask)-1!=slot)return;
    }
    if constexpr(split){
        mask &= ~1u;
        if(!mask)return;
    }
    const int q=(lane%8)*2;
    const void *gate_src=f.gate;
    uint4 *fill=nullptr,*fill_gate=nullptr;
    bool pipeline=false,local=false;
    if constexpr(staged){
        const size_t stride=size_t(sx)*(down?74:66);
        local=msc_source(x,id,stride,slot,plan,keys&127u,fill,pipeline);
        if constexpr(gate)local=msc_source(gate_src,id,stride,slot,plan,keys>>8,fill_gate,pipeline) && local;
    }
    // Adjacent row tiles reuse the codebook, route mask and resolved expert pointers.
    const void *src=x;
    const unsigned routes=mask;
    const int consecutive=tiles/int(gridDim.x);
    #pragma unroll 1
    for(int i=0;i<consecutive;i++){
        const int tile_index=blockIdx.x*consecutive+i;
        const int row=down?4*tile_index+2*(lane/16):2*tile_index;
        mask=routes;
        x=src;
        const void *gx=gate_src;
        int base=id*sx+row*blocks;
        if constexpr(staged){
            static_assert(sizeof(block_iq2_xxs)==66 && sizeof(block_iq2_xs)==74);
            constexpr int vectors=down?37:66;
            __shared__ uint4 tiles_s[down && !split?8:4][(gate?2:1)*vectors];
            uint4 *tile=tiles_s[threadIdx.y];
            const int offset=tile_index*vectors;
            if(local){
                // Both matrices are resident. Decode in place, avoiding a shared-memory round trip.
                base=row*blocks;
            }else{
                if(pipeline){
                    // Queue both projections before waiting. Each lane fills its own cache vectors.
                    #pragma unroll
                    for(int j=lane;j<vectors;j+=32){
                        msc_copy16(tile+j,x,offset+j);
                        if constexpr(gate)msc_copy16(tile+vectors+j,gx,offset+j);
                    }
                    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
                }
                #pragma unroll
                for(int j=lane;j<vectors;j+=32){
                    if(!pipeline){
                        tile[j]=static_cast<const uint4 *>(x)[offset+j];
                        if constexpr(gate)tile[vectors+j]=static_cast<const uint4 *>(gx)[offset+j];
                    }
                    if(fill)fill[offset+j]=tile[j];
                    if constexpr(gate)if(fill_gate)fill_gate[offset+j]=tile[vectors+j];
                }
                __syncwarp();
                x=tile;
                if constexpr(gate) gx=tile+vectors;
                base=down?4*(lane/16):0;
            }
        }
        msc_lane w[2][depth],g[2][depth];
        #pragma unroll
        for(int r=0;r<2;r++){
            #pragma unroll
            for(int k=0;k<depth;k++){
                int index=base+r*blocks+(lane%span)/8+k*4;
                w[r][k]=msc_read<down>(x,index,q);
                if constexpr(gate) g[r][k]=msc_read<down>(gx,index,q);
            }
        }
        if constexpr(staged && !split){
            auto group=[&](auto width){
                constexpr int N=decltype(width)::value;
                const block_q8_1 *v[N];
                int slots[N];
                #pragma unroll
                for(int i=0;i<N;i++){
                    const int s=__ffs(mask)-1;
                    mask&=mask-1;
                    slots[i]=s;
                    v[i]=y+(s/8)*sy+(s%8%ny)*cy+(lane%span/8)*8;
                }
                #pragma unroll
                for(int r=0;r<2;r++){
                    float a[N]={},b[N]={};
                    #pragma unroll
                    for(int k=0;k<depth;k++){
                        msc_group_dot<down,false>(w[r][k],v,q,32*k,a);
                        if constexpr(gate)msc_group_dot<false,true>(g[r][k],v,q,32*k,b);
                    }
                    #pragma unroll
                    for(int i=0;i<N;i++){
                        if constexpr(down)a[i]=warp_reduce_sum<16>(a[i]);
                        else{
                            a[i]=r==0?warp_reduce_sum<32,true>(a[i]):warp_reduce_sum<32>(a[i]);
                            if constexpr(gate)b[i]=r==0?warp_reduce_sum<32,true>(b[i]):warp_reduce_sum<32>(b[i]);
                        }
                        if(lane%span==r){
                            const int s=slots[i];
                            float value=a[i];
                            if constexpr(gate)value*=ggml_cuda_op_silu_single(b[i]);
                            dst[s/8*sd+s%8*cd+row+r]=value;
                        }
                    }
                }
            };
            if constexpr(triples){
                if(plan && __popc(mask)==3)group(std::integral_constant<int,3>{});
            }
            while(plan && (mask & (mask-1)))group(std::integral_constant<int,2>{});
        }
        for(;mask;mask&=mask-1){
            const int s=__ffs(mask)-1;
            const auto *v=y+(s/8)*sy+(s%8%ny)*cy+(lane%span/8)*8;
            float a[2]={},b[2]={};
            #pragma unroll
            for(int r=0;r<2;r++){
                #pragma unroll
                for(int k=0;k<depth;k++){
                    if constexpr(down) a[r]=msc_xs(w[r][k],v,q);
                    else {
                        a[r]=msc_xxs(w[r][k],v+32*k,q,a[r],false);
                        if constexpr(gate) b[r]=msc_xxs(g[r][k],v+32*k,q,b[r]);
                    }
                }
                if constexpr(down) a[r]=warp_reduce_sum<16>(a[r]);
                else {
                    a[r]=r==0?warp_reduce_sum<32,true>(a[r]):warp_reduce_sum<32>(a[r]);
                    if constexpr(gate) b[r]=r==0?warp_reduce_sum<32,true>(b[r]):warp_reduce_sum<32>(b[r]);
                }
            }
            int i=lane%span;
            if(i<2){
                float result=a[i];
                if constexpr(gate) result*=ggml_cuda_op_silu_single(b[i]);
                dst[s/8*sd+s%8*cd+row+i]=result;
            }
        }
        if constexpr(staged)if(!local && i+1<consecutive)__syncwarp();
    }
    ggml_cuda_pdl_lc();
}

static __device__ __forceinline__ void mosaic_pack_block(const float *x,block_q8_1 *out,int block) {
    static_assert(QK8_1==32);
    const int lane=threadIdx.x;
    const float v=x[block*32+lane];
    const float amax=warp_reduce_max<32>(fabsf(v));
    const float d=amax/127.f;
    const int8_t q=amax==0.f ? 0 : roundf(v/d);
    const int sum=warp_reduce_sum<32,true>((int)q);
    out[block].qs[lane]=q;
    if(!lane)out[block].ds=make_half2(d,d*sum);
}

// One warp per block. The first one or two warps reserve expert slots
// while independent warps quantize the input on the same stream. Only
// the next kernel consumes the two outputs, after the whole grid retires.
static __global__ void mosaic_prepare_root(mosaic_entry first,mosaic_entry second,
        const int *ids,int count,bool keep,const float *x,block_q8_1 *out) {
    if(blockIdx.x<count) {
        mosaic_plan_warp(first,ids,8,8,second,nullptr,keep);
        return;
    }
    mosaic_pack_block(x,out,blockIdx.x-count);
}
