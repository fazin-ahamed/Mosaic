// Shape-specific one-token projections on sm_86. The original MMVQ uses four
// warps per group, but only the first two (up) or first half warp (down) have
// nonzero partials. Combine the same partials before the same XOR reduction.
template<ggml_type Q, bool Down>
static __device__ __forceinline__ float mosaic_root_dot(
        const void *weights, const block_q8_1 *y, int row, int lane) {
    const int block = row*(Down ? 2 : 8) + lane/8;
    const int qs = 2*(lane%8);
    y += lane/8*8;
    if constexpr (Q==GGML_TYPE_IQ2_XXS)
        return cached_dot_iq2_xxs_q8_1(weights,y,block,qs);
    if constexpr (Q==GGML_TYPE_IQ2_XS)
        return cached_dot_iq2_xs_q8_1(weights,y,block,qs);
    if constexpr (Q==GGML_TYPE_IQ3_XXS)
        return cached_dot_iq3_xxs_q8_1(weights,y,block,qs);
    return cached_dot_iq2_s_q8_1(weights,y,block,qs);
}

// A missing weight stripe is read once into registers, then delivered to both
// the current tile and the persistent cache. A duplicate may read the original,
// but only its first occurrence writes. No CTA consumes another CTA's writes.
template<int Bytes>
static __device__ __forceinline__ const void *mosaic_root_stripe(
        const void *src,unsigned key,int id,int tile,uint4 *scratch,bool first) {
    constexpr int width=Bytes/16;
    const auto &e=mosaic_table[key];
    const int slot=e.map->slot[id];
    const int offset=tile*width;
    auto *cached=slot ? reinterpret_cast<uint4 *>(e.rows+(slot-1)*e.stride)+offset : nullptr;
    if(cached && !e.map->counts[id])return cached;
    const auto *host=reinterpret_cast<const uint4 *>((const char *)src+id*e.stride)+offset;
    for(int j=threadIdx.x;j<width;j+=128) {
        const auto value=host[j];
        scratch[j]=value;
        if(cached && first)cached[j]=value;
    }
    return scratch;
}

// Issue independent reads for the entire stripe (including the gate) before
// writing either cache. The planner provides a signed location per leader.
// A repeated channel always reads the immutable source and never publishes.
template<int Bytes, bool Gate>
static __device__ __forceinline__ void mosaic_root_fetch(
        const void *&x, const void *&gate, unsigned keys, int channel, int id,
        int tile, uint4 *scratch, bool first) {
    constexpr int width=Bytes/16, parts=(width+127)/128, n=Gate?2:1;
    const void *src[n];
    src[0]=x;
    if constexpr (Gate) src[1]=gate;
    uint4 *dst[n];
    int loc[n];
    uint4 values[n][parts];
    const int offset=tile*width;
    #pragma unroll
    for(int i=0;i<n;i++){
        const auto &e=mosaic_table[(keys>>(8*i))&255];
        loc[i]=first ? e.map->location[channel] : 0;
        dst[i]=loc[i] ? reinterpret_cast<uint4 *>(e.rows+(abs(loc[i])-1)*e.stride)+offset : nullptr;
        if(loc[i]<=0){
            const auto *host=reinterpret_cast<const uint4 *>((const char *)src[i]+id*e.stride)+offset;
            #pragma unroll
            for(int j=0;j<parts;j++){
                const int k=threadIdx.x+128*j;
                if(k<width) values[i][j]=host[k];
            }
        }
    }
    bool copied=false;
    #pragma unroll
    for(int i=0;i<n;i++){
        if(loc[i]>0){src[i]=dst[i];continue;}
        copied=true;
        src[i]=scratch+i*width;
        #pragma unroll
        for(int j=0;j<parts;j++){
            const int k=threadIdx.x+128*j;
            if(k<width){
                scratch[i*width+k]=values[i][j];
                if(loc[i]<0)dst[i][k]=values[i][j];
            }
        }
    }
    if(copied)__syncthreads();
    x=src[0];
    if constexpr (Gate) gate=src[1];
}

template<ggml_type Q, bool Down, bool Gate, bool Fill=false, bool BatchLoad=false>
static __device__ __forceinline__ void mosaic_root_compute(const void *src, const void *gate, const block_q8_1 *y,
                                        const int *ids, float *out, int y_stride, unsigned keys, int channel, int tile) {
    constexpr int width=Down?16:32;
    constexpr int rows=Down?2048:512;
    constexpr size_t stride=4096*ggml_cuda_type_traits<Q>::bs;
    static_assert(ggml_cuda_type_traits<Q>::qi==16 && get_vdr_mmvq(Q)==2);
    const int lane=threadIdx.x%width;
    const int row=2*((tile*128+threadIdx.x)/width);
    ggml_cuda_pdl_sync();
    const int id=ids[channel];
    out+=channel*rows+row;
    if(id<0){
        if(lane<2)out[lane]=0;
        return;
    }
    if constexpr (Q==GGML_TYPE_IQ2_XXS) stage_iq2_xxs();
    if constexpr (Q==GGML_TYPE_IQ2_XS) stage_iq2_xs();
    if constexpr (Q==GGML_TYPE_IQ2_S) stage_iq2_s();
    if constexpr (Q==GGML_TYPE_IQ3_XXS) stage_iq3_xxs();
    const void *x;
    if constexpr (Fill) {
        constexpr int bytes=stride/(Down?128:64);
        static_assert(bytes%16==0);
        __shared__ uint4 scratch[(Gate?2:1)*bytes/16];
        bool first=true;
        for(int i=0;i<channel;i++)first=first && ids[i]!=id;
        if constexpr (BatchLoad) {
            x=src;
            mosaic_root_fetch<bytes,Gate>(x,gate,keys,channel,id,tile,scratch,first);
        } else {
            x=mosaic_root_stripe<bytes>(src,keys&255,id,tile,scratch,first);
            if constexpr (Gate)
                gate=mosaic_root_stripe<bytes>(gate,keys>>8,id,tile,scratch+bytes/16,first);
            __syncthreads();
        }
    } else {
        x=mosaic_expert(src,id,stride);
        if constexpr (Gate) gate=mosaic_expert(gate,id,stride);
    }
    const int local=Fill ? row%(Down?16:8) : row;
    y+=channel*y_stride;
    float a[2],b[2];
    #pragma unroll
    for(int i=0;i<2;i++){
        a[i]=mosaic_root_dot<Q,Down>(x,y,local+i,lane);
        if constexpr (Gate) b[i]=mosaic_root_dot<Q,Down>(gate,y,local+i,lane);
        if constexpr (!Down) {
            // Prevent a compiler contraction across the two original warps.
            a[i]=__fadd_rn(a[i],mosaic_root_dot<Q,Down>(x,y,local+i,lane+32));
            if constexpr (Gate) b[i]=__fadd_rn(b[i],mosaic_root_dot<Q,Down>(gate,y,local+i,lane+32));
        }
    }
    ggml_cuda_pdl_lc();
    #pragma unroll
    for(int i=0;i<2;i++){
        float v=warp_reduce_sum<width>(a[i]);
        if constexpr (Gate) v*=ggml_cuda_op_silu_single(warp_reduce_sum<width>(b[i]));
        if(lane==i)out[i]=v;
    }
}

template<ggml_type Q, bool Down, bool Gate, bool Fill=false, bool BatchLoad=false>
static __global__ void mosaic_root_tile(const void *src, const void *gate, const block_q8_1 *y,
                                        const int *ids, float *out, int y_stride, unsigned keys) {
    const int channel=Fill ? blockIdx.x : blockIdx.y;
    const int tile=Fill ? blockIdx.y : blockIdx.x;
    mosaic_root_compute<Q,Down,Gate,Fill,BatchLoad>(src,gate,y,ids,out,y_stride,keys,channel,tile);
}
