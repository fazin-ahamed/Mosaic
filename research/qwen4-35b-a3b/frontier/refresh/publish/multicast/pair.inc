#ifdef MSC_HOST_PAIR
extern "C" void mosaic_host_pair(const void *,const void *,const void *,unsigned,float *);

// The first warp chooses a single cold speculative route. Older positions and
// repeated experts stay on GPU, where multicast and future ring hits pay off.
static __global__ void mosaic_pack_pair(mosaic_pair_input *out,const int *ids,int pitch,int n,
        const block_q8_1 *v,const mosaic_map *up,const mosaic_map *gate){
    const int t=threadIdx.x;
    __shared__ int chosen;
    if(t<32){
        const int id=t<n?ids[t/8*pitch+t%8]:-1;
        const unsigned same=__match_any_sync(0xffffffff,id);
        const bool cold=unsigned(id)<256 && !up->slot[id] && !gate->slot[id];
        const unsigned misses=__ballot_sync(0xffffffff,cold && __ffs(same)==t+1);
        const unsigned eligible=__ballot_sync(0xffffffff,cold && t>=8 && __popc(same)==1);
        const int slot=__popc(misses)>=4 && eligible?31-__clz(eligible):-1;
        if(t==0){
            chosen=slot;
            out->slot=slot;
            out->expert=slot<0?-1:ids[slot/8*pitch+slot%8];
            out->pad[0]=out->pad[1]=0;
        }
    }
    __syncthreads();
    if(t<144)out->x[t]=chosen<0?make_uint4(0,0,0,0):
        reinterpret_cast<const uint4 *>(v+(chosen/8)*64)[t];
}

static __global__ void mosaic_finish_pair(const float *p,float *dst,int slot) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    dst[slot*512+i]=p[i]*ggml_cuda_op_silu_single(p[512+i]);
}

static void mosaic_pair_packet(ggml_backend_cuda_context &ctx,cudaStream_t stream,
        const mosaic_entry &up,const mosaic_entry &gate,const int *ids,int pitch,
        const block_q8_1 *v,float *dst,int tokens,ggml_cuda_mm_fusion_args_device f,unsigned keys) {
    static_assert(sizeof(block_q8_1)==36 && sizeof(block_iq2_xxs)==66);
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
    GGML_ASSERT(capture==cudaStreamCaptureStatusNone && tokens>=2 && tokens<=4);
    auto &s=pair_state;
    if(!s.host){
        s.owner=stream;
        CUDA_CHECK(cudaMallocHost(&s.host,sizeof(mosaic_pair_buffer)));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ready,cudaEventDisableTiming));
    }
    ggml_cuda_pool_alloc<mosaic_pair_input> packed(ctx.pool(),1);
    mosaic_pack_pair<<<1,160,0,stream>>>(packed.get(),ids,pitch,8*tokens,v,up.map,gate.map);
    CUDA_CHECK(cudaGetLastError());
    auto *in=&s.host->input;
    CUDA_CHECK(cudaMemcpyAsync(in,packed.get(),sizeof(*in),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaEventRecord(s.ready,stream));
    // Both planners see the same exclusion before reserving any slots.
    mosaic_plan<<<2,32,0,stream>>>(up,ids,pitch,8*tokens,gate,&packed.get()->slot);
    CUDA_CHECK(cudaGetLastError());
    const auto lp=ggml_cuda_kernel_launch_params(dim3(256,2*tokens),dim3(32,4),0,stream);
    ggml_cuda_kernel_launch(msc_multicast<false,true,true>,lp,up.origin,v,ids,dst,f,
        4096,64,4096,64,512,pitch,1,(const mosaic_map*)gate.map,keys);
    // This event also fences the prior reply copy on the same stream.
    CUDA_CHECK(cudaEventSynchronize(s.ready));
    if(in->slot<0){s.budget.observe(false,false,0);return;}
    GGML_ASSERT(in->slot>=8 && in->slot<tokens*8 && unsigned(in->expert)<256);
    const auto start=std::chrono::steady_clock::now();
    mosaic_host_pair(up.host,gate.host,in->x,in->expert,s.host->reply);
    const auto us=std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-start).count();
    const cudaError_t status=cudaStreamQuery(stream);
    if(status!=cudaErrorNotReady)CUDA_CHECK(status);
    s.budget.observe(true,status==cudaSuccess,us);
    ggml_cuda_pool_alloc<float> packet(ctx.pool(),1024);
    CUDA_CHECK(cudaMemcpyAsync(packet.get(),s.host->reply,4096,cudaMemcpyHostToDevice,stream));
    mosaic_finish_pair<<<2,256,0,stream>>>(packet.get(),dst,in->slot);
    CUDA_CHECK(cudaGetLastError());
    if(s.budget.jobs==1)fprintf(stderr,"MSC host pair active, one cold route\n");
}
#endif
