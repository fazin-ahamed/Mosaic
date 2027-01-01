    static const int mc=[](){const char *v=getenv("MOSAIC_MULTICAST");return v?atoi(v):0;}();
    const bool down_mc=src0->type==GGML_TYPE_IQ2_XS && ne00==512 && ne01==2048 && !fusion_local.gate;
    const bool up_mc=src0->type==GGML_TYPE_IQ2_XXS && ne00==2048 && ne01==512 &&
        (!fusion_local.gate || fusion_local.glu_op==GGML_GLU_OP_SWIGLU);
    // Stage complete, deduplicated experts on the projection stream. In particular
    // a one-token repair must retain the stock one-column reduction.
    static const bool root_cache=[](){const char *v=getenv("MOSAIC_ROOT_CACHE");return v && !strcmp(v,"1");}();
    static const int root_tile=[](){
        const char *v=getenv("MOSAIC_ROOT_TILE");
        if(!v || !strcmp(v,"0"))return 0;
        GGML_ASSERT(!strcmp(v,"1") || !strcmp(v,"check"));
        return !strcmp(v,"check")?2:1;
    }();
    const bool root_shape=root_tile && mc==4 && root_cache && ids && ne1==8 && ne2==1 && ne02==256 &&
       ne03==1 && ne3==1 && ne12==1 && ne13==1 && (ne11==1 || ne11==8) &&
       !fusion_local.shared_up && !fusion_local.x_bias && !fusion_local.gate_bias &&
       !fusion_local.x_scale && !fusion_local.gate_scale &&
       ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && s02==4096;
    static const bool batch_load=[](){
        const char *v=getenv("MOSAIC_ROOT_BATCH_LOAD");
        return v && !strcmp(v,"1");
    }();
    // Layers 24..31 have a different pair of quantizers. Only extend the
    // single-row, batched fill path. The verifier still uses its own layouts.
    static const bool extended=getenv("MOSAIC_RING_EXTRA")!=nullptr;
    const bool extra_down=extended && root_shape && batch_load && !fusion_local.gate &&
        src0->type==GGML_TYPE_IQ2_S && ne00==512 && ne01==2048;
    const bool extra_up=extended && root_shape && batch_load &&
        src0->type==GGML_TYPE_IQ2_XS && ne00==2048 && ne01==512 &&
        (!fusion_local.gate || fusion_local.glu_op==GGML_GLU_OP_SWIGLU);
    bool root_fill=false;
    bool prepared=false;
    unsigned root_keys=0;
    if(mc==4 && root_cache && ne2==1 && ids && ne1==8 && ne02==256 && ne3==1 && ne03==1 &&
       (up_mc || down_mc || extra_up || extra_down) && !fusion_local.shared_up && ggml_is_contiguous(src0) &&
       !(uintptr_t(src0->data)%16) && !(uintptr_t(fusion_local.gate)%16) &&
       ids_stride>=8 && ids_stride<=0x1fffffff &&
       !strcmp(ggml_backend_buffer_name(src0->buffer),"MosaicMapped0")){
        mosaic_entry entries[2]={};
        int count=0;
        for(const void *ptr:{(const void*)src0->data,(const void*)fusion_local.gate}){
            if(!ptr)continue;
            const auto &e=mosaic_host[mosaic_key(ptr)];
            if(e.origin==ptr && e.rolling && e.priority && !e.verify &&
               (!count || entries[0].map!=e.map))entries[count++]=e;
        }
        if(count){
            static const bool keep_root=[](){const char *v=getenv("MOSAIC_ROOT_KEEP");return v && !strcmp(v,"1");}();
            if(defer_q8 && root_shape){
                prepared=true;
                mosaic_prepare_root<<<count+ne10*ne11/32,32,0,stream>>>(entries[0],entries[1],ids_d,count,keep_root,
                    (const float *)src1->data,(block_q8_1 *)src1_q8_1.get());
            } else {
                mosaic_plan<<<count,32,0,stream>>>(entries[0],ids_d,int(ids_stride),int(ne2)*8,entries[1],nullptr,keep_root);
            }
            CUDA_CHECK(cudaGetLastError());
            static const bool overlap=[](){const char *v=getenv("MOSAIC_ROOT_OVERLAP");return v && !strcmp(v,"1");}();
            root_fill=overlap && root_shape && count==1+int(fusion_local.gate!=nullptr) &&
                      entries[0].stride==(extra_down?335872:(down_mc || extra_up)?303104:270336) &&
                      (count==1 || entries[1].stride==entries[0].stride);
            if(root_fill) {
                root_keys=mosaic_key(entries[0].origin);
                if(count==2)root_keys|=mosaic_key(entries[1].origin)<<8;
            } else {
                mosaic_stage_packet<<<dim3(16,8*ne2,count),256,0,stream>>>(entries[0],ids_d,int(ids_stride),entries[1]);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    if(defer_q8 && (!prepared || root_tile==2)){
        const size_t bytes=ne10*ne11/32*sizeof(block_q8_1);
        ggml_cuda_pool_alloc<char> ref(ctx.pool());
        quantize_row_q8_1_cuda(src1->data,src1->type,prepared ? ref.alloc(bytes) : src1_q8_1.get(),
            ne10,src1->nb[1]/ts_src1,src1->nb[2]/ts_src1,src1->nb[3]/ts_src1,ne10_padded,ne11,ne12,ne13,stream);
        if(prepared){
            std::vector<char> expected(bytes),actual(bytes);
            CUDA_CHECK(cudaMemcpyAsync(expected.data(),ref.get(),bytes,cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaMemcpyAsync(actual.data(),src1_q8_1.get(),bytes,cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            GGML_ASSERT(actual==expected);
            fprintf(stderr,"MSC prepare check %s %zu bytes equal\n",src0->name,bytes);
        }
    }
    // ROOT_TILE
    // Width one uses a different stock reduction. Preserve it, including on cache hits.
    if(mc && ids && ne1==8 && ne2>=2 && ne2<=4 && ne02==256 && ne03==1 && ne3==1 &&
       (ne11==1 || ne11==8) && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
       !fusion_local.shared_up && !fusion_local.x_bias && !fusion_local.gate_bias &&
       !fusion_local.x_scale && !fusion_local.gate_scale && (up_mc || down_mc) &&
       (mc==2 || !strcmp(ggml_backend_buffer_name(src0->buffer),"MosaicMapped0"))) {
        static thread_local bool seen[2][5]={};
        if(!seen[down_mc][ne2]){
            fprintf(stderr,"MSC multicast %s width=%d buffer=%s gate=%d\n",down_mc?"down":"up",int(ne2),ggml_backend_buffer_name(src0->buffer),int(fusion_local.gate!=nullptr));
            seen[down_mc][ne2]=true;
        }
        // Resolve both collision chains once per launch, outside the weight tiles.
        const unsigned uk=mosaic_key(src0->data),gk=fusion_local.gate?mosaic_key(fusion_local.gate):0;
        const unsigned keys=uk|(gk<<8);
        int warps=int(ne2);
        #define MSC_CALL(D,G,T,R) ggml_cuda_kernel_launch(msc_multicast<D,G,T,false,R>,lp,src0->data,(const block_q8_1*)src1_q8_1.get(),ids_d,dst_d,fusion_local,int(s02),int(s12),int(s2),int(s11),int(s1),int(ids_stride),int(ne11),plan,keys)
        const bool stage=(mc==4 || mc==5) && !(uintptr_t(src0->data)%16) && !(uintptr_t(fusion_local.gate)%16);
        static const bool triples=getenv("MOSAIC_TRIPLES")!=nullptr;
        #define MSC_RUN(D,G) do { if(stage && triples && plan && ne2==3) MSC_CALL(D,G,true,true); else if(stage) MSC_CALL(D,G,true,false); else MSC_CALL(D,G,false,false); } while(0)
        static const bool split=getenv("MOSAIC_CPU_SLOT")!=nullptr;
        const mosaic_map *plan=nullptr;
#ifdef MSC_HOST_PAIR
        const auto &u_entry=mosaic_host[uk];
        const auto &g_entry=mosaic_host[gk];
        if(stage && ne2>1 && up_mc && fusion_local.gate && ne11==1 && ne12==ne2 && s11==64 &&
           s1==512 && s2==4096 && s02==4096 && ids_stride>=8 && ids_stride<=0x1fffffff &&
           !(uintptr_t(src1_q8_1.get())%16) &&
           (!pair_state.host || pair_state.owner==stream) && (mc==5 || pair_state.budget.active()) &&
           u_entry.host && g_entry.host && u_entry.origin==src0->data && g_entry.origin==fusion_local.gate){
            mosaic_pair_packet(ctx,stream,u_entry,g_entry,ids_d,int(ids_stride),
                               (const block_q8_1*)src1_q8_1.get(),dst_d,int(ne2),fusion_local,keys);
        }else
#endif
        {
            static const bool reuse=getenv("MOSAIC_TILE_REUSE")!=nullptr;
            const int reuse_rows=reuse && stage && !split ? 2 : 1;
            if(stage && !split){
                mosaic_entry entries[2]={};
                int count=0;
                for(const void *ptr:{(const void*)src0->data,(const void*)fusion_local.gate}){
                    if(!ptr)continue;
                    auto e=mosaic_host[ptr==src0->data?uk:gk];
                    if(e.origin!=ptr || !e.rolling || (count && e.map==entries[0].map))continue;
                    entries[count++]=e;
                    if(e.priority || e.capacity>=32)plan=e.map;
                    if(e.priority)warps=down_mc?8:4;
                }
                if(count){
                    // A fused up/gate pair shares route IDs but owns independent cache state.
                    mosaic_plan<<<count,32,0,stream>>>(entries[0],ids_d,int(ids_stride),int(ne2)*8,entries[1],nullptr);
                    CUDA_CHECK(cudaGetLastError());
                    static const bool coalesce=getenv("MOSAIC_COALESCE")!=nullptr;
                    if(coalesce && entries[0].priority && (count==1 || entries[1].priority)){
                        mosaic_stage_packet<<<dim3(16/reuse_rows,8*ne2,count),256,0,stream>>>(
                            entries[0],ids_d,int(ids_stride),entries[1]);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
            }
            // A compact plan lets more route warps share the same IQ2 table.
            const auto lp=ggml_cuda_kernel_launch_params(dim3(ne01/(down_mc?4:2)/reuse_rows,8*ne2/warps),dim3(32,warps),0,stream);
            const bool ahead=stage && plan && !split && mosaic_start_down(src0,ids,stream,false);
            if(down_mc && stage && split){
                cudaStreamCaptureStatus capture;
                CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
                GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
                block_q8_1 v[16];
                int id;
                CUDA_CHECK(cudaMemcpyAsync(&id,ids_d,sizeof(id),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaMemcpyAsync(v,src1_q8_1.get(),sizeof(v),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ggml_cuda_kernel_launch(msc_multicast<true,false,true,true>,lp,src0->data,(const block_q8_1*)src1_q8_1.get(),ids_d,dst_d,fusion_local,int(s02),int(s12),int(s2),int(s11),int(s1),int(ids_stride),int(ne11),plan,keys);
                float result[2048]={};
                GGML_ASSERT(id<256);
                if(id>=0)mosaic_cpu_down(static_cast<const block_iq2_xs*>(src0->data)+id*s02,v,result);
                CUDA_CHECK(cudaMemcpyAsync(dst_d,result,sizeof(result),cudaMemcpyHostToDevice,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                static bool reported=false;
                if(!reported){fprintf(stderr,"MSC CPU slot active\n");reported=true;}
            } else if(down_mc) MSC_RUN(true,false);
            else if(fusion_local.gate) MSC_RUN(false,true);
            else MSC_RUN(false,false);
            if(ahead)mosaic_join_down(stream);
        }
        #undef MSC_RUN
        #undef MSC_CALL
        if(mc==3 || mc==5){
            // Validation only, outside CUDA graph capture. Compare every FP32 bit.
            cudaStreamCaptureStatus capture;
            CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
            GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
            const size_t count=ggml_nelements(dst);
            ggml_cuda_pool_alloc<float> ref(ctx.pool(),count);
            // REFERENCE_CALL
            ggml_cuda_pool_alloc<unsigned> errors(ctx.pool(),2);
            CUDA_CHECK(cudaMemsetAsync(errors.get(),0,2*sizeof(unsigned),stream));
            mosaic_check_bits<<<(count+255)/256,256,0,stream>>>(dst_d,ref.get(),count,errors.get());
            CUDA_CHECK(cudaGetLastError());
            if(mc==5 && stage){
                for(const void *ptr:{(const void*)src0->data,(const void*)fusion_local.gate}){
                    if(!ptr)continue;
                    const auto &e=mosaic_host[ptr==src0->data?uk:gk];
                    if(e.origin!=ptr || !e.rolling)continue;
                    const dim3 grid((e.stride/sizeof(uint4)+255)/256,8*ne2);
                    mosaic_check_rows<<<grid,256,0,stream>>>(e,ids_d,int(ids_stride),errors.get()+1);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            unsigned bad[2];
            CUDA_CHECK(cudaMemcpyAsync(bad,errors.get(),sizeof(bad),cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto &entry=mosaic_host[uk];
            if(entry.origin==src0->data && entry.map){
                mosaic_map state;
                CUDA_CHECK(cudaMemcpy(&state,entry.map,sizeof(state),cudaMemcpyDeviceToHost));
                fprintf(stderr,"MSC slots %s %d %d %d\n",src0->name,state.ready,state.hits,state.lookups);
            }
            fprintf(stderr,"MSC check %s %lld %zu %u\n",down_mc?"down":"up",(long long)ne2,count,bad[0]);
            if(bad[1])fprintf(stderr,"MSC cached expert mismatch %s\n",src0->name);
            GGML_ASSERT(!bad[0] && !bad[1]);
            CUDA_CHECK(cudaMemcpyAsync(dst_d,ref.get(),4*count,cudaMemcpyDeviceToDevice,stream));
        }
        return;
    }
