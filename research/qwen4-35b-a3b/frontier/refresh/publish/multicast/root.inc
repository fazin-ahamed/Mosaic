    // Serial only. Never change the speculative verifier's arithmetic or masks.
    if(root_shape &&
       (up_mc || down_mc ||
        ((src0->type==GGML_TYPE_IQ2_XS || src0->type==GGML_TYPE_IQ2_S) && ne00==2048 && ne01==512 &&
            (!fusion_local.gate || fusion_local.glu_op==GGML_GLU_OP_SWIGLU)) ||
        ((src0->type==GGML_TYPE_IQ2_S || src0->type==GGML_TYPE_IQ3_XXS) && ne00==512 && ne01==2048 && !fusion_local.gate))) {
        const bool down=ne00==512;
        const int tiles=down?128:64;
        const auto grid=root_fill?dim3(8,tiles):dim3(tiles,8);
        const auto lp=ggml_cuda_kernel_launch_params(grid,dim3(128),0,stream);
        #define MSC_ROOT(Q,D,G,F) ggml_cuda_kernel_launch(mosaic_root_tile<Q,D,G,F>,lp,src0->data, fusion_local.gate, (const block_q8_1*)src1_q8_1.get(),ids_d,dst_d,ne11==1?0:int(s11),root_keys)
        #define MSC_UP(Q,F) do { if(fusion_local.gate) MSC_ROOT(Q,false,true,F); else MSC_ROOT(Q,false,false,F); } while(0)
        if(root_fill && batch_load){
            #define MSC_FETCH(Q,D,G) ggml_cuda_kernel_launch(mosaic_root_tile<Q,D,G,true,true>,lp,src0->data, fusion_local.gate, (const block_q8_1*)src1_q8_1.get(),ids_d,dst_d,ne11==1?0:int(s11),root_keys)
            if(extra_down) MSC_FETCH(GGML_TYPE_IQ2_S,true,false);
            else if(extra_up && fusion_local.gate) MSC_FETCH(GGML_TYPE_IQ2_XS,false,true);
            else if(extra_up) MSC_FETCH(GGML_TYPE_IQ2_XS,false,false);
            else if(down) MSC_FETCH(GGML_TYPE_IQ2_XS,true,false);
            else if(fusion_local.gate) MSC_FETCH(GGML_TYPE_IQ2_XXS,false,true);
            else MSC_FETCH(GGML_TYPE_IQ2_XXS,false,false);
            #undef MSC_FETCH
        } else if(down) {
            if(root_fill) MSC_ROOT(GGML_TYPE_IQ2_XS,true,false,true);
            else if(down_mc) MSC_ROOT(GGML_TYPE_IQ2_XS,true,false,false);
            else if(src0->type==GGML_TYPE_IQ2_S) MSC_ROOT(GGML_TYPE_IQ2_S,true,false,false);
            else MSC_ROOT(GGML_TYPE_IQ3_XXS,true,false,false);
        } else if(root_fill) MSC_UP(GGML_TYPE_IQ2_XXS,true);
        else if(up_mc) MSC_UP(GGML_TYPE_IQ2_XXS,false);
        else if(src0->type==GGML_TYPE_IQ2_XS) MSC_UP(GGML_TYPE_IQ2_XS,false);
        else MSC_UP(GGML_TYPE_IQ2_S,false);
        #undef MSC_UP
        #undef MSC_ROOT
        CUDA_CHECK(cudaGetLastError());
        static bool reported[2][GGML_TYPE_COUNT]={};
        if(!reported[down][src0->type]){
            fprintf(stderr,"MSC root tile %s type=%d gate=%d fill=%d batch=%d prepare=%d\n",down?"down":"up",int(src0->type),int(fusion_local.gate!=nullptr),int(root_fill),int(root_fill && batch_load),int(prepared));
            reported[down][src0->type]=true;
        }
        if(root_tile==2){
            cudaStreamCaptureStatus capture;
            CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
            GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
            const size_t count=ggml_nelements(dst);
            ggml_cuda_pool_alloc<float> ref(ctx.pool(),count);
            // REFERENCE_CALL
            ggml_cuda_pool_alloc<unsigned> errors(ctx.pool(),2);
            CUDA_CHECK(cudaMemsetAsync(errors.get(),0,2*sizeof(unsigned),stream));
            mosaic_check_bits<<<(count+255)/256,256,0,stream>>>(dst_d,ref.get(),count,errors.get());
            for(const void *ptr:{(const void*)src0->data,(const void*)fusion_local.gate}){
                if(!ptr)continue;
                const auto &e=mosaic_host[mosaic_key(ptr)];
                if(e.origin!=ptr || !e.rolling)continue;
                const dim3 grid((e.stride/sizeof(uint4)+255)/256,8);
                mosaic_check_rows<<<grid,256,0,stream>>>(e,ids_d,int(ids_stride),errors.get()+1);
            }
            CUDA_CHECK(cudaGetLastError());
            unsigned bad[2];
            CUDA_CHECK(cudaMemcpyAsync(bad,errors.get(),sizeof(bad),cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            fprintf(stderr,"MSC root check %s %zu %u %u\n",src0->name,count,bad[0],bad[1]);
            GGML_ASSERT(!bad[0] && !bad[1]);
        }
        return;
    }
