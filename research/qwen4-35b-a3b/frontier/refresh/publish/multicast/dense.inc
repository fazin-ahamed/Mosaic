    static const int dense_mode=[](){
        const char *v=getenv("MOSAIC_DENSE");
        if (!v || !strcmp(v,"0")) return 0;
        GGML_ASSERT(!strcmp(v,"1") || !strcmp(v,"check"));
        return !strcmp(v,"check") ? 2 : 1;
    }();
    static const bool q8_rows=[](){const char *v=getenv("MOSAIC_Q8_ROWS");return v && !strcmp(v,"1");}();
    const bool q8_gate=q8_rows && src0->type==GGML_TYPE_Q8_0 && ne00==2048 && ne01==512 &&
        fusion_local.gate && fusion_local.glu_op==GGML_GLU_OP_SWIGLU && ggml_are_same_shape(fusion->gate,src0);
    if (dense_mode && !ids && ne1==1 && ne2==1 && ne3==1 && ne0==ne01 &&
        ne02==1 && ne03==1 && ne10==ne00 && ne11==1 && ne12==1 && ne13==1 &&
        (!fusion_local.gate || q8_gate) && !fusion_local.shared_up && !fusion_local.x_bias && !fusion_local.gate_bias &&
        !fusion_local.x_scale && !fusion_local.gate_scale &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(dst) &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc==GGML_CUDA_CC_AMPERE_GA10X) {
        bool used=true;
        #define MSC_DENSE(Q,K,R,W) do { \
            const auto lp=ggml_cuda_kernel_launch_params(dim3(ne01/((128/W)*R)),dim3(128),0,stream); \
            ggml_cuda_kernel_launch(mosaic_dense<Q,K,R>,lp,src0->data,(const block_q8_1*)src1_q8_1.get(),dst_d); \
        } while(0)
        if (src0->type==GGML_TYPE_Q4_K && ne00==256 && ne01==8192)
            MSC_DENSE(GGML_TYPE_Q4_K,256,2,16);
        else if (src0->type==GGML_TYPE_Q4_K && ne00==2048 && ne01==12288)
            MSC_DENSE(GGML_TYPE_Q4_K,2048,1,32);
        else if (src0->type==GGML_TYPE_Q5_K && ne00==2048 && ne01==248320)
            MSC_DENSE(GGML_TYPE_Q5_K,2048,1,32);
        else if (src0->type==GGML_TYPE_Q6_K && ne00==2048 && (ne01==512 || ne01==8192))
            MSC_DENSE(GGML_TYPE_Q6_K,2048,1,32);
        else if (src0->type==GGML_TYPE_Q6_K && ne00==4096 && ne01==2048)
            MSC_DENSE(GGML_TYPE_Q6_K,4096,1,32);
        else if (src0->type==GGML_TYPE_Q8_0 && ne00==512 && ne01==2048)
            MSC_DENSE(GGML_TYPE_Q8_0,512,2,32);
        else if(q8_gate || (q8_rows && src0->type==GGML_TYPE_Q8_0 && ne00==8192 && ne01==260)){
            const auto lp=ggml_cuda_kernel_launch_params(dim3(ne01),dim3(128),0,stream);
            const auto *y=(const block_q8_1*)src1_q8_1.get();
            if(q8_gate){
                ggml_cuda_kernel_launch(mosaic_q8_row<2048,true,1>,lp,src0->data,fusion_local.gate,y,dst_d);
            } else {
                ggml_cuda_kernel_launch(mosaic_q8_row<8192,false,4>,lp,src0->data,fusion_local.gate,y,dst_d);
            }
            static bool shown[2]={};
            if(!shown[q8_gate]){
                fprintf(stderr,"MSC Q8 rows K=%d N=%d gate=%d\n",int(ne00),int(ne01),int(q8_gate));
                shown[q8_gate]=true;
            }
        } else used=false;
        #undef MSC_DENSE
        if (used) {
            CUDA_CHECK(cudaGetLastError());
            if (dense_mode==2) {
                cudaStreamCaptureStatus capture;
                CUDA_CHECK(cudaStreamIsCapturing(stream,&capture));
                GGML_ASSERT(capture==cudaStreamCaptureStatusNone);
                const size_t count=ggml_nelements(dst);
                ggml_cuda_pool_alloc<float> ref(ctx.pool(),count);
                // REFERENCE_CALL
                ggml_cuda_pool_alloc<unsigned> errors(ctx.pool(),1);
                CUDA_CHECK(cudaMemsetAsync(errors.get(),0,sizeof(unsigned),stream));
                mosaic_check_bits<<<(count+255)/256,256,0,stream>>>(dst_d,ref.get(),count,errors.get());
                CUDA_CHECK(cudaGetLastError());
                unsigned bad;
                CUDA_CHECK(cudaMemcpyAsync(&bad,errors.get(),sizeof(bad),cudaMemcpyDeviceToHost,stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                fprintf(stderr,"MSC dense check %s %d %d %zu %u\n",src0->name,int(src0->type),int(ne00),count,bad);
                GGML_ASSERT(!bad);
            }
            return;
        }
    }
