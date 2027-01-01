#include <cstdio>

static struct {
    mosaic_ahead *bank;
    mosaic_entry down[24];
    cudaStream_t copy,owner;
    cudaEvent_t start,done;
    bool bound,compact;
} mosaic_pipe{};

static void mosaic_bind_down(ggml_tensor *w,mosaic_entry &e){
    int layer=-1,end=0;
    if(!std::getenv("MOSAIC_DOWN_AHEAD") || !e.seed || !e.priority || !e.rolling ||
       w->type!=GGML_TYPE_IQ2_XS || e.stride!=303104 || w->ne[0]!=512 || w->ne[1]!=2048 ||
       w->ne[3]!=1 || std::sscanf(w->name,"blk.%d.ffn_down_exps.weight%n",&layer,&end)!=1 ||
       !end || w->name[end] || unsigned(layer)>=24)return;
    auto &p=mosaic_pipe;
    if(!p.bank){
        p.compact=*std::getenv("MOSAIC_DOWN_AHEAD")=='2';
        CUDA_CHECK(cudaMalloc(&p.bank,mosaic_bank_bytes(p.compact)));
        CUDA_CHECK(cudaMemset(p.bank,0,sizeof(*p.bank)));
        CUDA_CHECK(cudaStreamCreateWithFlags(&p.copy,cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&p.start,cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&p.done,cudaEventDisableTiming));
        fprintf(stderr,"Mosaic down projection overlap enabled (%zu bytes)\n",mosaic_bank_bytes(p.compact));
    }
    e.ahead=p.bank;
    p.down[layer]=e;
}

static void mosaic_clear_down(){
    auto &p=mosaic_pipe;
    if(!p.bank)return;
    CUDA_CHECK(cudaFree(p.bank));
    CUDA_CHECK(cudaEventDestroy(p.start));
    CUDA_CHECK(cudaEventDestroy(p.done));
    CUDA_CHECK(cudaStreamDestroy(p.copy));
    p={};
}

bool mosaic_start_down(const ggml_tensor *x,const ggml_tensor *ids,cudaStream_t stream,bool prompt){
    auto &p=mosaic_pipe;
    if(!p.bank || !ids)return false;
    auto up=mosaic_host[mosaic_key(x->data)];
    if(up.origin!=x->data || !up.priority || !up.rolling || !up.seed)return false;
    int layer=-1,end=0;
    if(x->type!=GGML_TYPE_IQ2_XXS || x->ne[3]!=1 || up.stride!=270336 ||
       ids->ne[0]!=8 || ids->type!=GGML_TYPE_I32 || ids->nb[0]!=4 ||
       ids->ne[2]!=1 || ids->ne[3]!=1 ||
       (prompt ? ids->ne[1]<128 || ids->ne[1]>1024 : ids->ne[1]<2 || ids->ne[1]>4) ||
       std::sscanf(x->name,"blk.%d.ffn_up_exps.weight%n",&layer,&end)!=1 ||
       !end || x->name[end] || unsigned(layer)>=24 || !p.down[layer].ahead)return false;
    if(!p.bound){p.owner=stream;p.bound=true;}
    GGML_ASSERT(stream==p.owner && "Down overlap requires one ordered stream");
    static bool announced[2]={};
    if(!announced[prompt]){
        fprintf(stderr,"Mosaic scheduling down overlap for %s\n",prompt?"prefill":"verification");
        announced[prompt]=true;
    }
    CUDA_CHECK(cudaEventRecord(p.start,stream));
    CUDA_CHECK(cudaStreamWaitEvent(p.copy,p.start,0));
    const int jobs=prompt?(p.compact?32:256):8*ids->ne[1];
    mosaic_copy_down<<<dim3(prompt && !p.compact?1:4,jobs),prompt?64:128,0,p.copy>>>(
        p.down[layer],up.map,prompt?nullptr:static_cast<const int *>(ids->data),int(ids->nb[1]/4),p.compact);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(p.done,p.copy));
    return true;
}

void mosaic_join_down(cudaStream_t stream){
    CUDA_CHECK(cudaStreamWaitEvent(stream,mosaic_pipe.done,0));
}
