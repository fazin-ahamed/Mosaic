// The runner owns one synchronized sequence. These handles and the pinned
// token must outlive every replay of the captured graph.
static cudaStream_t io_stream;
static cudaEvent_t ready, done;
static int * suggestion;
static cudaHostFn_t issue;
extern "C" void budget_hint(cudaHostFn_t callback);
extern "C" void budget_hint(cudaHostFn_t callback) {
    if (issue) {
        CUDA_CHECK(cudaStreamDestroy(io_stream));
        CUDA_CHECK(cudaEventDestroy(ready));
        CUDA_CHECK(cudaEventDestroy(done));
        CUDA_CHECK(cudaFreeHost(suggestion));
    }
    issue = callback;
    if (!issue) return;
    CUDA_CHECK(cudaMallocHost(&suggestion, sizeof(int)));
    CUDA_CHECK(cudaStreamCreateWithFlags(&io_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
}
// This reduction has no authority over sampling. Both head slices write
// their original full-vocabulary rows, including for non-greedy decoding.
static constexpr int prefix_rows = 32768;
static __global__ void hint_max(const float * logits, int * out) {
    __shared__ float peak[8];
    __shared__ int ids[8];
    const int t=threadIdx.x;
    int id=t;
    float v=logits[t];
    for(int i=t+256;i<prefix_rows;i+=256) if(logits[i]>v) {id=i;v=logits[i];}
    for(int d=16;d;d/=2) {
        float alt=__shfl_xor_sync(0xffffffff,v,d);
        int j=__shfl_xor_sync(0xffffffff,id,d);
        if(alt>v || (alt==v && j<id)) {v=alt;id=j;}
    }
    if(!(t%32)) {peak[t/32]=v;ids[t/32]=id;}
    __syncthreads();
    if(!t) {
        for(int i=1;i<8;++i) if(peak[i]>v || (peak[i]==v && ids[i]<id)) {v=peak[i];id=ids[i];}
        *out=id;
    }
}

static void split_head(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * x, float * out) {
    const int k=2048;
    auto s=ctx.stream();
    ggml_cuda_pool_alloc<block_q8_1> q(ctx.pool(), k/32);
    ggml_cuda_pool_alloc<int> token(ctx.pool(), 1);
    quantize_row_q8_1_cuda(x->data, x->type, q.get(), k,k,0,0,k,1,1,1,s);
    auto * mat=static_cast<const block_q5_K *>(a->data);
    budget_matvec<GGML_TYPE_Q5_K,k><<<prefix_rows,128,0,s>>>(mat,q.get(),out,nullptr);
    hint_max<<<1,256,0,s>>>(out,token.get());
    // Fork after the prefix and join before recycling any pool allocations.
    // The callback only issues OS read-ahead and never calls CUDA.
    CUDA_CHECK(cudaEventRecord(ready,s));
    CUDA_CHECK(cudaStreamWaitEvent(io_stream,ready));
    CUDA_CHECK(cudaMemcpyAsync(suggestion,token.get(),sizeof(int),cudaMemcpyDeviceToHost,io_stream));
    CUDA_CHECK(cudaLaunchHostFunc(io_stream,issue,suggestion));
    CUDA_CHECK(cudaEventRecord(done,io_stream));
    budget_matvec<GGML_TYPE_Q5_K,k><<<248320-prefix_rows,128,0,s>>>(mat+prefix_rows*8,q.get(),out+prefix_rows,nullptr);
    CUDA_CHECK(cudaStreamWaitEvent(s,done));
}
