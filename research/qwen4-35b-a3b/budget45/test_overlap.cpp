// Differential checks for the private ggml CUDA graph. No model files required.
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>
#include <cuda_runtime.h>
#include "expert.h"
#ifdef TEST_NATIVE_SWAP
#include "native_swap.h"
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static Expert * lookup;
#ifdef TEST_TRIAL
extern "C" void budget_pick(ggml_backend_t, const ggml_tensor *, int *);
#endif
static Decision reference;
static const Expert * prepare(int l,int rows,const int * ids,const float * prob,cudaStream_t s) {
#ifdef TEST_TRIAL
    if (budget_trial_active()) {
        assert(!ids && !prob && rows>=2 && rows<=8 && (l==0 || l==24 || l==32));
        return lookup;
    }
#endif
    assert(l==0 && rows==1);
    if (ids) {
        assert(cudaMemcpyAsync(reference.id,ids,32,cudaMemcpyDeviceToHost,s)==cudaSuccess);
        assert(cudaMemcpyAsync(reference.prob,prob,32,cudaMemcpyDeviceToHost,s)==cudaSuccess);
    }
    return lookup;
}

static std::mt19937 gen(902);
static std::vector<float> values(size_t n,float scale) {
    std::normal_distribution<float> normal;
    std::vector<float> v(n);
    for (float & t:v) t=scale*normal(gen);
    return v;
}

static void initialize(ggml_tensor * w,float scale) {
    auto a=values(ggml_nelements(w),scale);
    if (w->type==GGML_TYPE_F32) {
        ggml_backend_tensor_set(w,a.data(),0,ggml_nbytes(w));
    } else {
        std::vector<char> b(ggml_nbytes(w));
        assert(ggml_quantize_chunk(w->type,a.data(),b.data(),0,w->ne[1],w->ne[0],nullptr)==b.size());
        ggml_backend_tensor_set(w,b.data(),0,b.size());
    }
}

int main() {
    budget_register(prepare);
    auto be=ggml_backend_cuda_init(0);
#ifdef TEST_NATIVE_SWAP
    {
        constexpr int sizes[]={843776,942080,1073152};
        constexpr int bytes=sizes[0]+sizes[1]+sizes[2];
        char *host=nullptr,*device=nullptr;
        NativeSwap *scratch=nullptr, jobs[3];
        assert(cudaHostAlloc(&host,bytes,cudaHostAllocMapped)==cudaSuccess);
        assert(cudaMalloc(&device,bytes)==cudaSuccess);
        assert(cudaMalloc(&scratch,sizeof(jobs))==cudaSuccess);
        std::vector<char> a(bytes),b(bytes),out(bytes);
        for(int i=0;i<bytes;i++) { a[i]=char((i*7+i/257)%251); b[i]=char((i*11+i/199)%239); }
        memcpy(host,a.data(),bytes);
        assert(cudaMemcpy(device,b.data(),bytes,cudaMemcpyHostToDevice)==cudaSuccess);
        for(int j=0,off=0;j<3;off+=sizes[j++]) jobs[j]={host+off,device+off,size_t(sizes[j])};
        for(int pass=0;pass<2;pass++) {
            assert(native_swap(scratch,jobs,3)==cudaSuccess);
            assert(cudaMemcpy(out.data(),device,bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
            assert(out==a && !memcmp(host,b.data(),bytes));
            a.swap(b);
        }
        cudaFreeHost(host); cudaFree(device); cudaFree(scratch);
        puts("All three native expert sizes exchanged and returned bitwise");
    }
#endif
    auto c=ggml_init({8u<<20,nullptr,true});
    auto make=[&](int k,int n=1,ggml_type t=GGML_TYPE_F32){return ggml_new_tensor_2d(c,t,k,n);};
    auto graph=[&](ggml_tensor * y){
        auto gf=ggml_new_graph(c);
        ggml_build_forward_expand(gf,y);
        return gf;
    };
    auto run=[&](ggml_cgraph * gf,ggml_tensor * y){
        assert(ggml_backend_graph_compute(be,gf)==GGML_STATUS_SUCCESS);
        std::vector<float> v(ggml_nelements(y));
        ggml_backend_tensor_get(y,v.data(),0,ggml_nbytes(y));
        for (auto t:v) assert(std::isfinite(t));
        return v;
    };
    auto x=make(2048), r=make(2048,256), gate=make(2048);
    auto g=make(2048,512,GGML_TYPE_Q8_0), u=make(2048,512,GGML_TYPE_Q8_0), d=make(512,2048,GGML_TYPE_Q8_0);
    ggml_tensor * a[]={x,ggml_soft_max(c,ggml_mul_mat(c,r,x))};
    auto routed=ggml_custom_4d(c,GGML_TYPE_F32,2048,1,1,1,a,2,nullptr,1,(void *)"budget45_route");
    auto h=ggml_swiglu_split(c,ggml_mul_mat(c,g,x),ggml_mul_mat(c,u,x));
    auto shared=ggml_mul(c,ggml_mul_mat(c,d,h),ggml_sigmoid(c,ggml_mul_mat(c,gate,x)));
    auto old=ggml_add(c,routed,shared);
    ggml_tensor * b[]={x,r,gate,g,u,d};
    auto fused=ggml_custom_4d(c,GGML_TYPE_F32,2048,1,1,1,b,6,nullptr,1,(void *)"budget45_overlap");
    routed->op_params[GGML_INTERNAL_OP_PARAMS]=fused->op_params[GGML_INTERNAL_OP_PARAMS]=0;
    auto orig=graph(old), test=graph(fused);
#ifdef TEST_TRIAL
    ggml_tensor * in[9], * output[9];
    ggml_cgraph * blocks[9];
    for (int n=2;n<=8;n++) {
        b[0]=in[n]=make(2048,n);
        output[n]=ggml_custom_4d(c,GGML_TYPE_F32,2048,n,1,1,b,6,nullptr,1,(void *)"budget45_overlap");
        blocks[n]=graph(output[n]);
    }
#endif

    // Compare the four-input HC op to ggml RMS + gamma and the three-input HC.
    const float eps=1.e-6f;
    auto streams=make(2048,4), gamma=make(2048,4);
    auto lo=make(8192,260,GGML_TYPE_Q8_0), hi=make(256,8192,GGML_TYPE_Q4_K);
    ggml_tensor * inputs[]={ggml_mul(c,ggml_rms_norm(c,streams,eps),gamma),lo,hi,gamma};
    auto hc=ggml_custom_4d(c,GGML_TYPE_F32,2052,1,1,1,inputs,3,nullptr,1,(void *)"budget45_hc");
    inputs[0]=streams;
    auto compact=ggml_custom_4d(c,GGML_TYPE_F32,2052,1,1,1,inputs,4,nullptr,1,(void *)"budget45_hc");
    memcpy(&compact->op_params[GGML_INTERNAL_OP_PARAMS],&eps,sizeof(eps));
    auto baseline=graph(hc), combined=graph(compact);
#ifdef TEST_TRIAL
    auto batch_streams=make(8192,4);
    inputs[0]=batch_streams;
    auto batch_hc=ggml_custom_4d(c,GGML_TYPE_F32,2052,4,1,1,inputs,4,nullptr,1,(void *)"budget45_hc");
    memcpy(&batch_hc->op_params[GGML_INTERNAL_OP_PARAMS],&eps,sizeof(eps));
    auto batch_graph=graph(batch_hc);
    constexpr int keys=32707; // exercise the partial last group
    const auto edges=std::getenv("BUDGET45_EDGES");
    const auto kt=edges && !strcmp(edges,"1") ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    auto iq=make(128,16), ik=make(128,keys,kt), iw=make(4,4), im=make(keys,4,GGML_TYPE_F16);
    auto scores=ggml_lightning_indexer(c,ggml_reshape_3d(c,iq,128,4,4),
                                    ggml_reshape_3d(c,ik,128,1,keys),iw,im);
    auto index_graph=graph(scores);
    auto tied=make(keys,4);
    auto top4=ggml_top_k(c,tied,512);
    auto top1=ggml_top_k(c,ggml_view_1d(c,tied,keys,0),512);
    auto single_graph=graph(top1), multi_graph=graph(top4);
    auto picks=make(512,4,GGML_TYPE_I32), cells=make(4,keys,GGML_TYPE_I32);
    auto extra=make(3,4,GGML_TYPE_I32), logits=make(248320,4);
    ggml_tensor * pool_input[]={picks,make(keys,4),cells,extra};
    auto pool_op=[&](ggml_type type){
        auto y=ggml_custom_4d(c,type,2304,4,1,1,pool_input,4,nullptr,1,(void *)"ggml_internal_top_k_rows");
        y->op_params[GGML_INTERNAL_OP_PARAMS]=4*keys;
        y->op_params[GGML_INTERNAL_OP_PARAMS+1]=1;
        return y;
    };
    auto list=pool_op(GGML_TYPE_I32), mask=pool_op(GGML_TYPE_F16);
    auto list_graph=graph(list), mask_graph=graph(mask);
#endif
    auto buf=ggml_backend_alloc_ctx_tensors(c,be);
    for (auto w:{lo,hi,g,u,d,gate}) initialize(w,0.025f);
    initialize(gamma,1);
    for (int i=0;i<64;++i) {
        initialize(streams,i==0 ? 0.f : std::ldexp(1.f,i%25-12));
        auto y=run(baseline,hc), z=run(combined,compact);
        assert(!memcmp(y.data(),z.data(),ggml_nbytes(hc)));
    }
    puts("64 HC cases matched, including the four injection values");
#ifdef TEST_TRIAL
    Routes dummy{};
    if (kt==GGML_TYPE_Q8_0) {
        std::vector<float> ties(keys*4,1.f);
        for(int i=0;i<4;i++) ties[(i+1)*keys-1]=2.f;
        ggml_backend_tensor_set(tied,ties.data(),0,ggml_nbytes(tied));
        for(auto values:{run(single_graph,top1),run(multi_graph,top4)}) {
            std::vector<int> chosen(values.size());
            memcpy(chosen.data(),values.data(),chosen.size()*sizeof(int));
            for(size_t i=0;i<chosen.size();i+=512) {
                std::sort(chosen.begin()+i,chosen.begin()+i+512);
                for(int j=0;j<511;j++) assert(chosen[i+j]==j);
                assert(chosen[i+511]==keys-1);
            }
        }
        puts("Q8 serial and four-row pool cutoff ties kept the lowest IDs");
    }
    initialize(ik,0.35f);
    for (int i=0;i<16;i++) {
        initialize(batch_streams,i ? std::ldexp(1.f,i-8) : 0.f);
        initialize(iq,1); initialize(iw,1); initialize(im,0.2f);
        auto ref=run(batch_graph,batch_hc), index=run(index_graph,scores);
        budget_trial_capture({&dummy,nullptr,0});
        auto actual=run(batch_graph,batch_hc), selected=run(index_graph,scores);
        budget_trial_capture({});
        assert(!memcmp(ref.data(),actual.data(),ggml_nbytes(batch_hc)));
        assert(!memcmp(index.data(),selected.data(),ggml_nbytes(scores)));
    }
    puts("16 four-row HC and packed index score comparisons matched bitwise");
    for (auto t:{picks,cells,extra}) {
        std::vector<int> idx(ggml_nelements(t));
        for (int &i:idx) i=int(gen()%((t==picks ? keys : 4*keys)+200))-100;
        idx[0]=idx[1]=42; // tied picks
        ggml_backend_tensor_set(t,idx.data(),0,ggml_nbytes(t));
    }
    auto pool_score=values(keys*4,1);
    for (int i=0;i<keys*4;i+=3) pool_score[i]=-INFINITY;
    ggml_backend_tensor_set(pool_input[1],pool_score.data(),0,ggml_nbytes(pool_input[1]));
    auto bytes_of=[&](ggml_cgraph *gf,ggml_tensor *y){
        assert(ggml_backend_graph_compute(be,gf)==GGML_STATUS_SUCCESS);
        std::vector<char> data(ggml_nbytes(y));
        ggml_backend_tensor_get(y,data.data(),0,data.size());
        return data;
    };
    auto rows_ref=bytes_of(list_graph,list), mask_ref=bytes_of(mask_graph,mask);
    budget_trial_capture({&dummy,nullptr,0});
    assert(rows_ref==bytes_of(list_graph,list));
    assert(mask_ref==bytes_of(mask_graph,mask));
    budget_trial_capture({});
    auto z=values(4*248320,1);
    for (int i=0;i<4;i++) z[i*248320+129*i]=z[(i+1)*248320-1]=100;
    ggml_backend_tensor_set(logits,z.data(),0,ggml_nbytes(logits));
    int *winners;
    assert(cudaMallocHost(&winners,4*sizeof(int))==cudaSuccess);
    budget_pick(be,logits,winners);
    ggml_backend_synchronize(be);
    for (int i=0;i<4;i++) assert(winners[i]==129*i);
    cudaFreeHost(winners);
    puts("Stable pool IDs, masks, and full-head first-ID ties matched");
#endif

    // Force every subset of the eight active slots through the real exchange.
    // Only the reference callback needs a table indexed by all 256 experts.
    auto check_format=[&](ggml_type gu,ggml_type down) {
        const size_t bytes=512*ggml_row_size(gu,2048);
        const size_t stride=2*bytes+2048*ggml_row_size(down,512);
        auto packet=[&](char * p){return Expert{p,p+bytes,p+2*bytes,gu,down};};
        Control * device;
        char * active,* victims,* host;
        assert(cudaMalloc(&lookup,256*sizeof(Expert))==cudaSuccess);
        assert(cudaMalloc(&device,sizeof(Control))==cudaSuccess);
        assert(cudaMalloc(&active,8*stride)==cudaSuccess);
        assert(cudaMalloc(&victims,8*stride)==cudaSuccess);
        assert(cudaMallocHost(&host,8*stride)==cudaSuccess);
        if (gu==GGML_TYPE_Q4_K) {
            auto weights=values(8*3*512*2048,0.02f);
            assert(ggml_quantize_chunk(gu,weights.data(),host,0,8*3*512,2048,nullptr)==8*stride);
        } else {
            // The shipped IQ formats have a leading FP16 scale in every block.
            // Vary every selector byte, and use small finite positive scales.
            for (size_t i=0;i<8*stride;++i) host[i]=char(gen());
            for (size_t i=0;i<8*stride;) {
                host[i+1]=0x14;
                i+=ggml_type_size(i%stride<2*bytes ? gu : down);
            }
        }
        assert(cudaMemcpy(active,host,8*stride,cudaMemcpyHostToDevice)==cudaSuccess);
        Expert table[256];
        for (int j=0;j<256;++j) table[j]=packet(active+(j%8)*stride);
#ifdef TEST_TRIAL
        // Real shipped packet sizes, with a mixture of GPU and mapped slots.
        // Q4_K represents a promotion that always stays on the GPU.
        const int layer=gu==GGML_TYPE_IQ2_S ? 32 : gu==GGML_TYPE_IQ2_XS ? 24 : 0;
        Routes * captured;
        assert(cudaMallocHost(&captured,40*sizeof(Routes))==cudaSuccess);
        std::vector<char> original(host,host+8*stride);
        initialize(r,0.025f);
        for (int n=2;n<=8;n++) {
            auto rows=values(n*2048,1);
            ggml_backend_tensor_set(in[n],rows.data(),0,ggml_nbytes(in[n]));
            std::vector<float> expected;
            Routes routes{};
            assert(cudaMemcpy(lookup,table,sizeof(table),cudaMemcpyHostToDevice)==cudaSuccess);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            for (int i=0;i<n;i++) {
                ggml_backend_tensor_set(x,rows.data()+i*2048,0,ggml_nbytes(x));
                auto v=run(orig,old);
                expected.insert(expected.end(),v.begin(),v.end());
                memcpy(routes.id+i*8,reference.id,32);
                memcpy(routes.prob+i*8,reference.prob,32);
            }
            Expert mixed[256];
            for (int i=0;i<256;i++) mixed[i]=gu!=GGML_TYPE_Q4_K && (i%2 || n==8) ?
                packet(host+(i%8)*stride) : table[i];
            assert(cudaMemcpy(lookup,mixed,sizeof(mixed),cudaMemcpyHostToDevice)==cudaSuccess);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            output[n]->op_params[GGML_INTERNAL_OP_PARAMS]=layer;
            budget_trial_capture({captured,host,8*stride});
            auto actual=run(blocks[n],output[n]);
            budget_trial_capture({});
            assert(!memcmp(expected.data(),actual.data(),ggml_nbytes(output[n])));
            assert(!memcmp(captured[layer].id,routes.id,n*32));
            assert(!memcmp(captured[layer].prob,routes.prob,n*32));
            assert(!memcmp(original.data(),host,8*stride));
        }
        cudaFreeHost(captured);
        printf("%s matched serial outputs and routes at widths 2..8\n",ggml_type_name(gu));
#endif
        for (int mask=0;mask<256;++mask) {
            if (!(mask%32)) initialize(r,mask ? 0.025f : 0.f); // exercise tied scores
            initialize(x,1);
            budget_control(nullptr);
            // ggml uses a nonblocking stream. Finish default-stream fixture uploads first.
            assert(cudaMemcpy(lookup,table,sizeof(table),cudaMemcpyHostToDevice)==cudaSuccess);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            auto expected=run(orig,old);
            Control state{};
            state.stride[0]=stride;
            auto bank=state.bank[0];
            for (int i=0;i<8;++i) {
                int id=reference.id[i];
                auto & e=bank[id];
                e.weights=table[id];
                e.gpu=1; e.bytes=stride;
                if (mask & (1<<i)) {
                    auto p=host+i*stride;
                    assert(cudaMemcpy(p,e.weights.gate,stride,cudaMemcpyDeviceToHost)==cudaSuccess);
                    e.weights=packet(p);
                    e.debt=1; e.gpu=0; e.bytes=0;
                }
            }
            for (int j=0,n=0;n<8;++j) {
                if (std::find(reference.id,reference.id+8,j)!=reference.id+8) continue;
                bank[j]={packet(victims+n*stride),0.,double(n),int(stride),1};
                ++n;
            }
            assert(cudaMemset(victims,0x57,8*stride)==cudaSuccess);
            assert(cudaMemcpy(device,&state,sizeof(state),cudaMemcpyHostToDevice)==cudaSuccess);
            assert(cudaDeviceSynchronize()==cudaSuccess);
            budget_control(device);
            auto got=run(test,fused);
            assert(!memcmp(expected.data(),got.data(),ggml_nbytes(old)));
            Decision observed;
            assert(cudaMemcpy(&observed,&device->result[0],sizeof(observed),cudaMemcpyDeviceToHost)==cudaSuccess);
            assert(!memcmp(reference.id,observed.id,sizeof(observed.id)));
            assert(!memcmp(reference.prob,observed.prob,sizeof(observed.prob)));
            for (int j=0;j<8;++j) {
                assert((observed.exchanged[j]>=0)==bool(mask&(1<<j)));
                if (mask&(1<<j)) {
                    assert(std::all_of(host+j*stride,host+(j+1)*stride,[](char t){return t==0x57;}));
                    // Check every installed byte, even when the activation masks a math error.
                    std::vector<char> before(stride),after(stride);
                    auto src=table[reference.id[j]].gate;
                    auto dst=bank[observed.exchanged[j]].weights.gate;
                    assert(cudaMemcpy(before.data(),src,stride,cudaMemcpyDeviceToHost)==cudaSuccess);
                    assert(cudaMemcpy(after.data(),dst,stride,cudaMemcpyDeviceToHost)==cudaSuccess);
                    assert(before==after);
                }
            }
        }
        printf("%s/%s matched all 256 masks, bytes, outputs, IDs and weights\n",ggml_type_name(gu),ggml_type_name(down));
        budget_control(nullptr);
        cudaFreeHost(host);
        cudaFree(active); cudaFree(victims); cudaFree(lookup); cudaFree(device);
    };
    check_format(GGML_TYPE_Q4_K,GGML_TYPE_Q4_K);
    check_format(GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XS);
    check_format(GGML_TYPE_IQ2_XS,GGML_TYPE_IQ2_S);
    check_format(GGML_TYPE_IQ2_S,GGML_TYPE_IQ3_XXS);
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    ggml_backend_free(be);
}
