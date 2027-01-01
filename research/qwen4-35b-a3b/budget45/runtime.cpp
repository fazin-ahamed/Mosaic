// One model, one live sequence. Slot 1 holds a copy-on-write checkpoint for a retry.
#include "llama.h"
#include <ggml-backend.h>
#include <cuda_runtime.h>
#include "expert.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <unistd.h>
#include <sys/mman.h>
#include <vector>
#include <stdexcept>
#include <string>

#ifdef BUDGET45_DENSE
extern "C" void budget_hint(cudaHostFn_t);
extern "C" void prefetch_next(void *);
#endif

#define CHECK(x) do {if (!(x)) throw std::runtime_error(#x); } while (0)
#define GPU(x) do {auto s_=(x); if(s_!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s_));} while (0)
static constexpr size_t budget = 4608ull << 20;
// Largest single shipped projection. Leave room under the 128 MiB pinned
// staging limit for router transfers and model runtime workspace.
static constexpr size_t stage_cap = 98ull << 20;
static constexpr int layers=40, experts=256, top=8, batch=128;
static llama_model *model;
static llama_context *ctx;
static int fd=-1, packed=-1;
static uint64_t expert_reads;
static int64_t offsets[layers][3];
static char *arena, *stage;
static Expert *lookup;
static_assert(batch==128 && top==8);
static Routes *routes;
static bool prompt;
static bool staging_fixed;
static int visited,graph_replays;
static float *last_logits;
#ifdef BUDGET45_SPECULATIVE
static int verify_depth;
static int *device_picks;
bool importing_committed_prefix;
extern "C" int live_spec_init(int depth) {
    if(depth<0 || depth>7 || model) return -1;
    verify_depth=depth;
    return 0;
}
#endif
extern "C" int live_logits(float **out) {
    *out=last_logits;
    return llama_vocab_n_tokens(llama_model_get_vocab(model));
}
extern "C" int live_graph_replays() { return graph_replays; }

static int gu(int l) {return l<24 ? 66 : l<32 ? 74 : 82;}
static int down(int l) {return l<24 ? 74 : l<32 ? 82 : 98;}
static size_t length(int l,int level) {
    return size_t(level==0 ? 0 : level==1 ? 2*gu(l)+down(l) : level==2 ? 330 : 432)*4096;
}
static Expert entry(int l,int level,const char *p) {
    const size_t bytes = (level==1 ? gu(l) : level==2 ? 110 : 144)*4096;
    const int t = level==1 ? (l<24 ? 16 : l<32 ? 17 : 22) : level==2 ? 11 : 12;
    return {p,p+bytes,p+2*bytes,t,level==1 ? (l<24 ? 17 : l<32 ? 22 : 18) : t};
}
static void read_at(int file, char *buf,size_t bytes, int64_t offset) {
    CHECK(offset>=0);
    expert_reads+=bytes;
    while(bytes) {
        ssize_t n = pread(file,buf,bytes,offset);
        if(n<0 && errno==EINTR) continue;
        CHECK(n>0);
        bytes-=n; buf+=n; offset+=n;
    }
}

static void prefill_layer(int l,cudaStream_t stream) {
    // Prefill streams each shipped layer through the front of the same arena.
    GPU(cudaStreamSynchronize(stream));
    size_t g=gu(l)*4096, d=down(l)*4096;
    for(int m=0;m<3;m++) {
        const size_t n=(m==2 ? d:g)*experts;
        CHECK(n<=stage_cap);
        read_at(fd,stage,n,offsets[l][m]);
        GPU(cudaMemcpyAsync(arena+m*g*experts,stage,n,cudaMemcpyHostToDevice,stream));
        if(llama_n_ctx(ctx)>8192)
            CHECK(!posix_fadvise(fd,offsets[l][m],n,POSIX_FADV_DONTNEED));
        GPU(cudaStreamSynchronize(stream));
    }
    Expert table[experts];
    for(int e=0;e<experts;e++){
        table[e]=entry(l,1,arena+g*e);
        table[e].up=arena+g*(experts+e);
        table[e].down=arena+2*g*experts+d*e;
    }
    GPU(cudaMemcpyAsync(lookup+l*experts,table,sizeof(table),cudaMemcpyHostToDevice,stream));
    GPU(cudaStreamSynchronize(stream));
}
#include "policy.h"

static const Expert *prepare(int l,int rows,const int *ids,const float *w,cudaStream_t stream) {
#ifdef BUDGET45_VISION
    // libmtmd may submit several text and image batches during one prefill.
    if(prompt && l==0) visited=0;
#endif
    CHECK(l==visited++ && l<layers && rows<=batch);
    // Block verification writes directly to the pinned route buffer.
    if(budget_trial_active() && !ids) return lookup+l*experts;
    if(cold && !prompt) { CHECK(rows==1); return lookup+l*experts; }
    CHECK(ids && w);
    GPU(cudaMemcpyAsync(routes[l].id,ids,rows*top*sizeof(int),cudaMemcpyDeviceToHost,stream));
    GPU(cudaMemcpyAsync(routes[l].prob,w,rows*top*sizeof(float),cudaMemcpyDeviceToHost,stream));
    if(prompt) {
        if(!cold) prefill_layer(l,stream);
        else if(packed<0 || staging_fixed) {
            // The primed layout reserves the arena tail for one layer at a time.
            const size_t start=l ? host_end[l-1] : 0;
            GPU(cudaMemcpyAsync(arena+state[layers-1].end,cold+start,host_end[l]-start,
                                cudaMemcpyHostToDevice,stream));
        }
    }
    else {
        CHECK(rows==1);
        if(admitting) {
            GPU(cudaStreamSynchronize(stream));
            apply(l,stream);
        }
    }
    return lookup+l*experts;
}
static float *forward(int *tokens,int n) {
    visited=0;
    CHECK(n>=1 && n<=batch && llama_decode(ctx,llama_batch_get_one(tokens,n))==0);
    llama_synchronize(ctx);
    CHECK(visited==layers || (cold && !prompt && visited==0));
    if(!visited) graph_replays++;
    if(cold && !prompt) collect();
    return last_logits=llama_get_logits_ith(ctx,-1);
}
static int winner(const float *z) {
    const int n=llama_vocab_n_tokens(llama_model_get_vocab(model));
    // Reduce eight logits at a time, then find the first matching ID.
    // Keep the original first-ID tie break, including for the scalar tail.
    __m256 best=_mm256_set1_ps(z[0]);
    int i=0;
    for(;i+8<=n;i+=8) best=_mm256_max_ps(_mm256_loadu_ps(z+i),best);
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,best);
    float value=*std::max_element(lanes,lanes+8);
    for(;i<n;i++) value=std::max(value,z[i]);
    CHECK(std::isfinite(value));
    const auto v=_mm256_set1_ps(value);
    for(i=0;i+8<=n;i+=8) {
        int mask=_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(z+i),v,_CMP_EQ_OQ));
        if(mask) return i+__builtin_ctz(mask);
    }
    return std::find(z+i,z+n,value)-z;
}
static llama_sampler *dry;
static constexpr int history_size=512;
static int history[history_size],history_count;
extern "C" void live_sampling(float strength) {
    llama_sampler_free(dry);
    dry=nullptr;
    history_count=0;
    if(strength>0)
        dry=llama_sampler_init_dry(llama_model_get_vocab(model),strength,2.f,4,history_size,nullptr,0);
}
static int choose(float *z,int token) {
    if(!dry) return winner(z);
    llama_sampler_accept(dry,token);
    history[history_count++%history_size]=token;
    // DRY can only discount tokens already generated. Score those IDs only.
    // Duplicate entries all start from the same logit, so never compound.
    llama_token_data recent[history_size];
    const int count=std::min(history_count,history_size);
    for(int i=0;i<count;i++) recent[i]={history[i],z[history[i]],0};
    llama_token_data_array a{recent,size_t(count),-1,false};
    llama_sampler_apply(dry,&a);
    for(int i=0;i<count;i++) {
        const auto &c=recent[i];
        if(c.logit==z[c.id]) continue;
        // Do not turn an accurate copied number into a different number.
        const char *piece=llama_vocab_get_text(llama_model_get_vocab(model),c.id);
        if(!piece || !*piece || piece[strspn(piece,"0123456789")]) z[c.id]=c.logit;
    }
    return winner(z);
}
#define END_CATCH catch(const std::exception &e){fprintf(stderr,"budget45: %s\n",e.what()); return -1;}
#ifdef BUDGET45_PALISADE
// Only available in the private build with the matching GGML type registry.
static int value_codec;
extern "C" int live_value_codec(int codec) {
    if(ctx || codec<0 || codec>2) return -1;
    value_codec=codec;
    return 0;
}
#endif
extern "C" int live_open(const char *path,const int64_t *off,int context) try {
    llama_log_set([](ggml_log_level l,const char *m,void*){
        if(l>=GGML_LOG_LEVEL_WARN && l!=GGML_LOG_LEVEL_CONT && !strstr(m,"unused tensor")) fputs(m,stderr);
    },nullptr);
    ggml_backend_load_all();
    budget_register(prepare);
#ifdef BUDGET45_DENSE
    budget_hint(prefetch_next);
#endif
    fd=open(path,O_RDONLY); CHECK(fd>=0);
    memcpy(offsets,off,sizeof(offsets));
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=99; mp.load_mode=LLAMA_LOAD_MODE_NONE;
    model=llama_model_load_from_file(path,mp);
    CHECK(model && llama_model_n_layer(model)==layers);
    auto p=llama_context_default_params();
    p.n_ctx=context; p.n_batch=p.n_ubatch=batch; p.n_seq_max=context>8192 && !shared_archive ? 1 : 2;
    p.kv_unified=true; p.type_k=p.type_v=GGML_TYPE_Q4_0;
#ifdef BUDGET45_PALISADE
    if(value_codec==1) {
        p.type_v=static_cast<ggml_type>(4);
        CHECK(!strcmp(ggml_type_name(p.type_v),"palisade_v4_1") &&
              ggml_blck_size(p.type_v)==256 && ggml_row_size(p.type_v,256)==144);
    } else if(value_codec==2) p.type_v=GGML_TYPE_F16;
#endif
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.n_threads=p.n_threads_batch=2;
#ifdef BUDGET45_SPECULATIVE
    p.n_rs_seq=verify_depth;
#endif
    ctx=llama_init_from_model(model,p); CHECK(ctx);
    CHECK(llama_n_ctx(ctx)==unsigned(context));
#ifdef BUDGET45_SPECULATIVE
    CHECK(llama_n_rs_seq(ctx)==unsigned(verify_depth));
    for(int l=20;l<=36;l+=4) llama_set_embeddings_layer_inp(ctx,l,true);
#endif
    GPU(cudaMalloc(&arena,budget));
    GPU(cudaMalloc(&lookup,layers*experts*sizeof(Expert)));
    GPU(cudaMallocHost(&routes,layers*sizeof(Routes)));
#ifdef BUDGET45_SPECULATIVE
    if (verify_depth) GPU(cudaMallocHost(&device_picks,8*sizeof(int)));
#endif
    GPU(cudaMallocHost(&stage,stage_cap));
    return 0;
} END_CATCH
// Split the shipped experts once for long prefills. Each batch transfers
// the host half layer by layer, without rereading the files or changing math.
static int live_prime_table();
extern "C" int live_prime() try {
    CHECK(!cold && !prompt && packed<0);
    std::vector<int> levels(layers*experts);
    std::vector<double> mass(layers*experts);
    for(int l=0;l<layers;l++) std::fill_n(levels.data()+l*experts,experts/2,1);
    install_mapped(levels.data(),mass.data(),nullptr);
    return live_prime_table();
} END_CATCH
static int live_prime_table() try {
    budget_control(nullptr);
    std::vector<Expert> table(layers*experts);
    const size_t tail=state[layers-1].end;
    for(int l=0;l<layers;l++) {
        const size_t start=l ? host_end[l-1] : 0;
        CHECK(tail+host_end[l]-start<=budget);
        for(int e=0;e<experts;e++) {
            auto a=native_expert(l,e);
            if(!on_gpu(a)) a=entry(l,1,arena+tail+(a.gate-(cold+start)));
            table[l*experts+e]=a;
        }
    }
    GPU(cudaMemcpy(lookup,table.data(),table.size()*sizeof(Expert),cudaMemcpyHostToDevice));
    prompt=true;
    return 0;
} END_CATCH
extern "C" int live_position() {
    return llama_memory_seq_pos_max(llama_get_memory(ctx),0);
}
// Slot 1 owns only the trusted prefix. Each answer runs on a fresh fork in
// slot 0. The unified attention cache shares prefix cells across both slots.
extern "C" int live_fork(int n,int first) try {
    CHECK(shared_archive && !prompt && n>0);
    auto mem=llama_get_memory(ctx);
    if(first) {
        CHECK(packed<0 && live_position()==n-1 && llama_memory_seq_pos_max(mem,1)<0);
        llama_memory_seq_cp(mem,0,1,0,-1);
    } else {
        CHECK(packed>=0 && cold && llama_memory_seq_pos_max(mem,1)==n-1);
        CHECK(llama_memory_seq_rm(mem,0,0,-1));
        llama_memory_seq_cp(mem,1,0,0,-1);
    }
    CHECK(live_position()==n-1 && llama_memory_seq_pos_max(mem,1)==n-1);
    return 0;
} END_CATCH
extern "C" int64_t live_progress(const char *path,const int *tokens,int n,int load) try {
    CHECK((load || (prompt && cold)) && packed<0 && n>0 && n%batch==0);
    size_t bytes;
    if(load) {
        // llama-server encodes a single text span as [-1, 1, length, ..., 0].
        // Accept that envelope only when the caller requests a server slot.
        const bool slot=load==2;
        std::vector<int> saved(size_t(n)+(slot ? 4 : 0));
        size_t count=0;
#ifdef BUDGET45_SPECULATIVE
        importing_committed_prefix=verify_depth>0;
#endif
        bytes=llama_state_seq_load_file(ctx,path,0,saved.data(),saved.size(),&count);
#ifdef BUDGET45_SPECULATIVE
        importing_committed_prefix=false;
#endif
        CHECK(count==saved.size());
        if(slot) CHECK(saved[0]==-1 && saved[1]==1 && saved[2]==n && saved.back()==0);
        CHECK(std::equal(tokens,tokens+n,saved.begin()+(slot ? 3 : 0)));
    } else bytes=llama_state_seq_save_file(ctx,path,0,tokens,n);
    CHECK(bytes>0 && live_position()==n-1);
    return bytes;
} END_CATCH
extern "C" int live_tokenize(const char *s,int n,int *out,int cap) {
    return llama_tokenize(llama_model_get_vocab(model),s,n,out,cap,false,true);
}
extern "C" int live_eog(int token) {
    return llama_vocab_is_eog(llama_model_get_vocab(model),token);
}
extern "C" int live_text(int *ids,int n,char *out,int cap) {
    return llama_detokenize(llama_model_get_vocab(model),ids,n,out,cap,false,true);
}
extern "C" int live_prompt(int *tok,int n,int *ids,float *weights,int reset) try {
    if(cold && !prompt) reuse_prompt();
    if(!prompt && packed>=0) {
        GPU(cudaFreeHost(stage));
        GPU(cudaMallocHost(&stage,stage_cap));
    }
    prompt=true;
    if(reset) llama_memory_clear(llama_get_memory(ctx),true);
    float *z=forward(tok,n);
    for(int l=0;l<layers;l++) {
        memcpy(ids+l*n*top,routes[l].id,n*top*sizeof(int));
        memcpy(weights+l*n*top,routes[l].prob,n*top*sizeof(float));
    }
    return winner(z);
} END_CATCH
extern "C" void live_close() {
#ifdef BUDGET45_SPECULATIVE
    if (device_picks) cudaFreeHost(device_picks);
    device_picks=nullptr;
#endif
    live_sampling(0);
    llama_free(ctx); llama_model_free(model);
#ifdef BUDGET45_DENSE
    budget_hint(nullptr);
#endif
    if(cold) release_bank();
    if(control) { cudaFreeHost(control); cudaFree(device); }
    cudaFree(arena); cudaFree(lookup); cudaFreeHost(routes); if(stage) cudaFreeHost(stage);
    close(fd); if(packed>=0) close(packed);
}

extern "C" int64_t live_install(const char *path,const int *levels,const double *mass,const int64_t *pos) try {
    if(packed>=0) close(packed);
    packed=open(path,O_RDONLY);
    CHECK(packed>=0 && prompt);
    size_t bytes;
    graph_replays=0;
    if(getenv("BUDGET45_RAM") && !strcmp(getenv("BUDGET45_RAM"),"1")) {
        pinned_promotions=llama_n_ctx(ctx)>8192;
        install_mapped(levels,mass,pos);
        step_number=origin=0; admitting=false;
        reads=admissions=moved=0;
        bytes=state[layers-1].end;
    } else bytes=install(levels,mass,pos);
    // Drop the large prefill workspace. Decode stages at most eight admissions.
    GPU(cudaFreeHost(stage));
    GPU(cudaMallocHost(&stage,top*length(39,1)));
    prompt=false;
    return bytes;
} END_CATCH

// D = 1 - sum(softmax(logits)^2). Use the current provisional continuation,
// since the final token's distribution doesn't exist at admission time.
static double uncertainty(const float *z, int n,int best) {
    double total=0,squares=0;
    for(int i=0;i<n;i++){
        double v=std::exp(double(z[i])-z[best]);
        total+=v; squares+=v*v;
    }
    CHECK(std::isfinite(total) && total>=1.);
    return 1.-squares/(total*total);
}
static void checkpoint() {
    auto m=llama_get_memory(ctx);
    CHECK(llama_memory_seq_pos_max(m,1)<0);
    llama_memory_seq_cp(m,0,1,0,-1);
    CHECK(llama_memory_seq_pos_max(m,1)==llama_memory_seq_pos_max(m,0));
}
static void restore() {
    auto m=llama_get_memory(ctx);
    CHECK(llama_memory_seq_rm(m,0,0,-1));
    llama_memory_seq_cp(m,1,0,0,-1);
    CHECK(llama_memory_seq_rm(m,1,0,-1));
}
static void advance_policy() {
    step_number++;
    if(step_number-origin>4096){
        const double decay=std::exp(-(step_number-origin)/128.);
        for(auto &s:state) for(auto &x:s.mass) x*=decay;
        if(independent) for(auto &row:heat) for(auto &x:row) x*=decay*decay;
        origin=step_number;
    }
    factor=std::exp((step_number-origin)/128.);
}
extern "C" int live_step(int token,int verify,int router_only,int *ids,float *weights,unsigned char *lv,double *stats) try {
    CHECK(!prompt && !admitting && (!cold || router_only));
    auto mem=llama_get_memory(ctx);
    const auto pos=llama_memory_seq_pos_max(mem,0);
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    CHECK(pos>=0 && token>=0 && token<vocab);
    advance_policy();
    const uint64_t before=reads, old=admissions, copies=moved, io=expert_reads;
    float *z=nullptr;
    int initial=-1;
    bool retry=false;
    std::vector<float> baseline;
    if(router_only) {
        // Same fixed value as wholemodel/long_quality.py. Each layer gets
        // its own current router weights before the expert kernel launches.
        doubt=.35;
    } else {
        checkpoint();
        z=forward(&token,1);
        initial=winner(z);
        doubt=uncertainty(z,vocab,initial);
        retry=needs_replay();
        if(verify && !retry) baseline.assign(z,z+vocab);
    }
    if(router_only || retry || verify) {
        if(!router_only) restore();
        CHECK(llama_memory_seq_pos_max(mem,0)==pos);
        if(verify) checkpoint();
        admitting=true;
        z=forward(&token,1);
        if(cold){
            for(int l=0;l<layers;l++) apply(l,nullptr);
            publish(verify);
        }
        admitting=false;
        if(!baseline.empty()) CHECK(!memcmp(baseline.data(),z,sizeof(float)*vocab));
    } else {
        CHECK(llama_memory_seq_rm(mem,1,0,-1));
        for(int l=0;l<layers;l++) apply(l,nullptr);
    }
    CHECK(router_only || (admissions>old)==retry);
    CHECK(llama_memory_seq_pos_max(mem,0)==pos+1);
    for(int l=0;l<layers;l++){
        memcpy(ids+l*top,routes[l].id,sizeof(int)*top);
        memcpy(weights+l*top,routes[l].prob,sizeof(float)*top);
    }
    if(verify){
        // Re-run without the admission hook using exactly the committed table.
        std::vector<float> original(z,z+vocab);
        restore();
        z=forward(&token,1);
        CHECK(!memcmp(original.data(),z,sizeof(float)*vocab));
        for(int l=0;l<layers;l++){
            CHECK(!memcmp(ids+l*top,routes[l].id,sizeof(int)*top));
            CHECK(!memcmp(weights+l*top,routes[l].prob,sizeof(float)*top));
        }
    }
    const int output=choose(z,token);
    if(cold){
        CHECK(expert_reads==io);
        if(verify) publish(false);
    }
    memcpy(lv,selected,sizeof(selected));
    stats[0]=doubt; stats[1]=reads-before; stats[2]=admissions-old;
    stats[3]=moved-copies; stats[4]=initial;
    return output;
} END_CATCH
#ifdef BUDGET45_VISION
#include "vision.h"
#endif
#ifdef BUDGET45_SPECULATIVE
#include "speculation.h"
#endif
