// Single-stream, greedy verification. No host policy or physical expert
// exchange may see a speculative row until the prefix is committed.
static int pending, kept, first_pos;
static int trial_tokens[8], predictions[8];
static int pick_mode, pick_rows;
// live_fork keeps sequence 1 as a read-only alias of sequence 0's prefix.
// All prompt and generation batches still query sequence 0 alone.
bool budget_archive_fork() { return shared_archive && verify_depth>0; }
static uint64_t trial_mapped;
static bool fixed_native;
static int retile_interval, next_retile;
#ifdef BUDGET45_NATIVE_SWAP
#include "native_swap.h"
#endif

// Only committed IDs feed this counter. Permute equal-sized native packets
// within a layer, including all gate/up/down bytes. The old GPU packet must
// reach RAM before its scratch is reused. No model math or routing changes.
extern "C" void live_retile(int interval) { retile_interval=interval; }
static void retile_native(const int *initial=nullptr) {
    const size_t end=state[layers-1].end;
#ifdef BUDGET45_NATIVE_SWAP
    std::vector<NativeSwap> jobs;
#else
    size_t cursor=end;
#endif
    for(int l=0;l<layers;l++) {
        const size_t bytes=length(l,1);
        int order[experts],count=0;
        auto &bank=control->bank[l];
        for(int e=0;e<experts;e++) {
            order[e]=e;
            count+=on_gpu(bank[e].weights);
        }
        auto score=[&](int e) {return initial ? double(initial[l*experts+e]) : heat[l][e];};
        std::nth_element(order,order+count,order+experts,[&](int a,int b){
            return score(a)==score(b) ? a<b : score(a)>score(b);
        });
        int victim=count;
        for(int i=0;i<count;i++) {
            auto &src=bank[order[i]].weights;
            if(on_gpu(src)) continue;
            while(victim<experts && !on_gpu(bank[order[victim]].weights)) victim++;
            CHECK(victim<experts && end+bytes<=budget);
            auto &dst=bank[order[victim++]].weights;
            auto *ram=const_cast<char *>(src.gate), *gpu=const_cast<char *>(dst.gate);
#ifdef BUDGET45_NATIVE_SWAP
            jobs.push_back({ram,gpu,bytes});
#else
            if(cursor+bytes>budget) cursor=end;
            GPU(cudaMemcpyAsync(arena+cursor,gpu,bytes,cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpyAsync(gpu,ram,bytes,cudaMemcpyHostToDevice));
            GPU(cudaMemcpyAsync(ram,arena+cursor,bytes,cudaMemcpyDeviceToHost));
            cursor+=bytes;
#endif
            std::swap(src,dst);
            swap_bytes+=bytes;
        }
    }
#ifdef BUDGET45_NATIVE_SWAP
    CHECK(end+sizeof(NativeSwap)*jobs.size()<=budget);
    GPU(native_swap(reinterpret_cast<NativeSwap *>(arena+end),jobs.data(),int(jobs.size())));
#endif
    GPU(cudaStreamSynchronize(nullptr));
    refresh_table=true;
}

// A full-route, native-only bank is immutable. Install it once across
// suffixes. Use the free end of the arena to stage one layer for prefill.
extern "C" int live_fixed_begin(const int *layout,const double *heatmap) try {
    CHECK(!pending && !prompt && full_routes && !dry && !staging_fixed);
    CHECK(layout && heatmap);
    if(!fixed_native) {
        CHECK(!cold && packed<0 && !independent);
        for(int l=0;l<layers;l++) {
            const int *row=layout+l*experts;
            CHECK(std::count(row,row+experts,1)==128 && std::count(row,row+experts,0)==128);
        }
        install_mapped(layout,heatmap,nullptr);
        GPU(cudaFreeHost(stage));
        stage=nullptr;
        fixed_native=independent=true;
    } else if(retile_interval>0) retile_native(layout);
    swap_bytes=0;
    next_retile=retile_interval;
    for(int l=0;l<layers;l++) for(int e=0;e<experts;e++)
        heat[l][e]=std::min(3.,12.*heatmap[l*experts+e]);
    staging_fixed=true;
    return live_prime_table();
} END_CATCH

extern "C" int live_fixed_ready() try {
    CHECK(fixed_native && staging_fixed && prompt && !pending);
    if(packed<0) { packed=dup(fd); CHECK(packed>=0); }
    staging_fixed=prompt=false;
    step_number=0;
    return 0;
} END_CATCH
extern "C" uint64_t live_trial_mapped() { return trial_mapped; }
extern "C" void live_pick_mode(int mode) { pick_mode=mode; }
extern "C" void budget_pick(ggml_backend_t, const ggml_tensor *, int *);

bool budget_read_greedy(ggml_backend_t backend, const ggml_tensor *logits) {
    if (!pick_mode || !budget_trial_active()) return false;
    CHECK(device_picks && !pick_rows && logits->ne[1]<=8 && logits->ne[0]==llama_vocab_n_tokens(llama_model_get_vocab(model)));
    budget_pick(backend,logits,device_picks);
    pick_rows=logits->ne[1];
    return pick_mode==1;
}

extern "C" int live_features(float *dst,int n) try {
    CHECK(n>=1 && n<=batch);
    for(int i=0;i<5;i++){
        auto *src=llama_get_embeddings_layer_inp(ctx,20+4*i);
        CHECK(src);
        for(int j=0;j<n;j++) memcpy(dst+(j*5+i)*2048,src+j*2048,2048*sizeof(float));
    }
    return 0;
} END_CATCH

static void frozen_table() {
    budget_control(nullptr);
    std::vector<Expert> table(layers*experts);
    for(int l=0;l<layers;l++) for(int e=0;e<experts;e++)
        table[l*experts+e]=control->bank[l][e].weights;
    GPU(cudaMemcpy(lookup,table.data(),table.size()*sizeof(Expert),cudaMemcpyHostToDevice));
    refresh_table=false;
}

static void score_rows(int count) {
    int8_t output[8];
    std::fill_n(output,count,1);
    auto b=llama_batch_get_one(trial_tokens,count);
    b.logits=output;
    // The trial router publishes to pinned memory. All weights already
    // reside in the immutable GPU / mapped RAM table.
    prompt=true;
    visited=0;
    // Keep the single-row replay path separate from the controller graph.
    budget_trial_capture(count>1 ? Trial{routes,cold,cold_bytes} : Trial{});
    const auto rc=llama_decode(ctx,b);
    budget_trial_capture({});
    CHECK(rc==0);
    llama_synchronize(ctx);
    prompt=false;
    CHECK((visited==layers || (!visited && count>1)) && live_position()==first_pos+count-1);
    if(!visited) graph_replays++;
}

extern "C" int live_trial(const int *tokens,int n,int *out) try {
    CHECK((verify_depth || fixed_native) && n>=1 && n<=verify_depth+1 && !pending && !prompt);
    CHECK(independent && full_routes && cold && packed>=0 && !dry);
    if(step_number==0 || refresh_table) frozen_table();
    first_pos=live_position()+1;
    CHECK(first_pos+n<=int(llama_n_ctx(ctx)));
    std::copy_n(tokens,n,trial_tokens);
    CHECK(llama_n_rs_seq(ctx)>=unsigned(n-1));
    pick_rows=0;
    score_rows(n);
    // Diagnostic runs only. Count the distinct mapped payload staged by
    // ff_stage, including rejected proposals, before live_keep reuses row 0.
    if (pick_mode==2 && n>1 && n<=4) {
        for(int l=0;l<layers;l++) {
            bool seen[experts]={};
            for(int j=0;j<n*top;j++) {
                const int e=routes[l].id[j];
                CHECK(unsigned(e)<experts);
                if(!seen[e] && !on_gpu(control->bank[l][e].weights)) trial_mapped+=length(l,1);
                seen[e]=true;
            }
        }
    }
    CHECK(pick_rows==(n>1 && pick_mode ? n : 0));
    for(int j=0;j<n;j++) {
        const int id=pick_rows ? device_picks[j] : winner(llama_get_logits_ith(ctx,j));
        CHECK(id>=0);
        if (pick_rows && pick_mode==2) CHECK(id==winner(llama_get_logits_ith(ctx,j)));
        out[j]=predictions[j]=id;
    }
    pending=n; kept=0;
    return 0;
} END_CATCH

// Process the decision for one causal input, including the correction
// token on a mismatch. Promotions can expire only after their last use.
extern "C" int live_keep(int *ids,float *weights,unsigned char *levels,double *stats) try {
    CHECK(kept<pending && !refresh_table);
    CHECK(!kept || predictions[kept-1]==trial_tokens[kept]);
    const auto before=reads, old=admissions;
    last_logits=pick_rows && pick_mode==1 ? nullptr : llama_get_logits_ith(ctx,kept);
    if(fixed_native) {
        for(int l=0;l<layers;l++) {
            memcpy(ids+l*top,routes[l].id+kept*top,top*sizeof(int));
            memcpy(weights+l*top,routes[l].prob+kept*top,top*sizeof(float));
            if(retile_interval>0) for(int j=0;j<top;j++) {
                const int id=ids[l*top+j];
                CHECK(unsigned(id)<experts);
                heat[l][id]+=1.;
            }
        }
        memset(levels,1,layers*top);
        std::fill_n(stats,5,0.);
        step_number++;
        kept++;
        return 0;
    }
    advance_policy();
    doubt=.35;
    admitting=block_commit=true;
    for(int l=0;l<layers;l++){
        auto &r=routes[l];
        if(kept){
            memcpy(r.id,r.id+kept*top,sizeof(int)*top);
            memcpy(r.prob,r.prob+kept*top,sizeof(float)*top);
        }
        memcpy(ids+l*top,r.id,top*sizeof(int));
        memcpy(weights+l*top,r.prob,top*sizeof(float));
        apply(l,nullptr);
    }
    admitting=block_commit=false;
    memcpy(levels,selected,sizeof(selected));
    stats[0]=doubt; stats[1]=reads-before; stats[2]=admissions-old;
    stats[3]=0; stats[4]=-1;
    kept++;
    return refresh_table;
} END_CATCH

extern "C" int live_end_trial() try {
    CHECK(kept>0 && kept<=pending);
    auto mem=llama_get_memory(ctx);
    // Qwen4 commits pending recurrent inputs on the next decode. Trim the
    // attention suffix and its corresponding pending columns together.
    if(kept<pending) CHECK(llama_memory_seq_rm(mem,0,first_pos+kept,-1));
    CHECK(live_position()==first_pos+kept-1);
    pending=kept=0;
    if(fixed_native && retile_interval>0 && step_number>=next_retile) {
        retile_native();
        next_retile+=std::min(96,next_retile);
    }
    return 0;
} END_CATCH
