// Each layer consumes its current routing, even during CUDA graph replay.
static Control *controller;
// A verification block uses immutable device pointers and pinned route
// outputs. Only the normal mapped decoder runs the admission controller.
static Trial trial;
extern "C" bool budget_trial_active() { return trial.routes!=nullptr; }
extern "C" void budget_trial_capture(Trial t) { trial=t; }
extern "C" void budget_control(Control *device) { controller=device; }
extern "C" bool budget_can_capture() { return controller!=nullptr || budget_trial_active(); }

// The mass increment applies only to the eight active experts, all of which
// are ineligible for eviction. Thus an inactive expert's published score is
// already its exact eviction score for the current step.
static __global__ void decide(Control *state, int l, const int *ids, const float *w, Expert *table) {
    const int lane=threadIdx.x;
    const Candidate *bank=state->bank[l];
    Decision &out=state->result[l];
    bool add=false;
    if(lane<8){
        const int e=ids[lane];
        const Candidate &c=bank[e];
        const double p=w[lane];
        const double next=__dadd_rn(c.debt,__dmul_rn(p*p,.35));
        add=!c.bytes && !state->frozen && next>.004;
        const bool use=c.bytes || add;
        table[e]=use ? c.weights : Expert{};
        out.id[lane]=e;
        out.prob[lane]=w[lane];
        out.used[lane]=use;
        out.exchanged[lane]=-1;
    }
    unsigned incoming=__ballot_sync(0xffffffff,add);
    if(!incoming) return;
    const int bytes=state->stride[l];
    int need=__popc(incoming)*bytes-state->slack[l];
    unsigned eligible=0;
#pragma unroll
    for(int k=0;k<8;k++){
        const int e=32*k+lane;
        bool active=false;
#pragma unroll
        for(int j=0;j<8;j++) active|=ids[j]==e;
        if(!active && bank[e].bytes) eligible|=1u<<k;
    }
    // Match the host's ascending ID tie break and route-slot admission order.
    while(need>0){
        double score=INFINITY;
        int victim=256;
        for(unsigned mask=eligible;mask;mask&=mask-1){
            int e=(__ffs(mask)-1)*32+lane;
            double cost=bank[e].cost;
            if(cost<score) { score=cost; victim=e; }
        }
#pragma unroll
        for(int k=16;k;k/=2){
            double other=__shfl_xor_sync(0xffffffff,score,k);
            int index=__shfl_xor_sync(0xffffffff,victim,k);
            if(other<score || (other==score && index<victim)) {
                score=other; victim=index;
            }
        }
        if(victim>=256 || !incoming) { __trap(); return; }
        if(lane==(victim&31)) eligible&=~(1u<<(victim/32));
        const int j=__ffs(incoming)-1;
        const int e=ids[j];
        const Candidate &old=bank[victim];
        if(lane==j && old.bytes==bytes && old.gpu && !bank[e].gpu) {
            out.exchanged[j]=victim;
            table[e]=old.weights;
        }
        need-=old.bytes;
        incoming&=incoming-1;
    }
}

// Read a cold expert exactly once. The exchange completes before GU/down.
// The host checks the pairs against its own policy before returning a token.
static __global__ void exchange(Control *state,int l) {
    const Decision &out=state->result[l];
    const Candidate *bank=state->bank[l];
    for(int k=0;k<8;k++){
        int victim=out.exchanged[k];
        if(victim<0) continue;
        auto *gpu=(uint4 *)bank[victim].weights.gate;
        auto *host=(uint4 *)bank[out.id[k]].weights.gate;
        for(int j=blockIdx.x*blockDim.x+threadIdx.x;j<state->stride[l]/16;j+=gridDim.x*blockDim.x){
            uint4 next=host[j], old=gpu[j];
            gpu[j]=next;
            host[j]=old;
        }
    }
}
