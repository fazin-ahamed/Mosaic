// Host half of promote.cuh. The GPU picks the trades inside a block. The
// plan it follows and the new addresses are only touched between blocks.
#include "plan.h"
extern "C" void budget_promote(const Promotion *, Promoted *);
static Promotion *promotion_gpu, *promotion_host;
static Promoted *promoted;
static bool promoting;
static uint64_t promoted_packets;
extern "C" uint64_t live_promoted() { return promoted_packets; }
extern "C" void live_promote(int on) { promoting=on; }
static void open_promotions() {
    if(!promoting) return;
    GPU(cudaMalloc(&promotion_gpu,layers*sizeof(Promotion)));
    GPU(cudaMallocHost(&promotion_host,layers*sizeof(Promotion)));
    GPU(cudaMallocHost(&promoted,layers*sizeof(Promoted)));
    memset(promoted,0,layers*sizeof(Promoted));
    promoted_packets=0;
    budget_promote(promotion_gpu,promoted);
}
static void close_promotions() {
    budget_promote(nullptr,nullptr);
    if(promotion_gpu) cudaFree(promotion_gpu);
    if(promotion_host) cudaFreeHost(promotion_host);
    if(promoted) cudaFreeHost(promoted);
    promotion_gpu=promotion_host=nullptr;
    promoted=nullptr;
}
static void plan_promotions() {
    if(!promoting) return;
    for(int l=0;l<layers;l++) {
        auto &p=promotion_host[l];
        int order[experts], count=0;
        for(int e=0;e<experts;e++) {
            p.heat[e]=heat[l][e];
            if(on_gpu(control->bank[l][e].weights)) order[count++]=e;
        }
        CHECK(count>=8);
        std::partial_sort(order,order+8,order+count,[&](int a,int b) {
            return heat[l][a]==heat[l][b] ? a<b : heat[l][a]<heat[l][b];
        });
        for(int k=0;k<8;k++) {
            p.victim[k]=order[k];
            p.floor[k]=heat[l][order[k]]+1.f;
        }
    }
    GPU(cudaMemcpy(promotion_gpu,promotion_host,layers*sizeof(Promotion),cudaMemcpyHostToDevice));
}
static void apply_promotions() {
    for(int l=0;l<layers;l++) {
        auto &log=promoted[l];
        CHECK(log.count>=0 && log.count<=8);
        for(int k=0;k<log.count;k++) {
            auto &in=control->bank[l][log.id[k]].weights, &out=control->bank[l][log.victim[k]].weights;
            CHECK(in.gate && !on_gpu(in) && on_gpu(out));
            std::swap(in,out);
            ++promoted_packets;
            refresh_table=true;
        }
        log.count=0;
    }
}
