// An expert streamed from RAM for this block trades places with a GPU
// expert the block does not use. The copy it needs anyway becomes the
// permanent one. Only addresses change, never a weight or a route.
#include "plan.h"
static const Promotion *promotions;
static Promoted *promoted;
extern "C" void budget_promote(const Promotion *, Promoted *);
extern "C" void budget_promote(const Promotion *plan, Promoted *log) { promotions=plan; promoted=log; }

// One CTA per layer. Runs before the host resolver, so an absent expert
// (null address) never qualifies.
static __global__ void ff_promote(int layer, int n, const Expert *table, const int *ids, Trial info,
                                  const Promotion *plan, Promoted *log, int *moves) {
    __shared__ int id[64], victim[Victims];
    __shared__ float heat[64], floor[Victims];
    __shared__ bool cold[64];
    const int t=threadIdx.x;
    plan+=layer; log+=layer;
    if (t<n) {
        const int e=ids[t];
        id[t]=e;
        heat[t]=plan->heat[e];
        cold[t]=uintptr_t(table[e].gate)-uintptr_t(info.host)<info.bytes;
        moves[t]=-1;
    }
    if (t<Victims) {
        victim[t]=plan->victim[t]; floor[t]=plan->floor[t];
    }
    __syncthreads();
    bool repeat=false;
    if (t<n) {
        for (int k=0;k<Victims;k++) if (victim[k]==id[t]) victim[k]=-1;
        // Staging belongs to an expert's lowest slot.
        for (int s=0;s<t;s++) repeat|=id[s]==id[t];
    }
    __syncthreads();
    if (repeat) cold[t]=false;
    __syncthreads();
    if (t) return;
    int count=0;
    for (int s=0,k=0;s<n;s++) {
        while (k<Victims && victim[k]<0) k++;
        if (k==Victims || count==8) break;
        if (!cold[s] || !(heat[s]+1.f>floor[k])) continue;
        moves[s]=victim[k];
        log->id[count]=id[s];
        log->victim[count++]=victim[k++];
    }
    log->count=count;
}

// Same stripes as ff_trial_stripe. Each word has one owner, and both old
// values are in registers before either side is written.
static __device__ void ff_swap_stripe(Expert &e, const Expert &v, int tile, int layer) {
    const int g=(e.up-e.gate)/(64*16), d=(layer<24 ? 74 : layer<32 ? 82 : 98)*4;
    if (!v.gate || v.up-v.gate!=e.up-e.gate || v.gu_type!=e.gu_type || v.down_type!=e.down_type) __trap();
    const int j=threadIdx.y*32+threadIdx.x, gi=tile*g+j, di=tile*d+j;
    auto *a=(uint4 *)e.gate, *b=(uint4 *)e.up, *c=(uint4 *)e.down;
    auto *x=(uint4 *)v.gate, *y=(uint4 *)v.up, *z=(uint4 *)v.down;
    const bool gt=j+256<g, dt=j+256<d;
    const uint4 gate=a[gi], up=b[gi], down=c[di];
    uint4 g2,u2,d2,og2,ou2,od2;
    if (gt) { g2=a[gi+256]; u2=b[gi+256]; og2=x[gi+256]; ou2=y[gi+256]; }
    if (dt) { d2=c[di+256]; od2=z[di+256]; }
    const uint4 old_gate=x[gi], old_up=y[gi], old_down=z[di];
    asm volatile("" ::: "memory");
    x[gi]=gate; y[gi]=up; z[di]=down;
    a[gi]=old_gate; b[gi]=old_up; c[di]=old_down;
    if (gt) { x[gi+256]=g2; y[gi+256]=u2; a[gi+256]=og2; b[gi+256]=ou2; }
    if (dt) { z[di+256]=d2; c[di+256]=od2; }
    __syncthreads();
    e.gate=v.gate; e.up=v.up; e.down=v.down;
}
