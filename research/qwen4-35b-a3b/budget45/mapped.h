// Permanent, packed model weights, separate from the 98 MiB staging buffer.
// Store one copy of each shipped expert, plus the promoted representations.
static Control *control,*device;
static char *cold;
static bool registered;
static size_t cold_bytes,host_end[layers];
static bool reused;
// Single-request layout. Keep higher-precision experts in their GPU slots
// for the entire answer so they never need a second copy in host memory.
static bool pinned_promotions;
// Archive batches reuse the shipped bank for each independent prompt suffix.
// Keep the shipped fallback even for a pinned high-precision representation.
static bool shared_archive;
extern "C" void live_shared_archive() { shared_archive=true; }
static bool discard_backup() { return pinned_promotions && !shared_archive; }
static bool full_routes;
// Native placement and logical precision share the promoted weights only.
// The old mass/debt policy still decides when a short promotion is lost.
static bool independent;
static int physical[layers*experts];
static size_t logical_capacity[layers];
static double heat[layers][experts];
static uint64_t swap_bytes;
static bool pool_bytes;
#ifdef BUDGET45_SPECULATIVE
extern "C" void live_pool_bytes(int enabled) { pool_bytes=enabled; }
#endif
extern "C" void live_placement(const int *layout,const double *scores) {
    independent=layout!=nullptr;
    if(independent) {
        memcpy(physical,layout,sizeof(physical));
        memcpy(heat,scores,sizeof(heat));
    }
}
extern "C" uint64_t live_swap_bytes() { return swap_bytes; }
extern "C" void live_full_routes(int enable) { full_routes=enable!=0; }
extern "C" int live_pinned_promotions() { return pinned_promotions; }
// Reserve address space only. Commit and register just the used prefix.
static constexpr size_t address_space=10ull<<30;
static int exchanged[top];
static Expert fallback[layers][experts];

static void release_bank() {
    budget_control(nullptr);
    if(registered) GPU(cudaHostUnregister(cold));
    if(cold) munmap(cold,address_space);
    registered=false;
    cold=nullptr; cold_bytes=0;
}

static void make_bank(const int *levels,size_t *overlap) {
    size_t gpu_end=0,host=0;
    reused=cold!=nullptr;
    for(int l=0;l<layers;l++) {
        int native=0;
        for(int e=0;e<experts;e++) {
            int q=levels[l*experts+e];
            CHECK(q>=0 && q<=3);
            gpu_end+=length(l,q);
            native+=q==1;
            if(!q || (q>1 && !discard_backup())) host+=length(l,1);
        }
        CHECK(!pinned_promotions || native>=top);
        // Save l+1 before writing l. A shift into l+2 can also fit in
        // the unused end of the same staging buffer for smaller packets.
        if(reused && l+2<layers) {
            if(host>host_end[l+1]) reused=false;
            if(gpu_end>state[l+1].end) {
                overlap[l+2]=gpu_end-state[l+1].end;
                const size_t spare=(length(layers-1,1)-length(l+1,1))*experts;
                if(!pool_bytes || gpu_end>state[l+2].end || overlap[l+2]>spare) reused=false;
            }
        }
    }
    const char *high=getenv("H2_HOST_ENVELOPE_GIB");
    CHECK(gpu_end<=budget && host<address_space);
    CHECK(high && atof(high)*(1ull<<30)>std::max(host,cold_bytes)+(1800ull<<20));
    fprintf(stderr,"mapped expert bytes: %zu, reuse: %d\n",host,reused);
    if(cold) {
        GPU(cudaHostUnregister(cold));
        registered=false;
    } else {
        void *p=mmap(nullptr,address_space,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        CHECK(p!=MAP_FAILED);
        cold=static_cast<char *>(p);
        madvise(cold,address_space,MADV_NOHUGEPAGE);
    }
    cold_bytes=host;
    if(packed>=0) CHECK(!posix_fadvise(packed,0,0,POSIX_FADV_RANDOM));
    if(!control) {
        GPU(cudaMallocHost(&control,sizeof(Control)));
        GPU(cudaMalloc(&device,sizeof(Control)));
    }
    if(!reused) memset(control,0,sizeof(Control));
}

static bool on_gpu(Expert a) {
    return uintptr_t(a.gate)-uintptr_t(arena)<budget;
}
static void exchange_victim(int l,int victim,int incoming,int level) {
    auto &a=control->bank[l][victim].weights;
    auto &b=control->bank[l][incoming].weights;
    if(level>1) {
        // Promotions are never re-created by the original continuation rule.
        a=fallback[l][victim];
    } else if(on_gpu(a) && !on_gpu(b)) {
        for(int j=0;j<top;j++) if(routes[l].id[j]==incoming) exchanged[j]=victim;
        std::swap(a,b);
        swap_bytes+=length(l,1);
    }
}
// Simulate the same physical swaps as decide() before updating logical levels.
// Active IDs are ineligible, so the scores published before this step suffice.
static void place_native(int l,const bool *active,double add) {
    const auto &bank=control->bank[l];
    for(int j=0;j<top;j++) {
        int e=routes[l].id[j];
        if(state[l].level[e]>1) continue;
        heat[l][e]+=add;
        if(on_gpu(bank[e].weights)) continue;
        double best=INFINITY;
        int v=-1;
        for(int i=0;i<experts;i++)
            if(!active[i] && state[l].level[i]<=1 && on_gpu(bank[i].weights) && heat[l][i]<best)
                best=heat[l][i],v=i;
        CHECK(v>=0);
        exchange_victim(l,v,e,1);
    }
}
static void publish(bool frozen) {
    for(int l=0;l<layers;l++) {
        const Layer &s=state[l];
        control->slack[l]=independent ? 0 : int(s.end-s.begin-s.used);
        control->stride[l]=int(length(l,1));
        for(int e=0;e<experts;e++){
            auto &c=control->bank[l][e];
            c.gpu=on_gpu(c.weights);
            if(independent) {
                c.bytes=c.gpu ? control->stride[l] : 0;
                c.cost=s.level[e]>1 ? INFINITY : heat[l][e];
                c.debt=c.gpu ? -1. : 1.;
                continue;
            }
            // Full routing makes every absent expert immediately eligible
            // on its next use. The CUDA admission test is debt+p²*0.35 > .004.
            c.debt=s.level[e] ? -1 : (full_routes ? 1. : s.debt[e]);
            c.bytes=int(length(l,s.level[e]));
            c.cost=c.bytes ? s.mass[e]/c.bytes : 0.;
            if(pinned_promotions && s.level[e]>1) c.cost=INFINITY;
        }
    }
    control->frozen=frozen;
    GPU(cudaMemcpy(device,control,offsetof(Control,result),cudaMemcpyHostToDevice));
}
static void collect() {
    GPU(cudaMemcpy(control->result,device->result,sizeof(control->result),cudaMemcpyDeviceToHost));
    for(int l=0;l<layers;l++){
        memcpy(routes[l].id,control->result[l].id,top*sizeof(int));
        memcpy(routes[l].prob,control->result[l].prob,top*sizeof(float));
    }
}

static Expert native_expert(int l,int e) {
    return state[l].level[e]>1 ? fallback[l][e] : control->bank[l][e].weights;
}
static void reuse_prompt() {
    CHECK(!discard_backup());
    budget_control(nullptr);
    std::vector<Expert> table(layers*experts);
    for(int l=0;l<layers;l++) for(int e=0;e<experts;e++)
        table[l*experts+e]=native_expert(l,e);
    GPU(cudaMemcpy(lookup,table.data(),table.size()*sizeof(Expert),cudaMemcpyHostToDevice));
}
static void save_layer(int l,char *dst,const char *saved=nullptr,size_t bytes=0) {
    size_t n=length(l,1);
    for(int e=0;e<experts;e++) {
        const auto a=native_expert(l,e);
        if(!on_gpu(a)) {
            memcpy(dst+n*e,a.gate,n);
            continue;
        }
        const size_t offset=a.gate-(arena+state[l].begin);
        const size_t copied=offset<bytes ? std::min(n,bytes-offset) : 0;
        if(copied) memcpy(dst+n*e,saved+offset,copied);
        if(copied<n) GPU(cudaMemcpy(dst+n*e+copied,a.gate+copied,n-copied,cudaMemcpyDeviceToHost));
    }
}

static void install_mapped(const int *levels,const double *mass,const int64_t *pack_offsets) {
    swap_bytes=0;
    if(independent) {
        CHECK(full_routes && packed>=0);
        int64_t balance=0;
        for(int l=0;l<layers;l++) {
            int slots=0,expected=0;
            logical_capacity[l]=0;
            for(int e=0;e<experts;e++) {
                int a=physical[l*experts+e],b=levels[l*experts+e];
                CHECK(a==b || (a>=0 && a<=1 && b>=0 && b<=1));
                CHECK(std::isfinite(heat[l][e]) && heat[l][e]>=0);
                slots+=a==1; expected+=b==1;
                logical_capacity[l]+=length(l,b);
            }
            CHECK(slots>=top && expected>=top);
            balance+=int64_t(slots-expected)*int64_t(length(l,1));
            if(!pool_bytes && (l==layers-1 || length(l,1)!=length(l+1,1))) CHECK(balance==0);
        }
        // Only the frozen verifier may trade different native sizes. The
        // unused remainder must be smaller than one largest native expert.
        CHECK(balance<=0 && -balance<int64_t(length(layers-1,1)));
#ifdef BUDGET45_SPECULATIVE
        CHECK(!pool_bytes || verify_depth);
#endif
    }
    const int *layout=independent ? physical : levels;
    size_t overlap[layers]={};
    make_bank(layout,overlap);
    size_t h=0,p=0;
    // One sequential pass over the GGUF. Avoid thousands of small seeks.
    std::vector<char> block(length(39,1)*experts);
    std::vector<char> next(reused ? block.size():0);
    if(reused) save_layer(0,block.data());
    for(int l=0;l<layers;l++) {
        if(reused && l+1<layers) {
            save_layer(l+1,next.data(),block.data()+length(l,1)*experts,overlap[l+1]);
            if(l+2<layers && overlap[l+2]) {
                GPU(cudaMemcpy(next.data()+length(l+1,1)*experts,arena+state[l+1].end,
                               overlap[l+2],cudaMemcpyDeviceToHost));
            }
        }
        Layer &s=state[l];
        s=Layer{};
        s.begin=p;
        size_t start=p;
        size_t g=gu(l)*4096,d=down(l)*4096;
        if(!reused) for(int m=0;m<3;m++)
            read_at(fd,block.data()+m*g*experts,(m==2?d:g)*experts,offsets[l][m]);
        for(int e=0;e<experts;e++) {
            int i=l*experts+e, q=layout[i];
            CHECK(q>=0 && q<=3 && std::isfinite(mass[i]) && mass[i]>=0);
            size_t bytes=length(l,q);
            CHECK(p+bytes<=budget && bytes<=stage_cap);
            if(p-start+bytes>stage_cap) {
                GPU(cudaMemcpy(arena+start,stage,p-start,cudaMemcpyHostToDevice));
                start=p;
            }
            char *dst=stage+(p-start);
            char *base=q==1 ? dst : cold+h;
            if(!q || (q>1 && !discard_backup())) {
                h+=length(l,1);
                CHECK(h<=cold_bytes);
                fallback[l][e]=entry(l,1,base);
            }
            if(!discard_backup() || q<=1) {
                if(reused) memcpy(base,block.data()+length(l,1)*e,length(l,1));
                else {
                    memcpy(base,block.data()+g*e,g);
                    memcpy(base+g,block.data()+g*(experts+e),g);
                    memcpy(base+2*g,block.data()+g*experts*2+d*e,d);
                }
            }
            if(q>1) {
                read_at(packed,dst,bytes,pack_offsets[i]);
                CHECK(!posix_fadvise(packed,pack_offsets[i],bytes,POSIX_FADV_DONTNEED));
            }
            control->bank[l][e].weights=q ? entry(l,q,arena+p):fallback[l][e];
            s.mass[e]=mass[i]; s.level[e]=levels[i];
            p+=bytes;
        }
        CHECK(!posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED));
        if(reused) block.swap(next);
        host_end[l]=h;
        // begin/end retain the physical bounds for next-prompt repacking.
        // All precision decisions still charge the original per-layer plan.
        s.end=p; s.used=independent ? logical_capacity[l] : p-s.begin;
        CHECK(s.used>=top*length(l,1));
        if(p>start) GPU(cudaMemcpy(arena+start,stage,p-start,cudaMemcpyHostToDevice));
        // Pace the initial host allocation and page-cache turnover on the desktop.
        if(packed<0 || (pinned_promotions && !reused)) usleep(150000);
    }
    CHECK(h==cold_bytes);
    CHECK(!madvise(cold+h,address_space-h,MADV_DONTNEED));
    GPU(cudaHostRegister(cold,cold_bytes,cudaHostRegisterMapped));
    registered=true;
    char *mapped=nullptr;
    GPU(cudaHostGetDevicePointer(&mapped,cold,0));
    CHECK(mapped==cold);
    publish(false);
    budget_control(device);
}
extern "C" int64_t live_mapped_bytes() { return cold_bytes; }
extern "C" int live_reused() { return reused; }
