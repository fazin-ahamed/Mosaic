// A layer owns its device and host slots. A missing packet always comes from
// the original GGUF. All three projections share one lifetime and eviction.
static int host_slots[layers], device_slots[layers];
static size_t overflow_start;
// Retain every address used by the resident fast path and enough permanent
// slots for any captured parallel layer. Extra slots can be discarded once
// at a committed boundary without rebuilding the model or recomputing KV.
static int core_slots[layers];
static size_t core_end, core_bytes;
static bool split_bank;
// Prompt batches and verifier batches never overlap. During verification
// the front of the prompt spill can hold more persistent packets. The tail
// still has to fit one complete worst-case verifier batch on any layer.
static size_t borrowed_end, decode_scratch;
extern "C" uint64_t live_borrowed() { return borrowed_end-overflow_start; }
static Expert *published;
extern "C" void budget_pipeline(cudaStream_t, cudaEvent_t, cudaEvent_t, uint64_t, char *);
// Prefill uploads, verification stripes and post-commit swap descriptors
// use the same tail of the arena at disjoint times.
static constexpr size_t trial_bytes=4*top*262ull*4096;
static cudaStream_t fill_stream;
static cudaEvent_t selected_event, resolved_event;

#include "demand.h"
static void close_pipeline() {
    split_bank=false;
    demand::stop();
    demand::reset_history();
    budget_pipeline(nullptr,nullptr,nullptr,0,nullptr);
    if(fill_stream) cudaStreamDestroy(fill_stream);
    if(selected_event) cudaEventDestroy(selected_event);
    if(resolved_event) cudaEventDestroy(resolved_event);
}
static uint64_t stamp, seen[layers][experts], fetched, misses;
extern "C" uint64_t live_fetched() { return fetched; }
extern "C" uint64_t live_misses() { return misses; }
#include "predict.h"
// Demand within recent prompt chunks is more informative than expert ID
// order, particularly when 128 rows all compete for the same host slots.
static float frequency[layers][experts];

static void reset_spill() {
    memset(frequency,0,sizeof(frequency));
    // A retile exchanges the contents of a device and a host slot. Drop by
    // current address rather than by original expert ID on the next prompt.
    const auto first=uintptr_t(cold)+overflow_start;
    size_t reserve=0, released=0;
    for(int l=0;l<layers;l++) {
        const size_t n=length(l,1);
        const int distinct=std::min((verify_depth+1)*top,experts-device_slots[l]);
        reserve=std::max(reserve,n*std::max(0,distinct-host_slots[l]));
        if(borrowed_end==overflow_start) continue;
        for(auto &e:control->bank[l]) {
            if(uintptr_t(e.weights.gate)-first<borrowed_end-overflow_start) {
                e.weights=Expert{};
                released+=n;
            }
        }
    }
    CHECK(released==borrowed_end-overflow_start && reserve<=cold_bytes-overflow_start);
    borrowed_end=overflow_start;
    decode_scratch=cold_bytes-reserve;
}

extern "C" int live_storage(const int *gpu, const int *ram, size_t bytes, size_t reserve) {
    size_t host=0, video=0, spill=0;
    if(model || cold || !gpu || !ram) return -1;
    for(int l=0;l<layers;l++) {
        if(gpu[l]<top || gpu[l]>=experts || ram[l]<0 || ram[l]>experts-gpu[l]) return -1;
        const size_t n=length(l,1);
        host+=n*ram[l]; video+=n*gpu[l];
        spill=std::max(spill,n*(experts-gpu[l]-ram[l]));
        host_slots[l]=ram[l]; device_slots[l]=gpu[l];
    }
    const char *high=getenv("H2_HOST_ENVELOPE_GIB");
    if(!high || reserve<(1360ull<<20) || bytes!=host+spill || !host || bytes>address_space ||
       atof(high)*(1ull<<30)<=bytes+reserve || video>(4860ull<<20)) return -1;
    // The same scratch handles prefill reuse and the much smaller swap list.
    budget=video+trial_bytes;
    borrowed_end=overflow_start=host; cold_bytes=bytes;
    return 0;
}

static void read_packet(int l,int e,char *dst) {
    size_t g=gu(l)*4096,d=down(l)*4096;
    read_at(fd,dst,g,offsets[l][0]+g*e);
    read_at(fd,dst+g,g,offsets[l][1]+g*e);
    read_at(fd,dst+2*g,d,offsets[l][2]+d*e);
}

static void install_cache(const int *layout,const double *prior) {
    CHECK(!cold && !control && cold_bytes>0);
    GPU(cudaMallocHost(&control,sizeof(Control)));
    memset(control,0,sizeof(Control));
    GPU(cudaMallocHost(&published,sizeof(Expert)*layers*experts));
    void *p=mmap(nullptr,address_space,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE,-1,0);
    CHECK(p!=MAP_FAILED);
    cold=static_cast<char *>(p);
    madvise(cold,address_space,MADV_NOHUGEPAGE);
    size_t pos=0,host=0;
    core_end=core_bytes=0;
    for(int l=0;l<layers;l++) {
        const int r=host_slots[l], available=experts-device_slots[l];
        const int parallel=(verify_depth+1)*top;
        core_slots[l]=r==available ? r : r>=parallel ? parallel : std::min(r,top);
        core_end+=length(l,1)*core_slots[l];
        core_bytes=std::max(core_bytes,length(l,1)*(available-core_slots[l]));
    }
    core_bytes+=core_end; // Includes the larger prefill spill after contraction.
    const bool elastic=core_bytes+(64ull<<20)<=cold_bytes;
    size_t extra=core_end;
    constexpr int tile=8;
    std::vector<char> block(length(39,1)*tile);
    for(int l=0;l<layers;l++) {
        int order[experts];
        for(int e=0;e<experts;e++) order[e]=e;
        std::stable_sort(order,order+experts,[&](int a,int b){
            return prior[l*experts+a]>prior[l*experts+b];
        });
        const size_t n=length(l,1);
        int used=0, resident=0;
        int keep[experts]={};
        for(int e:order) if(!layout[l*experts+e] && used<host_slots[l]) {
            keep[e]=!elastic || used<core_slots[l] ? 1 : 2;
            used++;
        }
        // Keep the ranking but load consecutive file ranges, including the
        // small holes, instead of issuing three random reads per packet.
        size_t g=gu(l)*4096, d=down(l)*4096;
        size_t start=pos;
        for(int e=0;e<experts;e++) {
            const int slot=e%tile;
            if(!slot) {
                int first=e, last=e+tile;
                auto need=[&](int id){ return layout[l*experts+id] || keep[id]; };
                while(first<last && !need(first)) ++first;
                while(last>first && !need(last-1)) --last;
                if(last==first) continue;
                for(int m=0;m<3;m++) {
                    size_t stride=m==2 ? d : g;
                    read_at(fd,block.data()+m*g*tile+stride*(first-e),stride*(last-first),
                            offsets[l][m]+stride*first);
                }
            }
            char *dst;
            if(layout[l*experts+e]) {
                CHECK(++resident<=device_slots[l] && pos+n<=budget && n<=stage_cap);
                if(pos-start+n>stage_cap) {
                    GPU(cudaMemcpy(arena+start,stage,pos-start,cudaMemcpyHostToDevice));
                    start=pos;
                }
                dst=stage+(pos-start);
                control->bank[l][e].weights=entry(l,1,arena+pos);
                pos+=n;
            } else if(keep[e]) {
                size_t &cursor=keep[e]==1 ? host : extra;
                CHECK(cursor+n<=overflow_start);
                dst=cold+cursor;
                control->bank[l][e].weights=entry(l,1,dst);
                cursor+=n;
            } else continue;
            memcpy(dst,block.data()+slot*g,g);
            memcpy(dst+g,block.data()+(tile+slot)*g,g);
            memcpy(dst+2*g,block.data()+2*tile*g+slot*d,d);
        }
        CHECK(resident==device_slots[l] && used==host_slots[l]);
        if(pos>start) GPU(cudaMemcpy(arena+start,stage,pos-start,cudaMemcpyHostToDevice));
        state[l].end=pos;
        CHECK(!posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED));
        usleep(150000);
    }
    CHECK(elastic ? host==core_end && extra==overflow_start : host==overflow_start);
    CHECK(!posix_fadvise(fd,0,0,POSIX_FADV_RANDOM));
    // A prefill DMA may span the future trim boundary. CUDA requires
    // its entire source to belong to a single registration.
    GPU(cudaHostRegister(cold,cold_bytes,cudaHostRegisterMapped));
    registered=true;
    split_bank=elastic;
    char *mapped=nullptr;
    GPU(cudaHostGetDevicePointer(&mapped,cold,0));
    CHECK(mapped==cold);
    // Only persistent slots can be consumed concurrently with resolve.
    // If every selected expert can fit, resolve can always evict an
    // unselected entry. Smaller layers keep the ordered scratch path.
    uint64_t mask=0;
    for(int l=0;l<layers;l++)
        if(host_slots[l]>=(verify_depth+1)*top && host_slots[l]+device_slots[l]<experts)
            mask|=uint64_t(1)<<l;
    if(mask) {
        GPU(cudaStreamCreateWithFlags(&fill_stream,cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&selected_event,cudaEventDisableTiming));
        GPU(cudaEventCreateWithFlags(&resolved_event,cudaEventDisableTiming));
    }
    CHECK(pos+trial_bytes==budget);
    if(!ahead::mode) demand::start();
    budget_pipeline(fill_stream,selected_event,resolved_event,mask,arena+pos);
    fprintf(stderr,"parallel layer mask: %010llx\n",(unsigned long long)mask);
    fprintf(stderr,"mapped expert bytes: %zu, device: %zu, spill: %zu\n",cold_bytes,pos,cold_bytes-overflow_start);
}

// Enqueued between selection and projection on the same CUDA stream. A
// captured graph must run this callback on each replay. No CUDA calls here.
static void CUDART_CB resolve(void *tag) noexcept try {
    const auto started=std::chrono::steady_clock::now();
    int l=uintptr_t(tag)%layers, rows=uintptr_t(tag)/layers;
    auto &bank=control->bank[l];
    Expert *table=published+l*experts;
    const size_t n=length(l,1);
    CHECK(staging_fixed || rows<=verify_depth+1);
    size_t scratch=staging_fixed ? overflow_start : decode_scratch;
    ++stamp;
    if(staging_fixed) for(auto &f:frequency[l]) f*=.5f;
    int missing[experts], count=0;
    for(int j=0;j<rows*top;j++) {
        int e=routes[l].id[j];
        CHECK(unsigned(e)<experts);
        if(seen[l][e]!=stamp && !bank[e].weights.gate) missing[count++]=e;
        seen[l][e]=stamp;
        if(staging_fixed) frequency[l][e]+=1.f;
    }
    for(int e=0;e<experts;e++) table[e]=bank[e].weights;
    if(staging_fixed) {
        std::sort(missing,missing+count,[&](int a,int b) {
            return frequency[l][a]==frequency[l][b] ? a<b : frequency[l][a]>frequency[l][b];
        });
    } else if(count>1) std::sort(missing,missing+count);
    // Buffered fallback retains the original four-packet read-ahead.
    if(!demand::queue) for(int i=0;i<std::min(count,4);i++)
        if(missing[i]!=ahead::hinted[l]) ahead::advise(l,missing[i]);
    if(!demand::history) ahead::consume(l,count);
    // Current selections stay protected through the down projection.
    // Thus the unselected host candidates and their costs cannot change
    // during this fill. Rank them once for the whole packet queue.
    int victims[experts], available=0, taken=0;
    double cost[experts];
    if(count) for(int v=0;v<experts;v++) {
        const auto &w=bank[v].weights;
        if(!w.gate || on_gpu(w) || seen[l][v]==stamp) continue;
        cost[v]=heat[l][v]+(staging_fixed ? frequency[l][v] :
                             (stamp-seen[l][v]<=4*layers ? 2. : 0.));
        victims[available++]=v;
    }
    int ranked=std::min(available,count);
    std::partial_sort(victims,victims+ranked,victims+available,[&](int a,int b){
        return cost[a]==cost[b] ? a<b : cost[a]<cost[b];
    });
    char *targets[experts];
    int requests=0;
    for(int i=0;i<count;i++) {
        const int e=missing[i];
        const int victim=taken<ranked ? victims[taken] : -1;
        char *dst;
        if(!staging_fixed && borrowed_end+n<=decode_scratch) {
            // Only grow on actual misses. Keep all current rows protected
            // and let subsequent calls evict or promote these slots normally.
            dst=cold+borrowed_end;
            borrowed_end+=n;
            bank[e].weights=entry(l,1,dst);
        } else if(victim>=0 && (!staging_fixed || heat[l][e]+frequency[l][e]>=cost[victim])) {
            taken++;
            dst=const_cast<char *>(bank[victim].weights.gate);
            demand::remember(l*experts+victim,dst,n);
            bank[victim].weights=table[victim]=Expert{};
            bank[e].weights=entry(l,1,dst);
        } else {
            // Large prefill may need every expert at once. The next layer
            // cannot reuse this space until the current down projection ends.
            CHECK(scratch+n<=cold_bytes);
            dst=cold+scratch;
            scratch+=n;
        }
        table[e]=entry(l,1,dst);
        if(demand::recall(l*experts+e,dst,n)) continue;
        missing[requests]=e;
        targets[requests++]=dst;
        fetched+=n; misses++;
    }
    count=requests;
    if(demand::history) ahead::consume(l,count);
    for(int i=0;i<count;) {
        int width=std::min(count-i,demand::width);
        if(demand::fetch(l,width,missing+i,targets+i)) i+=width;
        else {
            read_packet(l,missing[i],targets[i]);
            if(i+4<count) ahead::advise(l,missing[i+4]);
            ++i;
        }
    }
    auto &ns=staging_fixed ? ahead::stats.prompt_wait_ns : ahead::stats.wait_ns;
    ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
} catch(const std::exception &e) {
    fprintf(stderr,"expert fill failed: %s\n",e.what());
    _exit(6);
}

static const Expert *prepare(int l,int rows,const int *ids,const float *w,cudaStream_t stream) {
    CHECK(l>=0 && l<layers && rows>0 && rows<=batch && cold);
    if(!ids) return lookup+l*experts; // pre-selection scheduling hint only
    CHECK(l==visited++ && w);
    if(!budget_trial_active()) {
        GPU(cudaMemcpyAsync(routes[l].id,ids,rows*top*sizeof(int),cudaMemcpyDeviceToHost,stream));
        GPU(cudaMemcpyAsync(routes[l].prob,w,rows*top*sizeof(float),cudaMemcpyDeviceToHost,stream));
    }
    // live_trial publishes the resident lookup once and after every exchange.
    // Skip the per-layer CPU callback and pointer copy on all-resident layers.
    if(!staging_fixed && device_slots[l]+host_slots[l]==experts)
        return lookup+l*experts;
    void *tag=reinterpret_cast<void *>(uintptr_t(rows*layers+l));
    if(staging_fixed && rows>4) {
        // Prompt graphs are not captured. A repeated packet is cheaper to
        // upload once than to read through PCIe for every selected row.
        GPU(cudaStreamSynchronize(stream));
        resolve(tag);
        size_t pos=state[layers-1].end, n=length(l,1);
        int uses[experts]={}, order[experts];
        for(int j=0;j<rows*top;j++) uses[routes[l].id[j]]++;
        for(int e=0;e<experts;e++) order[e]=e;
        std::sort(order,order+experts,[&](int a,int b){return uses[a]>uses[b];});
        for(int e:order) {
            if(uses[e]<2 || pos+n>budget) break;
            auto &w=published[l*experts+e];
            if(on_gpu(w)) continue;
            GPU(cudaMemcpyAsync(arena+pos,w.gate,n,cudaMemcpyHostToDevice,stream));
            w=entry(l,1,arena+pos);
            pos+=n;
        }
    } else GPU(cudaLaunchHostFunc(stream,resolve,tag));
    // The split path copies the updated pointers on the compute stream
    // once both the old-table readers and this callback have finished.
    if(fill_stream && stream==fill_stream) return published+l*experts;
    GPU(cudaMemcpyAsync(lookup+l*experts,published+l*experts,experts*sizeof(Expert),cudaMemcpyHostToDevice,stream));
    return lookup+l*experts;
}
