// One block per projection. Same-stream MMQ sees only completely copied slots.
static __global__ void mosaic_seed(mosaic_entry e,const int *ids,int pitch,int nt,bool refresh){
    auto *m=e.map;
    const int t=threadIdx.x;
    __shared__ int scores[256],selected[256],missing[256],free_slot[128],skip;
    if(!t){
        skip=m->ready && !refresh;
        m->seeding=!skip;
    }
    scores[t]=0;
    __syncthreads();
    if(skip)return;
    for(int j=t;j<nt*8;j+=256){
        const int id=ids[j/8*pitch+j%8];
        if(unsigned(id)<256)atomicAdd(scores+id,1);
    }
    __syncthreads();
    m->uses[t]=scores[t];
    const int resident=m->slot[t];
    if(refresh){
        // Decay historical counts. Only an active miss may cause a transfer.
        const unsigned h=m->heat[t]/2+scores[t];
        m->heat[t]=h;
        scores[t]=(scores[t] || resident)?int(2*h)+(resident!=0):0;
        // Never evict a row about to be read by this group just to fetch it again.
        if(e.retain && resident && m->uses[t])scores[t]+=1<<24;
    }
    __syncthreads();
    const int score=scores[t];
    int rank=0;
    if(score)for(int j=0;j<256;j++)
        rank+=scores[j]>score || (scores[j]==score && j<t);
    selected[t]=score && rank<e.capacity;
    missing[t]=selected[t] && !resident;
    __syncthreads();
    if(t<e.capacity){
        const int id=m->owners[t]-1;
        free_slot[t]=id<0 || !selected[id];
        m->dirty[t]=0;
    }
    __syncthreads();
    if(missing[t]){
        // Stable slots avoid copying survivors on a rank change.
        int slot=rank;
        if(refresh){
            int nth=0;
            for(int i=0;i<t;i++)nth+=missing[i];
            for(slot=0;slot<e.capacity;++slot)if(free_slot[slot] && nth--==0)break;
            if(slot==e.capacity)return; // Fall through to the immutable source.
        }
        const int old=m->owners[slot]-1;
        if(old>=0){m->pointers[old]=nullptr;m->slot[old]=0;}
        m->owners[slot]=t+1;
        m->expires[slot]=0;
        m->slot[t]=slot+1;
        m->pointers[t]=(const char *)e.rows+slot*e.stride;
        m->dirty[slot]=1;
        atomicAdd(&m->seeded,1);
    }
    if(!t)m->ready=1;
}
static __global__ void mosaic_seed_copy(mosaic_entry e){
    const int slot=blockIdx.y;
    if(!e.map->seeding || !e.map->dirty[slot])return;
    const int id=e.map->owners[slot]-1;
    if(id<0)return;
    const size_t width=e.stride/sizeof(uint4);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<width;j+=blockDim.x*gridDim.x)
        ((uint4 *)e.rows)[slot*width+j]=((const uint4 *)e.origin)[id*width+j];
}

// This table belongs to one MMQ call. No persistent tag can point to its pool memory.
static __global__ void mosaic_bulk_copy(mosaic_entry e, char *storage, unsigned direct_limit) {
    const unsigned id=blockIdx.y;
    const unsigned uses=e.map->uses[id];
    auto table=reinterpret_cast<const char **>(storage);
    const int slot=e.map->slot[id]-1;
    const auto *staged=mosaic_staged(e,id);
    if(uses && slot<0 && staged){
        if(!blockIdx.x && !threadIdx.x)table[id]=reinterpret_cast<const char *>(staged);
        return;
    }
    // A cold single-tile row has no later column tile to amortize a scratch write.
    if(!uses || (slot<0 && uses<=direct_limit)){
        if(!blockIdx.x && !threadIdx.x)table[id]=nullptr;
        return;
    }
    unsigned index=id;
    if(slot<0 && direct_limit){
        // Same rank on every stripe. Count even prefetched rows to keep offsets stable.
        unsigned count=0;
        for(unsigned k=threadIdx.x%32;k<id;k+=32)
            count+=e.map->uses[k]>direct_limit;
        index=__reduce_add_sync(0xffffffff,count);
    }
    char *dst=slot>=0 ? reinterpret_cast<char *>(e.rows)+slot*e.stride
                      : storage+256*sizeof(const char *)+index*e.stride;
    if(!blockIdx.x && !threadIdx.x)table[id]=dst;
    if(slot>=0 && !e.map->dirty[slot])return;
    const auto *src=mosaic_read(e,id);
    for(size_t j=blockIdx.x*blockDim.x+threadIdx.x;j<e.stride/sizeof(uint4);j+=blockDim.x*gridDim.x)
        reinterpret_cast<uint4 *>(dst)[j]=src[j];
}
