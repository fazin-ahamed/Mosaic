// One ordered execution stream. The packed payload follows this aligned header.
struct alignas(16) mosaic_ahead {
    const void *tag[256];
    unsigned char location[256],owner[256];
};
static constexpr size_t mosaic_bank_bytes(bool compact){
    return sizeof(mosaic_ahead)+(compact?32:256)*303104;
}
static __device__ __forceinline__ uint4 *mosaic_row(mosaic_ahead *a,unsigned slot){
    return reinterpret_cast<uint4 *>(a+1)+slot*(303104/16);
}
static __device__ __forceinline__ const uint4 *mosaic_staged(mosaic_entry e,unsigned id){
    if(!e.ahead || id>=256)return nullptr;
    const unsigned slot=e.ahead->location[id];
    if(e.ahead->tag[slot]!=e.origin || e.ahead->owner[slot]!=id)return nullptr;
    return mosaic_row(e.ahead,slot);
}
static __device__ __forceinline__ const uint4 *mosaic_read(mosaic_entry e,unsigned id){
    if(const auto *p=mosaic_staged(e,id))return p;
    return static_cast<const uint4 *>(e.origin)+id*(e.stride/sizeof(uint4));
}

static __global__ void mosaic_copy_down(mosaic_entry e,const mosaic_map *up,const int *ids,int pitch,bool compact){
    unsigned id=blockIdx.y;
    if(ids){
        if(id>=unsigned(up->jobs))return;
        const int first=__ffs(up->groups[id])-1;
        id=ids[first/8*pitch+first%8];
        if(id>=256)return;
    }else if(compact){
        // Each stripe gets one slot. Other active weights use ordinary MMQ staging.
        unsigned best=0;
        for(unsigned k=blockIdx.y;k<256;k+=32)
            if(!e.map->slot[k] && up->uses[k]>best){id=k;best=up->uses[k];}
        if(!best)return;
    }else if(!up->uses[id])return;
    if(e.map->slot[id])return;
    const unsigned slot=compact?blockIdx.y:id;
    auto *dst=mosaic_row(e.ahead,slot);
    const auto *src=static_cast<const uint4 *>(e.origin)+id*(303104/16);
    for(unsigned j=blockIdx.x*blockDim.x+threadIdx.x;j<303104/16;j+=blockDim.x*gridDim.x)
        dst[j]=src[j];
    // Readers only run after the copy grid joins. A recycled slot invalidates old IDs.
    if(!threadIdx.x && !blockIdx.x){
        e.ahead->location[id]=slot;
        e.ahead->owner[slot]=id;
        e.ahead->tag[slot]=e.origin;
    }
}
