// Host control for a single CUDA stream. All offsets are absolute byte offsets
// in the same arena. A layer can never borrow space from another during decode.
struct Layer {
    int level[experts]{};
    size_t pos[experts]{}, begin=0, end=0, used=0;
    double mass[experts]{}, debt[experts]{};
    Expert table[experts]{};
};
static Layer state[layers];
#include "mapped.h"
static bool admitting;
static bool block_commit;
static bool refresh_table;
static double doubt, factor;
static int origin, step_number;
static uint64_t reads, moved, admissions;
static unsigned char selected[layers][top];

static void validate_routes(int l) {
    double sum=0;
    bool seen[experts]{};
    for(int j=0;j<top;j++){
        int e=routes[l].id[j];
        float w=routes[l].prob[j];
        CHECK(e>=0 && e<experts && !seen[e] && w>=0 && w<=1);
        seen[e]=true; sum+=w;
    }
    CHECK(std::abs(sum-1.)<1e-5);
}
static bool missing(int l,int j) {
    const Layer &s=state[l];
    int e=routes[l].id[j];
    double w=routes[l].prob[j];
    return !s.level[e] && (full_routes || s.debt[e]+w*w*doubt>.004);
}
static bool needs_replay() {
    bool hit=false;
    for(int l=0;l<layers;l++){
        validate_routes(l);
        for(int j=0;j<top;j++) hit|=missing(l,j);
    }
    return hit;
}
static void load_ship(int l,int e,char *buf){
    size_t g=gu(l)*4096,d=down(l)*4096;
    read_at(fd,buf,g,offsets[l][0]+g*e);
    read_at(fd,buf+g,g,offsets[l][1]+g*e);
    read_at(fd,buf+2*g,d,offsets[l][2]+d*e);
}
static size_t allocate(int l,cudaStream_t stream){
    Layer &s=state[l];
    const size_t need=length(l,1);
    CHECK(s.used+need<=s.end-s.begin);
    std::vector<int> order;
    for(int e=0;e<experts;e++) if(s.level[e]) order.push_back(e);
    std::sort(order.begin(),order.end(),[&](int a,int b){return s.pos[a]<s.pos[b];});
    size_t p=s.begin;
    for(int e:order){
        CHECK(p<=s.pos[e]);
        if(s.pos[e]-p>=need) return p;
        p=s.pos[e]+length(l,s.level[e]);
    }
    if(s.end-p>=need) return p;
    // A promoted expert can leave a fractional hole. Move downward in
    // non-overlapping chunks to consolidate holes without a second bank.
    p=s.begin;
    for(int e:order){
        size_t n=length(l,s.level[e]), old=s.pos[e];
        if(old-p>=need) break;
        if(old!=p){
            for(size_t j=0;j<n;){
                size_t bytes=std::min(n-j,old-p);
                GPU(cudaMemcpyAsync(arena+p+j,arena+old+j,bytes,cudaMemcpyDeviceToDevice,stream));
                j+=bytes;
            }
            moved+=n; s.pos[e]=p; s.table[e]=entry(l,s.level[e],arena+p);
        }
        p+=n;
    }
    CHECK(p+need<=s.end);
    return p;
}
static void apply(int l,cudaStream_t stream) {
    Layer &s=state[l];
    validate_routes(l);
    bool active[experts]{};
    int count=0, add[top];
    for(int j=0;j<top;j++){
        const int e=routes[l].id[j];
        double w=routes[l].prob[j];
        active[e]=true;
        if(missing(l,j)){
            CHECK(admitting);
            add[count++]=e;
            s.debt[e]=0.;
        } else if(!s.level[e]) s.debt[e]+=w*w*doubt;
        s.mass[e]+=w*w*factor;
    }
    const size_t bytes=length(l,1);
    if(cold) std::fill_n(exchanged,top,-1);
    if(independent && !block_commit) place_native(l,active,factor*factor);
    int evictions=0;
    const size_t capacity=independent ? logical_capacity[l] : s.end-s.begin;
    while(s.used+count*bytes>capacity){
        int victim=-1;
        double best=INFINITY;
        for(int e=0;e<experts;e++) if(s.level[e] && !active[e]){
            if(pinned_promotions && s.level[e]>1) continue;
            double score=s.mass[e]/length(l,s.level[e]);
            if(score<best) {victim=e; best=score;}
        }
        CHECK(victim>=0);
        if(cold){
            CHECK(evictions<count);
            if(block_commit && s.level[victim]>1) refresh_table=true;
            if(!independent || s.level[victim]>1)
                exchange_victim(l,victim,add[evictions],s.level[victim]);
            evictions++;
        }
        s.used-=length(l,s.level[victim]);
        s.level[victim]=0;
        s.table[victim]={};
    }
    for(int j=0;j<count;j++){
        const int e=add[j];
        if(cold){ s.level[e]=1; s.used+=bytes; reads+=bytes; admissions++; continue; }
        size_t p=allocate(l,stream);
        char *buf=stage+j*bytes;
        load_ship(l,e,buf);
        GPU(cudaMemcpyAsync(arena+p,buf,bytes,cudaMemcpyHostToDevice,stream));
        s.pos[e]=p; s.level[e]=1; s.used+=bytes;
        s.table[e]=entry(l,1,arena+p);
        reads+=bytes; admissions++;
    }
    if(!cold && count) GPU(cudaMemcpyAsync(lookup+l*experts,s.table,sizeof(s.table),cudaMemcpyHostToDevice,stream));
    for(int j=0;j<top;j++){
        selected[l][j]=s.level[routes[l].id[j]];
        if(cold && !block_commit) {
            CHECK((selected[l][j]>0)==control->result[l].used[j]);
            CHECK(exchanged[j]==control->result[l].exchanged[j]);
        }
    }
}
static size_t install(const int *levels,const double *mass,const int64_t *pack_offsets) {
    size_t p=0;
    for(int l=0;l<layers;l++){
        Layer &s=state[l];
        s=Layer{};
        s.begin=p;
        size_t start=p;
        for(int e=0;e<experts;e++){
            int i=l*experts+e, q=levels[i];
            CHECK(q>=0 && q<=3 && std::isfinite(mass[i]) && mass[i]>=0.);
            s.mass[e]=mass[i];
            if(!q) continue;
            size_t bytes=length(l,q);
            CHECK(p+bytes<=budget && bytes<=stage_cap);
            if(p-start+bytes>stage_cap){
                GPU(cudaMemcpy(arena+start,stage,p-start,cudaMemcpyHostToDevice));
                start=p;
            }
            char *buf=stage+(p-start);
            if(q==1) load_ship(l,e,buf);
            else read_at(packed,buf,bytes,pack_offsets[i]);
            s.table[e]=entry(l,q,arena+p);
            s.pos[e]=p; s.level[e]=q; s.used+=bytes; p+=bytes;
        }
        s.end=p;
        CHECK(s.used>=top*length(l,1));
        GPU(cudaMemcpy(arena+start,stage,p-start,cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(lookup+l*experts,s.table,sizeof(s.table),cudaMemcpyHostToDevice));
    }
    step_number=origin=0; admitting=false;
    reads=admissions=moved=0;
    return p;
}
