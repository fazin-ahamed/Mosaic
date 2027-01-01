"""Run from the multicast folder with nvcc and an sm_86 GPU."""
from pathlib import Path
import subprocess,tempfile
here=Path(__file__).resolve().parent
kernels=(here/'multicast.cuh').read_text()
src=(here/'ahead.cuh').read_text()+(here/'seed.cuh').read_text()+kernels.split('static __device__')[0]
src+=kernels[kernels.index('static __global__ void mosaic_check_rows'):kernels.index('// The sm_86 build')]
pair=(here/'pair.inc').read_text()
src+=pair[pair.index('static __global__ void mosaic_pack_pair'):pair.index('static __global__ void mosaic_finish_pair')]
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'test.cu'
    path.write_text('''
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <cstring>
struct mosaic_map { const char *pointers[256]; int seeding,seeded,slot[256],counts[256],owners[128],ready,seen,jobs,hits,lookups; unsigned recent[256],uses[256],heat[256],dirty[128],epoch,expires[128],groups[32]; int location[32]; unsigned long long favor,demand,misses,bypassed; };
struct mosaic_entry { mosaic_map *map; int capacity; bool priority,bypass; const void *origin; unsigned char *rows; size_t stride; bool seed,retain; struct mosaic_ahead *ahead; };
struct entry {const void *origin;};
struct block_q8_1 {unsigned char raw[36];};
struct alignas(16) mosaic_pair_input {int slot,expert,pad[2];uint4 x[144];};
static entry mosaic_host[128]={};
static __constant__ entry mosaic_table[128];
'''+(here/'lookup.cuh').read_text()+src+'''
__global__ void lookup_probe(int *keys){
    int t=threadIdx.x;
    keys[t]=mosaic_key(reinterpret_cast<void *>((uintptr_t(127)+128*t)<<26));
}
int main(){
    mosaic_map *dev;
    int *ids;
    assert(cudaMalloc(&dev,2*sizeof(*dev))==cudaSuccess);
    assert(cudaMalloc(&ids,48*sizeof(int))==cudaSuccess);
    {
        mosaic_ahead *ahead;
        unsigned char *src,*dst;
        constexpr int stride=303104;
        static_assert(mosaic_bank_bytes(true)<10*1024*1024);
        assert(cudaMalloc(&ahead,mosaic_bank_bytes(true))==cudaSuccess);
        assert(cudaMemset(ahead,0,sizeof(*ahead))==cudaSuccess);
        assert(cudaMalloc(&src,2*stride)==cudaSuccess);
        assert(cudaMalloc(&dst,stride)==cudaSuccess);
        assert(cudaMemset(src,18,stride)==cudaSuccess);
        assert(cudaMemset(src+stride,42,stride)==cudaSuccess);
        mosaic_entry e={dev,16,true,false,src,dst,stride,true,false,ahead};
        mosaic_map layers[2]={};
        layers[1].uses[0]=1;
        layers[1].jobs=1;
        layers[1].groups[0]=1;
        int id=0;
        assert(cudaMemcpy(ids,&id,sizeof(id),cudaMemcpyHostToDevice)==cudaSuccess);
        for(int step=0;step<3;step++){
            layers[0].slot[0]=0;
            assert(cudaMemcpy(dev,layers,sizeof(layers),cudaMemcpyHostToDevice)==cudaSuccess);
            if(step!=1)mosaic_copy_down<<<dim3(8,1),256>>>(e,dev+1,step?ids:nullptr,8,true);
            layers[0].slot[0]=1;
            layers[0].counts[0]=layers[0].jobs=layers[0].groups[0]=1;
            assert(cudaMemcpy(dev,layers,sizeof(layers),cudaMemcpyHostToDevice)==cudaSuccess);
            mosaic_stage_packet<<<dim3(8,1),256>>>(e,ids,8,e);
            unsigned char row[stride];
            assert(cudaMemcpy(row,dst,stride,cudaMemcpyDeviceToHost)==cudaSuccess);
            for(auto b:row)assert(b==(step?42:18));
            e.origin=src+stride; // Same ID from another tensor must miss the tag.
        }
        // Recycle job zero for expert one, then request expert zero from the same tensor.
        e.origin=src;
        id=1;
        assert(cudaMemcpy(ids,&id,sizeof(id),cudaMemcpyHostToDevice)==cudaSuccess);
        mosaic_copy_down<<<dim3(4,1),128>>>(e,dev+1,ids,8,true);
        id=0;
        assert(cudaMemcpy(ids,&id,sizeof(id),cudaMemcpyHostToDevice)==cudaSuccess);
        mosaic_stage_packet<<<dim3(8,1),256>>>(e,ids,8,e);
        unsigned char row[stride];
        assert(cudaMemcpy(row,dst,stride,cudaMemcpyDeviceToHost)==cudaSuccess);
        for(auto b:row)assert(b==18);
        assert(cudaFree(dst)==cudaSuccess && cudaFree(src)==cudaSuccess && cudaFree(ahead)==cudaSuccess);
    }
    for(int t=0;t<3;t++){
        auto *p=reinterpret_cast<void *>((uintptr_t(127)+128*t)<<26);
        const unsigned key=mosaic_key(p);
        assert(key==((127+t)&127));
        mosaic_host[key].origin=p;
    }
    assert(cudaMemcpyToSymbol(mosaic_table,mosaic_host,sizeof(mosaic_host))==cudaSuccess);
    lookup_probe<<<1,4>>>(ids);
    int keys[4];
    assert(cudaMemcpy(keys,ids,sizeof(keys),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int t=0;t<4;t++)assert(keys[t]==((127+t)&127));
    block_q8_1 *v;
    mosaic_pair_input *pkt;
    assert(cudaMalloc(&v,64*4*36)==cudaSuccess);
    assert(cudaMalloc(&pkt,sizeof(*pkt))==cudaSuccess);
    for(int i=0;i<4;i++)assert(cudaMemset(v+64*i,i+1,64*36)==cudaSuccess);
    mosaic_map bank[2]={};
    bank[0].slot[30]=1;
    bank[1].slot[29]=1;
    assert(cudaMemcpy(dev,bank,sizeof(bank),cudaMemcpyHostToDevice)==cudaSuccess);
    for(int n:{8,16,24,32}){
        int routes[48]={};
        for(int i=0;i<n;i++)routes[i/8*12+i%8]=i;
        routes[43]=0;
        assert(cudaMemcpy(ids,routes,sizeof(routes),cudaMemcpyHostToDevice)==cudaSuccess);
        mosaic_pack_pair<<<1,160>>>(pkt,ids,12,n,v,dev,dev+1);
        mosaic_pair_input result;
        assert(cudaMemcpy(&result,pkt,sizeof(result),cudaMemcpyDeviceToHost)==cudaSuccess);
        const int chosen=n==32?28:n==8?-1:n-1;
        assert(result.slot==chosen && result.expert==chosen);
        for(unsigned char c:reinterpret_cast<unsigned char (&)[2304]>(result.x))
            assert(c==(chosen<0?0:chosen/8+1));
    }
    // Compare source and slot bytes, then corrupt one byte and the sign of zero.
    unsigned *bad;
    assert(cudaMalloc(&bad,2*sizeof(unsigned))==cudaSuccess);
    auto *bytes=reinterpret_cast<unsigned char *>(v);
    mosaic_entry probe={dev,32,true,false,v,bytes+4096,16};
    bank[0].owners[0]=31;
    int route=30;
    assert(cudaMemcpy(dev,bank,sizeof(bank),cudaMemcpyHostToDevice)==cudaSuccess);
    assert(cudaMemcpy(ids,&route,sizeof(route),cudaMemcpyHostToDevice)==cudaSuccess);
    assert(cudaMemset(bytes,0,4112)==cudaSuccess);
    for(unsigned corrupt:{0u,1u}){
        assert(cudaMemset(bad,0,8)==cudaSuccess);
        if(corrupt)assert(cudaMemset(bytes+4099,128,1)==cudaSuccess);
        mosaic_check_rows<<<1,32>>>(probe,ids,12,bad);
        mosaic_check_bits<<<1,32>>>((float *)bytes,(float *)(bytes+4096),4,bad+1);
        unsigned result[2];
        assert(cudaMemcpy(result,bad,sizeof(result),cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(result[0]==corrupt && result[1]==corrupt);
    }
    int *prompt;
    int trace[32*12]={};
    for(int i=0;i<32;i++)for(int j=0;j<8;j++)trace[12*i+j]=j<7?j:(i+7);
    assert(cudaMalloc(&prompt,sizeof(trace))==cudaSuccess);
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    assert(cudaMemset(dev,0,sizeof(mosaic_map))==cudaSuccess);
    for(int i=0;i<256;i++)assert(cudaMemset(bytes+i*16,i+1,16)==cudaSuccess);
    probe.seed=true;
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,false);
    mosaic_seed_copy<<<dim3(16,32),256>>>(probe);
    mosaic_map warm;
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(warm.seeded==32 && warm.ready && warm.seeding);
    for(int i=0;i<32;i++)assert(warm.owners[i]==i+1 && warm.slot[i]==i+1);
    assert(cudaMemset(prompt,0,sizeof(trace))==cudaSuccess);
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,false);
    mosaic_seed_copy<<<dim3(16,32),256>>>(probe);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(warm.seeded==32 && !warm.seeding);
    int change[8]={0,1,2,3,4,5,6,100};
    assert(cudaMemcpy(ids,change,sizeof(change),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_plan<<<1,32>>>(probe,ids,8,8,probe,nullptr);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(warm.hits==7 && warm.slot[100]==32 && warm.slot[31]==0);
    assert(!warm.pointers[31] && warm.pointers[100]==(char *)probe.rows+31*16);
    unsigned char mirror[512];
    assert(cudaMemcpy(mirror,probe.rows,512,cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=0;i<512;i++)assert(mirror[i]==1+i/16);
    mosaic_stage_packet<<<dim3(2,8,1),32>>>(probe,ids,8,probe);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(warm.location[7]==32);
    assert(cudaMemcpy(mirror,probe.rows,512,cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=0;i<512;i++)assert(mirror[i]==(i<496?1+i/16:101));
    for(int i=0;i<32;i++)for(int j=0;j<8;j++)trace[12*i+j]=120+j;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    for(int r=0;r<2;r++){
        mosaic_seed<<<1,256>>>(probe,prompt,12,32,true);
        mosaic_seed_copy<<<dim3(16,32),256>>>(probe);
        assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(warm.seeded==40);
        assert(cudaMemcpy(mirror,probe.rows,512,cudaMemcpyDeviceToHost)==cudaSuccess);
        for(int j=120;j<128;j++){
            int slot=warm.slot[j]-1;
            assert(slot>=0 && slot<32 && warm.owners[slot]==j+1 && warm.dirty[slot]==unsigned(!r));
            assert(mirror[16*slot]==j+1);
        }
    }
    // Mixed persistent and transient rows. Released storage cannot own a decode slot.
    char *storage;
    assert(cudaMalloc(&storage,256*(sizeof(char*)+16))==cudaSuccess);
    for(int i=0;i<32;i++)for(int j=0;j<8;j++)trace[12*i+j]=j<4?120+j:i+32*j-96;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,true);
    mosaic_bulk_copy<<<dim3(2,256),32>>>(probe,storage,0);
    const char *lookup[256];
    assert(cudaMemcpy(lookup,storage,sizeof(lookup),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    int bypass=0,hits=0;
    for(int i=0;i<256;i++){
        assert(bool(lookup[i])==(i>=32 && i<160));
        if(!lookup[i])continue;
        if(warm.slot[i]){assert(lookup[i]==warm.pointers[i]);hits++;}
        else{assert(!warm.pointers[i] && lookup[i]==storage+sizeof(lookup)+16*i);bypass++;}
        unsigned char row[16];
        assert(cudaMemcpy(row,lookup[i],16,cudaMemcpyDeviceToHost)==cudaSuccess);
        for(auto b:row)assert(b==i+1);
    }
    assert(hits && bypass);
    for(int i=0;i<256;i++)warm.uses[i]=unsigned(i==15 || i==172 || i==254)*4;
    assert(cudaMemcpy(dev,&warm,sizeof(warm),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_bulk_copy<<<dim3(2,256),128>>>(probe,storage,3);
    assert(cudaMemcpy(lookup,storage,sizeof(lookup),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(lookup[254]==storage+sizeof(lookup)+2*16);
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,true);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    mosaic_bulk_copy<<<dim3(1,256),32>>>(probe,storage,1);
    assert(cudaMemcpy(lookup,storage,sizeof(lookup),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=0;i<256;i++){
        assert(warm.uses[i]==unsigned(i<32 || i>=160?0:i>=120 && i<124?33:1));
        assert(bool(lookup[i])==bool(warm.uses[i] && (warm.slot[i] || warm.uses[i]>1)));
    }
    assert(cudaFree(storage)==cudaSuccess);
    // Full active ring must survive a hotter competing row during prefill.
    probe.retain=true;
    probe.capacity=16;
    assert(cudaMemset(dev,0,sizeof(mosaic_map))==cudaSuccess);
    for(int i=0;i<32;i++)for(int j=0;j<8;j++)trace[12*i+j]=8*(i%2)+j;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,true);
    for(int i=2;i<32;i++)trace[12*i]=100;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_seed<<<1,256>>>(probe,prompt,12,32,true);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(!warm.slot[100] && warm.seeded==16);
    // Hits protect every slot for two packets. A repeated miss then earns a slot.
    for(int i=0;i<16;i++)trace[i/8*12+i%8]=i;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_plan<<<1,32>>>(probe,prompt,12,16,probe,nullptr);
    for(int i=0;i<8;i++)trace[i]=i+16;
    assert(cudaMemcpy(prompt,trace,sizeof(trace),cudaMemcpyHostToDevice)==cudaSuccess);
    mosaic_plan<<<1,32>>>(probe,prompt,12,8,probe,nullptr);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=16;i<24;i++)assert(!warm.slot[i]);
    mosaic_plan<<<1,32>>>(probe,prompt,12,8,probe,nullptr);
    assert(cudaMemcpy(&warm,dev,sizeof(warm),cudaMemcpyDeviceToHost)==cudaSuccess);
    for(int i=16;i<24;i++)assert(warm.slot[i]>0);
    int cases=0;
    for(int mode:{0,1,2,3})for(int cap: {1,8,16,18,24,31,32,33,36,41,48,58,63,64,65,79,83,95,96,127,128}){
        bool priority=mode>0,bypass=mode==2,serial=mode==3;
        if((priority && cap<16) || (!priority && cap>64))continue;
        mosaic_map ref,got;
        memset(&ref,0,sizeof(ref));
        assert(cudaMemset(dev,0,2*sizeof(ref))==cudaSuccess);
        for(int k=0;k<1000;k++){
            int a[48]={},n=serial?8:8*(1+k%4);
            bool used[128]={},seen[256]={};
            for(int j=0;j<n;j++){
                int id=a[j/8*12+j%8]=(k%11==0 || (k%7==0 && j%3==0)?-1:rand()%(k%2?32:256));
                if(id>=0 && ref.slot[id])used[ref.slot[id]-1]=true;
            }
            int omit=-1;
            if(priority && k%2)for(int j=n-1;j>=8;j--){
                int id=a[j/8*12+j%8];
                if(id<0 || ref.slot[id])continue;
                int occurrences=0;
                for(int q=0;q<n;q++)occurrences+=a[q/8*12+q%8]==id;
                if(occurrences==1){omit=j;break;}
            }
            if(priority || cap>=32){
                ref.jobs=0;
                unsigned done=omit<0?0u:1u<<omit;
                for(int pass=0;pass<=(priority?1:0);pass++)for(int j=0;j<n;j++){
                    if(done & (1u<<j))continue;
                    const int id=a[j/8*12+j%8];
                    if(priority && pass!=int(id<0 || ref.slot[id]!=0))continue;
                    unsigned mask=1u<<j;
                    for(int q=j+1;q<n;q++)if(id>=0 && a[q/8*12+q%8]==id)mask|=1u<<q;
                    ref.groups[ref.jobs++]=mask;
                    done|=mask;
                }
                assert(done==(~0u>>(32-n)));
            }
            if(cap>64 || serial)ref.epoch++;
            auto keep=[&](int s){
                if(serial)return bool(ref.owners[s] && unsigned(ref.expires[s]-ref.epoch)<24u);
                return cap>64 ? ref.owners[s] && unsigned(ref.expires[s]-ref.epoch)<4u : bool(ref.favor>>s & 1);
            };
            int free_slots[128],num=0,cursor=0;
            for(int pass=0;pass<=(priority?1:0);pass++){
                for(int s=cap-1;s>=0;s--){
                    int slot=(ref.seen+s)%cap;
                    if(!used[slot] && (!priority || int(keep(slot))==pass))
                        free_slots[num++]=slot;
                }
            }
            unsigned long long favor=0;
            for(int pass=0;pass<=(bypass?1:0);pass++)for(int j=0;j<n;j++){
                int id=a[j/8*12+j%8];
                if(j==omit || id<0 || seen[id])continue;
                bool repeated=false;
                for(int q=j+1;q<n;q++)repeated|=a[q/8*12+q%8]==id;
                bool strong=j<8 || repeated;
                if(bypass && pass==int(strong))continue;
                seen[id]=true;
                bool hit=ref.slot[id]!=0;
                ref.counts[id]=0;
                if(!hit && cursor<num && (!bypass || strong || !keep(free_slots[cursor]))){
                    int slot=free_slots[cursor++];
                    if(ref.owners[slot])ref.slot[ref.owners[slot]-1]=0;
                    ref.owners[slot]=id+1;
                    ref.slot[id]=slot+1;
                    if(priority || cap>=32)ref.seen=slot;
                    ref.counts[id]=1;
                }
                if(priority){
                    ref.demand++;
                    ref.misses+=!hit;
                    ref.bypassed+=!ref.slot[id];
                    ref.lookups++;
                    ref.hits+=hit;
                    assert(ref.slot[id] || cursor==num || (bypass && !strong));
                    ref.location[j]=hit?ref.slot[id]:-ref.slot[id];
                    if(serial && ref.slot[id])ref.expires[ref.slot[id]-1]=ref.epoch+(hit?24u:1u);
                    if(cap>64){
                        if(!serial && ref.slot[id])ref.expires[ref.slot[id]-1]=ref.epoch+(hit?4u:strong?1u:0u);
                    }else if(ref.slot[id] && (hit || strong))favor|=1ull<<(ref.slot[id]-1);
                }
            }
            ref.favor=favor;
            ref.ready=1;
            assert(cudaMemcpy(ids,a,sizeof(a),cudaMemcpyHostToDevice)==cudaSuccess);
            // Last padded element is outside all four route rows.
            assert(cudaMemcpy(ids+47,&omit,sizeof(omit),cudaMemcpyHostToDevice)==cudaSuccess);
            mosaic_plan<<<2,32>>>({dev,cap,priority,bypass},ids,12,n,{dev+1,cap,priority,bypass},k%2?ids+47:nullptr,serial);
            for(int m=0;m<2;m++){
                assert(cudaMemcpy(&got,dev+m,sizeof(got),cudaMemcpyDeviceToHost)==cudaSuccess);
                assert(!memcmp(&ref,&got,sizeof(ref)));
            }
            cases++;
        }
    }
    printf("%d CUDA planner states matched\\n",cases);
}
''')
    subprocess.run(['nvcc','-std=c++17','-arch=sm_86','-O3',path,'-o',path.with_suffix('')],check=True)
    subprocess.run([path.with_suffix('')],check=True)
