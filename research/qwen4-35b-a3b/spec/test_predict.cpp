// Exercise the same predictor with fake mappings and no checkpoint, GPU or I/O.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <unistd.h>
constexpr int layers=40, experts=256, top=8, batch=128;
static bool staging_fixed;
static int fd, model, device_slots[layers], host_slots[layers];
static uint64_t seen[layers][experts], stamp=2, offsets[layers][3];
struct Route { int id[batch*top]; };
static Route routes[layers];
struct Packet { struct { const char *gate; } weights; };
struct Bank { Packet bank[layers][experts]; };
static Bank data;
static Bank *control=&data;
static int gu(int) { return 66; }
static int down(int) { return 74; }
static size_t length(int,int) { return 206*4096; }
static int calls;
static int fake_hint(int,uint64_t,size_t,int) { ++calls; return 0; }
#define POSIX_FADV_WILLNEED 0
#define posix_fadvise fake_hint
#define CHECK assert
#include "predict.h"

int main() {
    using namespace ahead;
    for(auto &r:routes) for(int j=0;j<top;j++) r.id[j]=10+j;
    const int block[]={53,91};
    reset();
    ahead::begin(block,2);
    assert(!calls);
    // Only the first row commits. A discarded draft proposal stays unknown.
    record(block[0],0);
    assert(pattern(91).token==-1);
    record(block[0],0);
    device_slots[0]=host_slots[0]=128;
    data.bank[1][10].weights.gate="cached";
    ahead::begin(block,2);
    assert(hinted[0]<0 && hinted[1]==11 && calls==3);
    assert(!data.bank[1][11].weights.gate);
    seen[1][11]=stamp;
    consume(1,1);
    assert(stats.used==1 && stats.issued==2);
    // Wrong guesses spend the limited credit. No stale layer is revisited.
    for(int l=2;l<layers;l++) consume(l,0);
    assert(stats.issued==3 && calls==9 && stats.used==1);
    assert(stats.suggested_bytes-stats.useful_bytes <= (2ull<<20)+stats.missed_bytes/100);
    reset();
    ahead::begin(block,1);
    assert(!stats.issued && previous==-1 && calls==9);
    record(53,0);
    assert(pattern(53).repeated[0]==0);
    record(53,0);
    assert(pattern(53).repeated[0]==255);
    staging_fixed=true;
    const int prompt[]={53,53,53};
    ahead::begin(prompt,3);
    assert(stats.prompt_issued==1 && hinted[1]==11);
    for(int &e:routes[1].id) e=51;
    ++stamp;
    consume(1,1);
    assert(stats.prompt_used==0 && hinted[2]<0);
    staging_fixed=false;
    reset();
    assert(live_prefetch_mode(0)==0);
    ahead::begin(block,1);
    assert(!stats.issued);
    assert(live_prefetch_mode(2)==-1);
}
