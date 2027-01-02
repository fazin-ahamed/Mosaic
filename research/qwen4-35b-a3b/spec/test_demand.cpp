// Exercise the actual direct-read and eviction code without a GPU or model.
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

static constexpr int layers=40, experts=256;
static int fd, model;
static int64_t offsets[layers][3]={{0, 32768+47, 73728+177}};
static uint64_t expert_reads;
static int gu(int) { return 2; }
static int down(int) { return 4; }
static size_t length(int,int) { return 32768; }
#define CHECK assert
#include "demand.h"

int main() {
    using namespace demand;
    char path[]="packets-XXXXXX";
    fd=mkstemp(path);
    assert(fd>=0);
    unlink(path);
    char data[36*4096];
    for(size_t i=0;i<sizeof(data);++i) data[i]=char((i/149+i)%251);
    assert(write(fd,data,sizeof(data))==sizeof(data));
    alignas(4096) char bytes[4][32768]={};
    char *out[]={bytes[0],bytes[1],bytes[2],bytes[3]};
    int ids[]={3,0,2,1};
    start();
    if(queue) {
        assert(fetch(0,4,ids,out));
        assert(expert_reads==sizeof(bytes) && completed==12);
        for(int i=0;i<4;i++) for(int m=0;m<3;m++) {
            int size=m==2 ? 16384 : 8192;
            assert(!memcmp(out[i]+8192*m,data+offsets[0][m]+ids[i]*size,size));
        }
        // The same experts from a packet file, in one piece each.
        stop();
        char side[]="sidecar-XXXXXX";
        int other=mkstemp(side);
        int64_t at[layers]={8192};
        assert(other>=0 && write(other,data,8192)==8192);
        for(int i=0;i<4;i++) for(int m=0;m<3;m++) {
            int size=m==2 ? 16384 : 8192;
            assert(write(other,data+offsets[0][m]+i*size,size)==size);
        }
        assert(live_packets(side,at)==0);
        at[1]=5;
        assert(live_packets(side,at)==-1);
        memset(bytes,0,sizeof(bytes));
        expert_reads=0;
        start();
        assert(fetch(0,4,ids,out) && completed==32 && !extra && expert_reads==sizeof(bytes));
        for(int i=0;i<4;i++) for(int m=0;m<3;m++) {
            int size=m==2 ? 16384 : 8192;
            assert(!memcmp(out[i]+8192*m,data+offsets[0][m]+ids[i]*size,size));
        }
        // A short file must fail the whole batch and leave the original path.
        assert(ftruncate(other,8192+32768*2)==0);
        assert(!fetch(0,4,ids,out) && !queue);
        unlink(side);
        close(other);
        packets.clear();
        start();
        expert_reads=sizeof(bytes);
        assert(ftruncate(fd,4096)==0);
        assert(!fetch(0,4,ids,out) && !queue && expert_reads==sizeof(bytes));
    }
    stop();
    close(fd);
    assert(live_history(2*slot_bytes)==0);
    remember(1,data,16384);
    remember(1,data,16384);
    remember(2,data+16384,16384);
    remember(experts+1,data+32768,16384);
    assert(!recall(1,out[0],16384));
    assert(recall(experts+1,out[0],16384) && !memcmp(out[0],data+32768,16384));
    assert(!recall(experts+1,out[0],16384) && live_history_bytes()==16384);
    reset_history();
    assert(live_history(slot_bytes)==0);
    assert(!recall(2,out[0],16384) && live_history_bytes()==0);
    reset_history();
}
