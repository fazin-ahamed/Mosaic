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
static int64_t offsets[layers][3]={{0, 16384+47, 36864+177}};
static uint64_t expert_reads;
static int gu(int) { return 1; }
static int down(int) { return 2; }
static size_t length(int,int) { return 16384; }
#define CHECK assert
#include "demand.h"

int main() {
    using namespace demand;
    char path[]="packets-XXXXXX";
    fd=mkstemp(path);
    assert(fd>=0);
    unlink(path);
    char data[18*4096];
    for(size_t i=0;i<sizeof(data);++i) data[i]=char((i/149+i)%251);
    assert(write(fd,data,sizeof(data))==sizeof(data));
    alignas(4096) char bytes[4][16384]={};
    char *out[]={bytes[0],bytes[1],bytes[2],bytes[3]};
    int ids[]={3,0,2,1};
    start();
    if(queue) {
        assert(fetch(0,4,ids,out));
        assert(expert_reads==sizeof(bytes) && completed==12);
        for(int i=0;i<4;i++) for(int m=0;m<3;m++) {
            int size=m==2 ? 8192 : 4096;
            assert(!memcmp(out[i]+4096*m,data+offsets[0][m]+ids[i]*size,size));
        }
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
