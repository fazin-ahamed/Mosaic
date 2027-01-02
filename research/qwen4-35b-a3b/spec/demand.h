// Single verifier stream. Batch independent gate/up/down reads, then wait
// for the complete selected set before the CUDA callback can return.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
namespace demand {
constexpr int width=4, parts=8, depth=parts*width;
constexpr size_t page=4096, capacity=width*(262+3)*page;
static aio_context_t queue;
static int file=-1;
static char *scratch;
// Optional copy of the same expert bytes, stored as one aligned packet each.
static std::string packets;
static int64_t starts[layers];
static uint64_t submitted, completed, extra;
// Unpinned overflow for recently evicted immutable packets. Entries are
// scoped to one open model. Only the regular pinned bank is visible to CUDA.
constexpr size_t slot_bytes=262*page, max_slots=(1024ull<<20)/slot_bytes;
static char *history;
static int positions[layers*experts], keys[max_slots], slots, cursor;
static uint64_t reused;
extern "C" int live_history(size_t bytes) {
    if(history || model || bytes>1024ull<<20) return -1;
    slots=bytes/slot_bytes;
    if(!slots) return 0;
    auto *p=mmap(nullptr,slots*slot_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED) { slots=0; return -1; }
    history=static_cast<char *>(p);
    std::fill_n(positions,layers*experts,-1);
    std::fill_n(keys,slots,-1);
    cursor=0;
    reused=0;
    return 0;
}
static void remember(int key,const char *src,size_t size) {
    if(!history || positions[key]>=0) return;
    if(keys[cursor]>=0) positions[keys[cursor]]=-1;
    positions[key]=cursor;
    keys[cursor]=key;
    memcpy(history+slot_bytes*cursor,src,size);
    cursor=(cursor+1)%slots;
}
static bool recall(int key,char *dst,size_t size) {
    if(!history || positions[key]<0) return false;
    int slot=positions[key];
    CHECK(keys[slot]==key);
    memcpy(dst,history+slot_bytes*slot,size);
    positions[key]=keys[slot]=-1;
    reused+=size;
    return true;
}
extern "C" uint64_t live_history_bytes() { return reused; }
static void reset_history() {
    if(history) munmap(history,slots*slot_bytes);
    history=nullptr;
    slots=0;
    reused=0;
}
extern "C" int live_packets(const char *path,const int64_t *at) {
    if(model || !path || !at) return -1;
    for(int l=0;l<layers;l++) if(at[l]<0 || at[l]%page) return -1;
    packets=path;
    std::copy_n(at,layers,starts);
    return 0;
}
static void stop() {
    if(queue) {
        // Even on error, pending writes must finish before the buffers move.
        if(syscall(SYS_io_destroy,queue)!=0) _exit(6);
        queue=0;
    }
    if(file>=0) close(file);
    if(scratch) munmap(scratch,capacity);
    file=-1;
    scratch=nullptr;
    fprintf(stderr,"expert AIO: %llu submitted, %llu completed, %llu padding bytes\n",
            (unsigned long long)submitted,(unsigned long long)completed,(unsigned long long)extra);
}
static void start() {
    submitted=completed=extra=0;
    file=open(packets.empty() ? ("/proc/self/fd/"+std::to_string(fd)).c_str() : packets.c_str(),
              O_RDONLY|O_CLOEXEC|O_DIRECT);
    if(file<0 || syscall(SYS_io_setup,depth,&queue)!=0) return stop();
    auto *p=mmap(nullptr,capacity,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED) return stop();
    scratch=static_cast<char *>(p);
}
static bool fetch(int l,int n,const int *ids,char *const *out) {
    if(!queue) return false;
    CHECK(n>=1 && n<=width);
    iocb commands[depth]={}, *list[depth];
    io_event done[depth];
    char *dest[depth];
    size_t skip[depth], used=0;
    const size_t gu_bytes=gu(l)*page;
    // A packet needs no padding. Equal parts let the drive read them together.
    const size_t whole=length(l,1), part=(whole/parts+page-1)/page*page;
    const int count=packets.empty() ? 3*n : parts*n;
    if(!packets.empty()) for(int k=0;k<count;k++) {
        const size_t at=part*(k%parts);
        auto &op=commands[k];
        list[k]=&op;
        skip[k]=0;
        op.aio_data=k;
        op.aio_lio_opcode=IOCB_CMD_PREAD;
        op.aio_fildes=file;
        op.aio_offset=starts[l]+int64_t(whole)*ids[k/parts]+at;
        op.aio_nbytes=std::min(part,whole-at);
        op.aio_buf=uintptr_t(out[k/parts]+at);
    } else for(int k=0;k<count;k++) {
        const int m=k%3;
        const size_t size=m==2 ? down(l)*page : gu_bytes;
        const int64_t offset=offsets[l][m]+size*ids[k/3];
        CHECK(offset>=0);
        const size_t prefix=skip[k]=offset%page;
        dest[k]=out[k/3]+gu_bytes*m;
        auto &op=commands[k];
        list[k]=&op;
        op.aio_data=k;
        op.aio_lio_opcode=IOCB_CMD_PREAD;
        op.aio_fildes=file;
        op.aio_offset=offset-prefix;
        op.aio_nbytes=size+(prefix ? page : 0);
        op.aio_buf=uintptr_t(dest[k]);
        if(prefix) {
            CHECK(used+op.aio_nbytes<=capacity);
            op.aio_buf=uintptr_t(scratch+used);
            used+=op.aio_nbytes;
        }
    }
    int sent=0;
    while(sent<count) {
        long put=syscall(SYS_io_submit,queue,count-sent,list+sent);
        if(put<0 && errno==EINTR) continue;
        if(put<=0) break;
        sent+=put;
    }
    submitted+=sent;
    bool valid=sent==count;
    for(int got=0;got<sent;) {
        long ready=syscall(SYS_io_getevents,queue,1,sent-got,done,nullptr);
        if(ready<0 && errno==EINTR) continue;
        if(ready<=0) { valid=false; break; }
        got+=ready;
        for(int i=0;i<ready;i++) {
            const int k=done[i].data;
            CHECK(k>=0 && k<sent);
            const size_t size=commands[k].aio_nbytes-(skip[k] ? page : 0);
            if(done[i].res<int64_t(skip[k]+size) || done[i].res2) valid=false;
            else {
                ++completed;
                extra+=done[i].res-size;
                if(skip[k]) memcpy(dest[k],reinterpret_cast<char *>(commands[k].aio_buf)+skip[k],size);
            }
        }
    }
    // The caller retries the entire batch through the original descriptor.
    if(!valid) { stop(); return false; }
    expert_reads+=n*length(l,1);
    return true;
}
}
