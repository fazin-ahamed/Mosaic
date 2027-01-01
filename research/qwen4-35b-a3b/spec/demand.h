// Single verifier stream. Batch independent gate/up/down reads, then wait
// for the complete selected set before the CUDA callback can return.
#include <linux/aio_abi.h>
#include <sys/syscall.h>
namespace demand {
constexpr int width=4, depth=3*width;
constexpr size_t page=4096, capacity=width*(262+3)*page;
static aio_context_t queue;
static int file=-1;
static char *scratch;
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
    file=open(("/proc/self/fd/"+std::to_string(fd)).c_str(),O_RDONLY|O_CLOEXEC|O_DIRECT);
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
    for(int k=0;k<3*n;k++) {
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
    while(sent<3*n) {
        long count=syscall(SYS_io_submit,queue,3*n-sent,list+sent);
        if(count<0 && errno==EINTR) continue;
        if(count<=0) break;
        sent+=count;
    }
    submitted+=sent;
    bool valid=sent==3*n;
    for(int got=0;got<sent;) {
        long count=syscall(SYS_io_getevents,queue,1,sent-got,done,nullptr);
        if(count<0 && errno==EINTR) continue;
        if(count<=0) { valid=false; break; }
        got+=count;
        for(int i=0;i<count;i++) {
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
