#pragma once
#include "ggml-backend.h"
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <mutex>
#include <future>
#include <cstdlib>
#include <vector>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <fcntl.h>
#endif
#include <cstdio>
#include <atomic>
#include <chrono>

// One immutable table per model. Direct tags always contain the complete row id.
// A small cache of already decoded rows sits in front of the packed row cache.
struct mosaic_reader {
    int fd = -1;
    int64_t n = 0;
    size_t offset = 0, bytes = 0;
    static constexpr size_t width = 128;
    static bool desktop() {
        const auto * mode=std::getenv("MOSAIC_DESKTOP");
        return mode && std::strcmp(mode,"1")==0;
    }
    struct decoded { float data[width]; };
    mutable std::vector<decoded> hot;
    mutable std::vector<int32_t> hot_tags, tags;
    mutable std::vector<uint8_t> hot_next, packed_next;
    mutable std::vector<uint64_t> cache;
    mutable std::vector<float> result;
    ggml_to_float_t decode = nullptr;
    mutable std::mutex lock;
    enum class policy { two, lru8, segmented8 };
    policy replacement = policy::two;
    bool adaptive = false, profile = false;
    mutable bool hints = false;
    struct counts {
        size_t hot = 0, packed = 0, rows = 0, calls = 0, advised = 0;
    };
    mutable counts totals;

#if defined(_WIN32)
    // One synchronous file description per lane. Never seek the loader's handle.
    HANDLE lanes[4] = {};
    ~mosaic_reader() {
        for (auto f : lanes) if (f && f!=INVALID_HANDLE_VALUE) CloseHandle(f);
    }
    void check_pressure() const {}
    int read_row(unsigned owner, void * data, size_t len, uint64_t pos) const {
        OVERLAPPED at{};
        at.Offset=DWORD(pos);
        at.OffsetHigh=DWORD(pos>>32);
        DWORD read=0;
        if (!ReadFile(lanes[owner],data,DWORD(len),&read,&at))
            throw std::runtime_error("Windows n-gram row read failed");
        return int(read);
    }
#else
    int direct_fd = -1;
    mutable std::atomic<bool> direct_ok{false};

    bool automatic=false;
    mutable bool bypass=false;
    mutable std::chrono::steady_clock::time_point next_check{};

    // Under the gather lock. Hysteresis avoids changing policy on every token.
    void check_pressure() const {
        if (!automatic || !direct_ok.load(std::memory_order_relaxed)) return;
        auto now=std::chrono::steady_clock::now();
        if (now<next_check) return;
        next_check=now+std::chrono::seconds(2);
        FILE *fp=std::fopen("/proc/meminfo","r");
        if (!fp) return;
        char line[160]; unsigned long long kib;
        while (std::fgets(line,sizeof(line),fp)) {
            if (std::sscanf(line,"MemAvailable: %llu kB",&kib)==1) {
                const auto floor=desktop() ? 4096ULL : 768ULL;
                const bool next=kib < (floor + (bypass ? 768ULL : 0))*1024;
                if (next!=bypass) std::fprintf(stderr,"MSC lookup reads: %s (%llu MiB available)\n",
                                               next ? "direct" : "buffered",kib/1024);
                bypass=next;
                break;
            }
        }
        std::fclose(fp);
    }

    // Separate file description. Never change llama.cpp's shared fd flags.
    void enable_direct() {
#if defined(__linux__) && defined(O_DIRECT)
        char path[64];
        std::snprintf(path,sizeof(path),"/proc/self/fd/%d",fd);
        direct_fd=open(path,O_RDONLY | O_CLOEXEC | O_DIRECT);
        direct_ok.store(direct_fd>=0);
#endif
    }

    ssize_t read_row(unsigned, void * data, size_t len, off_t pos) const {
        if (bypass && direct_ok.load(std::memory_order_relaxed) && len<=4096) {
            // Cache only the packed row. Some rows span two disk pages.
            alignas(4096) unsigned char page[8192];
            const size_t skip=size_t(pos)&4095;
            const auto got=pread(direct_fd,page,skip+len>4096 ? 8192 : 4096,pos-skip);
            if (got>=ssize_t(skip+len)) {
                std::memcpy(data,page+skip,len);
                return ssize_t(len);
            }
            if (got<0 && errno==EINTR) return got;
            direct_ok.store(false,std::memory_order_relaxed);
        }
        return pread(fd,data,len,pos);
    }

    ~mosaic_reader() {
        if (direct_fd>=0) close(direct_fd);
        if (fd>=0) close(fd);
    }

#endif

    void init(int input, size_t base, const ggml_tensor * t) {
        if (fd>=0 || (t->type != GGML_TYPE_IQ4_NL && t->type != GGML_TYPE_Q8_0) ||
            t->ne[0]!=width || !ggml_is_matrix(t) || !ggml_is_contiguous(t) ||
            t->nb[1] != ggml_row_size(t->type,width) || t->nb[1] % sizeof(uint64_t)) {
            throw std::runtime_error("MOSAIC_PLE requires 128-wide IQ4_NL or Q8_0");
        }
        n=t->ne[1];
        offset=base;
        bytes=t->nb[1];
        decode=ggml_get_type_traits(t->type)->to_float;
        if (!decode) throw std::runtime_error("Unsupported embedding decoder");
        // Both masks retain hash bits 19 and 20 used for lane ownership.
        const auto * lean=std::getenv("MOSAIC_LEAN");
        const bool tiny=lean && std::strcmp(lean,"1")==0;
        const size_t slots=tiny ? 8192 : desktop() ? 32768 : 262144;
        const size_t hot_count=tiny ? 512 : desktop() ? 2048 : 8192;
        if (const char * name = std::getenv("MOSAIC_PLE_CACHE")) {
            if (!std::strcmp(name,"lru8")) replacement = policy::lru8;
            else if (!std::strcmp(name,"segmented8")) replacement = policy::segmented8;
            else if (std::strcmp(name,"two")) throw std::runtime_error("Unknown MOSAIC_PLE_CACHE");
        }
        const auto enabled = [](const char * name) {
            const char * v = std::getenv(name);
            return v && !std::strcmp(v,"1");
        };
        profile = enabled("MOSAIC_PLE_STATS");
#if defined(__linux__) || defined(__APPLE__)
        if (const auto * mode=std::getenv("MOSAIC_PLE_AHEAD")) {
            adaptive = !std::strcmp(mode,"auto");
            hints = adaptive || !std::strcmp(mode,"1");
            if (!hints && std::strcmp(mode,"0")) throw std::runtime_error("Unknown MOSAIC_PLE_AHEAD");
        }
#endif
        cache.resize(slots*bytes/sizeof(uint64_t));
        tags.assign(slots,-1);
        hot_next.assign(hot_count/2,0);
        packed_next.assign(slots/2,0);
        hot.resize(hot_count);
        hot_tags.assign(hot_count,-1);
#if defined(_WIN32)
        const auto original=reinterpret_cast<HANDLE>(_get_osfhandle(input));
        for (auto & f : lanes) {
            f=ReOpenFile(original,GENERIC_READ,FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                         FILE_FLAG_RANDOM_ACCESS);
            if (f==INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot reopen n-gram file");
        }
        fd=input; // Only a readiness marker. The loader owns this descriptor.
#else
        fd=fcntl(input,F_DUPFD_CLOEXEC,0);
        if (fd < 0) throw std::runtime_error("Cannot duplicate n-gram file descriptor");
#if defined(__APPLE__)
        (void)fcntl(fd,F_RDAHEAD,0);
#else
        posix_fadvise(fd,offset,n*bytes,POSIX_FADV_RANDOM);
        const char * mode=std::getenv("MSC_DIRECT");
        automatic=mode ? std::strcmp(mode,"auto")==0 : std::getenv("MSC_DEMAND")!=nullptr;
        bypass=mode && std::strcmp(mode,"1")==0;
        if (automatic || bypass) enable_direct();
#endif
#endif
    }

    // One byte per set. Both ways and the victim byte belong to the same lane.
    static size_t select_way(const std::vector<int32_t> & ids, std::vector<uint8_t> & next,
                             size_t hash, int32_t row) {
        const size_t half=next.size(), a=hash & (half-1), b=a+half;
        const bool second=ids[a]!=row && (ids[b]==row || (ids[a]>=0 && (ids[b]<0 || next[a])));
        next[a]=!second;
        return second ? b : a;
    }

    // Eight 3-bit way numbers in MRU order and an optional protected-prefix
    // length fit in the same four bytes as four two-way victim flags. Even
    // the smallest cache has 1024 sets, retaining lane bits 5 and 6 of hash.
    size_t packed_slot(size_t hash, int32_t row) const {
        if (replacement == policy::two) return select_way(tags,packed_next,hash,row);
        const size_t set = hash & (tags.size()/8-1);
        auto * state = packed_next.data()+set*4;
        uint32_t order;
        std::memcpy(&order,state,4);
        if (!order) order = 0xfac688u; // ways 0..7, least significant first
        const unsigned keep = order >> 24;
        const size_t base = set*8;
        unsigned rank = 0;
        for (; rank<7; ++rank) {
            if (tags[base+((order>>(rank*3))&7u)]==row) break;
        }
        const unsigned way = (order>>(rank*3))&7u;
        const bool hit = tags[base+way]==row;
        // A new row enters probation. A second touch promotes it and
        // demotes the oldest protected row when six ways are protected.
        const unsigned start = hit ? 0 : keep;
        const unsigned kept = keep + (replacement==policy::segmented8 && hit && rank>=keep && keep<6);
        const uint32_t interval = (1u<<(rank*3))-(1u<<(start*3));
        order = (order & 0xffffffu & ~(interval | (7u<<(rank*3)))) |
                ((order & interval)<<3) | (way<<(start*3)) | (kept<<24);
        std::memcpy(state,&order,4);
        return base+way;
    }

#if defined(__linux__) || defined(__APPLE__)
    // Issue hints only for confirmed input rows from this lane. A hint
    // never fills a slot. The normal tagged demand read remains authoritative.
    bool advise(unsigned owner, bool parallel, int32_t row) const {
        if (row<0 || row>=n) return false;
        const uint32_t key=uint32_t(row)*0x9e3779b9u;
        if (parallel && ((key>>19)&3u)!=owner) return false;
        const size_t h=(key>>19)&(hot_next.size()-1);
        if (hot_tags[h]==row || hot_tags[h+hot_next.size()]==row) return false;
        if (replacement==policy::two) {
            const size_t s=(key>>14)&(packed_next.size()-1);
            if (tags[s]==row || tags[s+packed_next.size()]==row) return false;
        } else {
            const size_t s=((key>>14)&(tags.size()/8-1))*8;
            for (size_t i=s; i<s+8; ++i) if (tags[i]==row) return false;
        }
#if defined(__APPLE__)
        struct radvisory hint{};
        hint.ra_offset=static_cast<off_t>(offset+size_t(row)*bytes);
        hint.ra_count=static_cast<int>(bytes);
        return fcntl(fd,F_RDADVISE,&hint)==0;
#else
        return posix_fadvise(fd,offset+size_t(row)*bytes,bytes,POSIX_FADV_WILLNEED)==0;
#endif
    }
#endif

    void gather(const std::vector<int32_t> & ids, ggml_tensor * dst) const {
        if(fd<0 || dst->type!=GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
           ids.size()*width!=size_t(ggml_nelements(dst)))
            throw std::runtime_error("Invalid embedding destination");
        std::lock_guard<std::mutex> guard(lock);
        check_pressure();
        const bool host=dst->buffer && ggml_backend_buffer_is_host(dst->buffer) && dst->data;
        if (!host) result.resize(ids.size()*width);
        auto * out=host ? static_cast<float *>(dst->data) : result.data();
        // Partition both caches by the same hash field. A row and every
        // alias of its packed or decoded slot are always owned by one lane.
        const bool parallel = ids.size() >= 512 && !std::getenv("MSC_SERIAL");
        counts events[4]{};
        const bool measure = profile || adaptive;
        const auto begin = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto lane = [&](unsigned owner) {
          auto & c = events[owner];
          for (size_t i=0; i<ids.size(); i++) {
#if defined(__linux__) || defined(__APPLE__)
            if (hints && !bypass && i%64==0) {
#if defined(__APPLE__)
                // Don't pay a second syscall for isolated decode misses.
                if (ids.size()-i>=32)
#endif
                for (size_t j=i; j<ids.size() && j<i+64; ++j)
                    c.advised += advise(owner,parallel,ids[j]);
            }
#endif
            const int32_t row=ids[i];
            if (row<0 || row>=n) throw std::runtime_error("Invalid n-gram row");
            const uint32_t key=uint32_t(row)*0x9e3779b9u;
            if (parallel && ((key>>19) & 3u) != owner) continue;
            const auto h=select_way(hot_tags,hot_next,key>>19,row);
            if(hot_tags[h]!=row) {
                const auto slot=packed_slot(key>>14,row);
                auto *data=reinterpret_cast<unsigned char *>(cache.data())+slot*bytes;
                if(tags[slot]!=row) {
                    if (measure) ++c.rows;
                    tags[slot]=-1;
                    for(size_t done=0; done<bytes;) {
                        if (profile) ++c.calls;
                        const auto rc=read_row(owner,data+done,bytes-done,offset+size_t(row)*bytes+done);
                        if (rc<0 && errno==EINTR) continue;
                        if (rc<=0) throw std::runtime_error("n-gram row read failed");
                        done+=rc;
                    }
                    tags[slot]=row;
                } else if (profile) ++c.packed;
#if defined(__AVX2__)
                // Four Q8_0 blocks. Expand the signed bytes directly in registers.
                if (bytes == 136) {
                    for (size_t b=0; b<4; ++b) {
                        const auto * block=data+34*b;
                        ggml_fp16_t scale;
                        std::memcpy(&scale,block,sizeof(scale));
                        auto d=_mm256_set1_ps(ggml_fp16_to_fp32(scale));
                        for (size_t j=0; j<32; j+=8) {
                            auto x=_mm_loadl_epi64(reinterpret_cast<const __m128i *>(block+2+j));
                            auto f=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
                            _mm256_storeu_ps(hot[h].data+32*b+j,_mm256_mul_ps(d,f));
                        }
                    }
                } else
#endif
                {
                    decode(data,hot[h].data,width);
                }
                hot_tags[h]=row;
            } else if (profile) ++c.hot;
            std::memcpy(out+i*width,hot[h].data,width*sizeof(float));
          }
        };
        if (parallel) {
            std::future<void> other[3];
            for(unsigned i=0; i<3; ++i) other[i]=std::async(std::launch::async,lane,i+1);
            lane(0);
            for(auto & job : other) job.get();
        } else {
            lane(0);
        }
        if (measure) {
            const auto us=std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-begin).count();
            counts batch;
            for (const auto & c : events) {
                batch.hot+=c.hot; batch.packed+=c.packed; batch.rows+=c.rows;
                batch.calls+=c.calls; batch.advised+=c.advised;
            }
#if defined(__linux__)
            // Adapt only between gathers under lock. Ignore tiny samples and
            // direct I/O. Separate thresholds avoid toggling near a boundary.
            if (adaptive && !bypass && batch.rows>=4) {
                if (us<=4*int64_t(batch.rows)) hints=false;
                else if (us>=20*int64_t(batch.rows)) hints=true;
            }
#endif
            if (profile) {
                const auto & c=batch;
                totals.hot+=c.hot; totals.packed+=c.packed; totals.rows+=c.rows;
                totals.calls+=c.calls; totals.advised+=c.advised;
                std::fprintf(stderr,"MSC PLE ids=%zu hot=%zu packed=%zu misses=%zu reads=%zu hints=%zu gather_us=%lld\n",
                             ids.size(),c.hot,c.packed,c.rows,c.calls,c.advised,(long long)us);
            }
        }
        if (!host) ggml_backend_tensor_set(dst,result.data(),0,result.size()*sizeof(float));
    }
};
