// One request, one CUDA stream. Learn only from prefill and live_keep.
// A draft token can ask for a read, never update this history or the bank.
#include <chrono>
namespace ahead {
struct Pattern {
    int token, previous;
    unsigned char ids[layers][top];
    unsigned char repeated[layers];  // bit j: selected on both occurrences
};
static Pattern history[4096];
static int previous, mode=1;
static const Pattern *match[batch];
static bool pair_match[batch];
static int width, hinted[layers];
static uint64_t credit[2];
struct Stats {
    uint64_t issued, used, suggested_bytes, useful_bytes, missed_bytes, wait_ns;
    uint64_t prompt_missed_bytes, prompt_wait_ns, hint_errors;
    uint64_t prompt_issued, prompt_used, prompt_suggested_bytes, prompt_useful_bytes;
};
static Stats stats;
extern "C" int live_prefetch_mode(int m) {
    if(model || m<0 || m>1) return -1;
    mode=m;
    return 0;
}
extern "C" int live_prefetch_stats(Stats *out,size_t bytes) {
    if(!out || bytes!=sizeof(stats)) return -1;
    *out=stats;
    return 0;
}
static void reset() {
    for(auto &p:history) p.token=-1;
    previous=-1;
    std::fill_n(hinted,layers,-1);
    stats={};
    credit[0]=credit[1]=2ull<<20;
}
static Pattern &pattern(int tok) { return history[(uint32_t(tok)*2654435769U)>>20]; }
static void record(int tok,int row) {
    if(!mode) return;
    auto &p=pattern(tok);
    for(int l=0;l<layers;l++) {
        auto &ids=p.ids[l];
        const int *now=routes[l].id+row*top;
        unsigned repeat=0;
        if(p.token==tok)
            for(int j=0;j<top;j++)
                if(std::find(ids,ids+top,now[j])!=ids+top) repeat|=1u<<j;
        p.repeated[l]=repeat;
        std::copy_n(now,top,ids);
    }
    p.token=tok;
    p.previous=previous;
    previous=tok;
}
static void advise(int l,int e) {
    for(int m=0;m<3;m++) {
        const size_t stride=(m==2 ? down(l) : gu(l))*4096;
        if(posix_fadvise(fd,offsets[l][m]+stride*e,stride,POSIX_FADV_WILLNEED))
            stats.hint_errors++;
    }
}
static void predict(int l,int from) {
    // Fully resident layers skip the callback that would consume a hint.
    while(l<layers && device_slots[l]+host_slots[l]==experts) ++l;
    auto &remaining=credit[staging_fixed];
    if(l==layers || remaining<length(l,1)) return;
    int best=-1, score=0;
    int votes[experts]={};
    for(int i=0;i<width;i++) if(const auto *p=match[i]) {
        // Check that this occurrence followed the same route in the
        // previous layer. Never read future or not-yet-published rows.
        if(from>=0) {
            int agree=0;
            const int *r=routes[from].id+i*top;
            for(int e:p->ids[from]) agree+=std::find(r,r+top,e)!=r+top;
            if(agree<(staging_fixed ? 4 : 6)) continue;
        }
        for(int j=0;j<top;j++) {
            const int e=p->ids[l][j];
            if(control->bank[l][e].weights.gate) continue;
            bool repeated=(p->repeated[l]>>j)&1;
            if(!repeated && !pair_match[i]) continue;
            if(!staging_fixed && !pair_match[i] && j>=3) continue;
            int value=1+8*int(pair_match[i])+12*int(repeated)+(top-j);
            if(staging_fixed) {
                if(++votes[e]<3) continue;
                value+=32*votes[e];
            }
            if(value>score) { best=e; score=value; }
        }
    }
    if(best<0) return;
    // At most one outstanding packet, and never evict on a prediction.
    hinted[l]=best;
    remaining-=length(l,1);
    (staging_fixed ? stats.prompt_issued : stats.issued)++;
    (staging_fixed ? stats.prompt_suggested_bytes : stats.suggested_bytes)+=length(l,1);
    advise(l,best);
}
static void begin(const int *tokens,int n) {
    if(!mode) return;
    CHECK(n>=1 && n<=(staging_fixed ? batch : 8));
    width=n;
    for(int i=0;i<n;i++) {
        const auto &p=pattern(tokens[i]);
        match[i]=p.token==tokens[i] ? &p : nullptr;
        pair_match[i]=p.previous==(i ? tokens[i-1] : previous);
    }
    predict(0,-1);
}
static void consume(int l,int count) {
    const size_t bytes=length(l,1);
    (staging_fixed ? stats.prompt_missed_bytes : stats.missed_bytes)+=count*bytes;
    if(!mode || device_slots[l]+host_slots[l]==experts) return;
    // Charge for every hint until confirmed by the real router. Unused
    // predictions cost at most 2 MiB + 1% of demand-missed bytes per phase.
    auto &remaining=credit[staging_fixed];
    remaining+=count*bytes/100;
    const int e=hinted[l];
    if(e>=0 && seen[l][e]==stamp) {
        (staging_fixed ? stats.prompt_used : stats.used)++;
        (staging_fixed ? stats.prompt_useful_bytes : stats.useful_bytes)+=bytes;
        remaining+=bytes;
    }
    hinted[l]=-1;
    predict(l+1,l);
}
}
