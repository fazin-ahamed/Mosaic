// Compile with llama.cpp ggml/include on the include path.
#include "runtime/row-reader.h"
#include <cassert>
#include <algorithm>
#include <array>
#include <random>

// Independent list implementation. Empty ways are represented by -1.
// Stress collisions and check that each set belongs to a single lane.
static void check_policy(mosaic_reader::policy mode) {
    mosaic_reader reader;
    reader.replacement=mode;
    reader.tags.assign(8192,-1);
    reader.packed_next.resize(4096);
    std::array<std::vector<int32_t>,1024> sets;
    std::array<size_t,1024> protected_size{};
    for (auto & s : sets) s.assign(8,-1);
    std::mt19937 gen(7201);
    for (int i=0; i<200000; ++i) {
        size_t hash=gen();
        auto index=hash%sets.size();
        auto & s=sets[index];
        auto & n=protected_size[index];
        int32_t id=int32_t(index*16+gen()%12);
        auto it=std::find(s.begin(),s.end(),id);
        const bool hit=it!=s.end();
        size_t pos=reader.packed_slot(hash,id);
        assert(pos/8==index && ((pos/8>>5)&3)==((hash>>5)&3));
        assert((reader.tags[pos]==id)==hit);
        if (hit) {
            if (mode==mosaic_reader::policy::segmented8 && size_t(it-s.begin())>=n && n<6) ++n;
            s.erase(it);
            s.insert(s.begin(),id);
        } else {
            assert(reader.tags[pos]==s.back());
            s.pop_back();
            s.insert(s.begin()+n,id);
        }
        reader.tags[pos]=id;
    }
}

int main() {
    std::vector<int32_t> tags(8,-1);
    std::vector<uint8_t> next(4);
    auto access=[&](size_t hash,int32_t id) {
        auto slot=mosaic_reader::select_way(tags,next,hash,id);
        tags[slot]=id;
        return slot;
    };
    assert(access(2,10)==2);
    assert(access(6,20)==6);
    assert(access(6,10)==2);
    assert(access(2,30)==6);
    assert(access(2,40)==2);
    assert(tags[6]==30 && tags[2]==40);
    check_policy(mosaic_reader::policy::lru8);
    check_policy(mosaic_reader::policy::segmented8);
}
