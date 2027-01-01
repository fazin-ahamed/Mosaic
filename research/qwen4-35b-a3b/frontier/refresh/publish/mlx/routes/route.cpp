// Single-sequence inference. Every route depends on the previous arena reader.
#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>
#include <mlx/primitives.h>
#include <mlx/backend/cpu/encoder.h>
#include "plane.h"

namespace mx = mlx::core;
namespace nb = nanobind;
using Src = nb::ndarray<nb::numpy, nb::device::cpu, nb::ro>;
using Dst = nb::ndarray<nb::numpy, nb::device::cpu>;
using std::vector;

struct Pool {
    struct Cache {
        std::array<unsigned,256> tag{};
        vector<unsigned> extra;
    };
    vector<Cache> layers;
    vector<Dst> dst;
    vector<unsigned> free;
    unsigned available, reserved=0;
    bool lend;
    Pool(vector<Dst> planes, unsigned capacity, bool elastic)
        : dst(std::move(planes)), available(capacity), lend(elastic) {
        if (capacity < 8 || capacity > 2176 || (dst.size()!=9 && dst.size()!=6))
            throw std::invalid_argument("Invalid Q4 arena");
        for (unsigned i=capacity; i; --i) free.push_back(i-1);
    }
    unsigned allowance(unsigned layer) const {
        const unsigned spare=available-reserved;
        return spare/layers.size()+(layer<spare%layers.size());
    }
    void reserve(unsigned n) {
        if (!lend || reserved==n) return;
        const bool reclaim=n>reserved;
        reserved=n;
        if (!reclaim) return;
        // Executed only after the prior Metal reader. Take back loans before a wider packet.
        for (unsigned i=0;i<layers.size();++i) {
            auto &c=layers[i];
            while (c.extra.size()>allowance(i)) {
                auto &slot=c.tag[c.extra.back()];
                free.push_back(slot-1);
                slot=0;
                c.extra.pop_back();
            }
        }
    }
};

struct Down {
    uint32_t jobs[512];
    unsigned count=0;
};

struct Layer {
    std::shared_ptr<Pool> pool;
    vector<Src> src;
    Plane plane[9];
    unsigned cap, count, index, tick=0;
    std::array<unsigned,256> heat{}, last{};
    std::atomic<size_t> requests{0}, hits{0};

    Layer(std::shared_ptr<Pool> p, vector<Src> in, unsigned slots)
        : pool(std::move(p)), src(std::move(in)), cap(slots) {
        if (!pool || cap>48 || pool->available<cap+8 || src.size()!=9)
            throw std::invalid_argument("Invalid layer capacity");
        count=src[0].ndim()==3 ? src[0].shape(0) : 0;
        if (count<8 || count>256) throw std::invalid_argument("Invalid expert count");
        for (int i=0; i<9; ++i) {
            auto &a=src[i];
            const bool pair=pool->dst.size()==6;
            const size_t factor=pair && i<6 ? 2 : 1;
            auto &b=pool->dst[pair && i>=3 ? i-3 : i];
            const size_t rows=i<6?512:2048, cols=(i<6?2048:512)/(i%3?64:8);
            const auto type=i%3?nb::dtype<uint16_t>():nb::dtype<uint32_t>();
            auto valid=[&](const auto &x, size_t n, size_t height) {
                return x.ndim()==3 && x.shape(0)==n && x.shape(1)==height && x.shape(2)==cols &&
                    x.dtype()==type && x.stride(0)==height*cols && x.stride(1)==cols && x.stride(2)==1;
            };
            if (!valid(a,count,rows) || !valid(b,pool->free.size(),rows*factor))
                throw std::invalid_argument("Unexpected expert plane");
            const size_t bytes=rows*cols*(i%3?2:4);
            const size_t offset=factor==2 && i>=3 ? bytes : 0;
            plane[i]={static_cast<const unsigned char*>(a.data()),static_cast<unsigned char*>(b.data())+offset,bytes,bytes*factor};
        }
        pool->available-=cap;
        index=pool->layers.size();
        pool->layers.emplace_back();
    }

    void fill(const uint32_t *ids, uint32_t *out, size_t n, Down *down) {
        pool->reserve(n);
        auto &cache=pool->layers[index];
        auto &tag=cache.tag;
        unsigned limit=cap+(pool->lend?pool->allowance(index):0);
        std::array<unsigned,256> freq{}, local=tag, rank{};
        unsigned unique=0, cold=0, candidates=0;
        uint32_t scratch[512];
        auto *jobs=down?down->jobs:scratch;
        for (size_t i=0;i<n;i++) {
            if (ids[i]>=count) throw std::out_of_range("Invalid expert ID");
            if (!freq[ids[i]]++) ++unique;
        }
        auto &free=pool->free;
        if (free.size()<unique) throw std::runtime_error("Arena overflow");
        const bool wide=n>=64 || unique>limit;
        ++tick;
        for (unsigned e=0;e<count;e++) {
            if (wide || tick%32==0) heat[e]/=2;
            heat[e]+=freq[e];
            if (freq[e] || tag[e]) rank[candidates++]=e;
            if (freq[e] && !tag[e]) {
                local[e]=free.back()+1;
                free.pop_back();
                jobs[2*cold]=e;
                jobs[2*cold+1]=local[e]-1;
                ++cold;
            }
        }
        auto better=[&](unsigned a,unsigned b) {
            if (wide) {
                if (heat[a]!=heat[b]) return heat[a]>heat[b];
                if (!!tag[a]!=!!tag[b]) return !!tag[a];
            } else {
                if (!!freq[a]!=!!freq[b]) return !!freq[a];
                auto score=[&](unsigned e) {return last[e]+8*heat[e];};
                if (score(a)!=score(b)) return score(a)>score(b);
                if (last[a]!=last[b]) return last[a]>last[b];
            }
            return a<b;
        };
        if (pool->lend) {
            std::partial_sort(rank.begin(),rank.begin()+std::min(limit,candidates),rank.begin()+candidates,better);
            cache.extra.clear();
        } else if (candidates>cap)
            std::nth_element(rank.begin(),rank.begin()+cap,rank.begin()+candidates,better);
        for (unsigned i=0;i<candidates;i++) {
            unsigned e=rank[i];
            if (i<limit) {
                if (i>=cap) cache.extra.push_back(e);
                if ((!wide && freq[e]) || !tag[e]) last[e]=tick;
                tag[e]=local[e];
            } else {
                tag[e]=0;
                free.push_back(local[e]-1);
            }
        }
        if (cold) mosaic_fill_strided(plane,jobs,cold,0,down?2:3);
        if (down) down->count=cold;
        for (size_t i=0;i<n;i++) out[i]=local[ids[i]]-1;
        requests+=unique;
        hits+=unique-cold;
    }
};

struct Route final : mx::Primitive {
    std::shared_ptr<Layer> layer;
    std::shared_ptr<Down> pending;
    bool finish;
    explicit Route(std::shared_ptr<Layer> l, std::shared_ptr<Down> d={}, bool last=false)
        : Primitive(mx::default_stream(mx::Device::cpu)), layer(std::move(l)), pending(std::move(d)), finish(last) {}
    const char *name() const override {return "MosaicRoute";}
    void eval_gpu(const vector<mx::array>&,vector<mx::array>&) override {
        throw std::logic_error("Expected CPU route queue");
    }
    void eval_cpu(const vector<mx::array>& in,vector<mx::array>& outputs) override {
        const auto &ids=in[0];
        if (!ids.flags().row_contiguous) throw std::invalid_argument("Noncontiguous routes");
        auto &out=outputs[0];
        out.set_data(mx::allocator::malloc(out.nbytes()));
        auto &enc=mx::cpu::get_command_encoder(stream());
        for (auto &a:in) enc.set_input_array(a);
        enc.set_output_array(out);
        enc.dispatch([l=layer,d=pending,last=finish,i=ids.data<uint32_t>(),o=out.data<uint32_t>(),n=ids.size()] {
            if (!last) return l->fill(i,o,n,d.get());
            if (d->count) mosaic_fill_strided(l->plane,d->jobs,d->count,2,1);
            *o=d->count;
        });
    }
};

NB_MODULE(mosaic_route,m) {
    nb::class_<Pool>(m,"Pool").def(nb::init<vector<Dst>,unsigned,bool>());
    nb::class_<Layer>(m,"Layer")
        .def(nb::init<std::shared_ptr<Pool>,vector<Src>,unsigned>())
        .def_prop_ro("requests",[](const Layer &l){return l.requests.load();})
        .def_prop_ro("hits",[](const Layer &l){return l.hits.load();})
        .def("enqueue",[](std::shared_ptr<Layer> l,const mx::array &ids,const mx::array &previous,bool split) {
            if (ids.dtype()!=mx::uint32 || !ids.size() || ids.size()%8 || ids.size()>l->pool->available)
                throw std::invalid_argument("Expected bounded top-8 routes");
            auto jobs=split?std::make_shared<Down>():nullptr;
            mx::array slots(ids.shape(),mx::uint32,std::make_shared<Route>(l,jobs),{ids,previous});
            if (!split) return nb::make_tuple(slots,nb::none());
            // Slots release the up/gate readers. Only down has to wait for this second task.
            mx::array ready(mx::Shape{1},mx::uint32,std::make_shared<Route>(l,jobs,true),{slots});
            return nb::make_tuple(slots,ready);
        });
}
