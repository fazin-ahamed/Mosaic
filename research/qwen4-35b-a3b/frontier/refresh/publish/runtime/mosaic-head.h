#pragma once
#include "ggml-cpp.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

// Compact once after model load. Preserve the exact GGUF bytes per selected row.
struct mosaic_head {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * weight = nullptr;
    ggml_tensor * map = nullptr;
    int64_t prefix = 0;

    void init(ggml_tensor * full, const char * count, const char * path) {
        if ((!count || !*count) && (!path || !*path)) return;
        if (!full || !full->buffer || !ggml_is_contiguous(full) || !ggml_is_matrix(full))
            throw std::runtime_error("Mosaic requires a contiguous output head");
        const int64_t vocab = full->ne[1];
        if (count && *count) {
            char * end = nullptr;
            prefix = std::strtoll(count, &end, 10);
            if (*end || prefix < 0 || prefix > vocab)
                throw std::runtime_error("Invalid QWEN4_MTP_VOCAB");
            if (prefix == vocab) prefix = 0;
        }
        if (!path || !*path) return;
        if (prefix) throw std::runtime_error("Choose either QWEN4_MTP_IDS or QWEN4_MTP_VOCAB");
        std::ifstream in(path);
        std::vector<int32_t> ids;
        if (!in) throw std::runtime_error("Cannot open QWEN4_MTP_IDS");
        std::string word;
        while (in >> word) {
            char * end = nullptr;
            const auto id = std::strtoll(word.c_str(), &end, 10);
            if (end != word.c_str()+word.size() || id < 0 || id >= vocab || ids.size() >= size_t(vocab))
                throw std::runtime_error("Invalid QWEN4_MTP_IDS token");
            ids.push_back(int32_t(id));
        }
        std::sort(ids.begin(),ids.end());
        if (in.bad() || ids.empty() || std::adjacent_find(ids.begin(),ids.end()) != ids.end())
            throw std::runtime_error("Unreadable, empty or duplicate draft IDs");
        if (ids.size() == size_t(vocab)) return;
        auto type = ggml_backend_buffer_get_type(full->buffer);
        auto dev = ggml_backend_buft_get_device(type);
        if (type != ggml_backend_cpu_buffer_type() && (!dev || type != ggml_backend_dev_buffer_type(dev)))
            throw std::runtime_error("Mosaic packed rows require a standard, unsplit backend buffer");
        ctx.reset(ggml_init({2*ggml_tensor_overhead(),nullptr,true}));
        if (!ctx) throw std::runtime_error("Mosaic context allocation failed");
        weight = ggml_new_tensor_2d(ctx.get(),full->type,full->ne[0],ids.size());
        map = ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I32,ids.size());
        ggml_set_name(weight,"mosaic.mtp.weight");
        ggml_set_name(map,"mosaic.mtp.ids");
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),type));
        if (!buf) throw std::runtime_error("Mosaic buffer allocation failed");
        ggml_backend_buffer_set_usage(buf.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(map,ids.data(),0,ids.size()*sizeof(int32_t));
        const size_t stride = full->nb[1];
        const size_t chunk = 1024;
        std::vector<unsigned char> src(stride*chunk), dst(stride*chunk);
        size_t i = 0;
        while (i < ids.size()) {
            const int64_t first = ids[i];
            const int64_t n = std::min<int64_t>(chunk,vocab-first);
            ggml_backend_tensor_get(full,src.data(),first*stride,n*stride);
            const size_t begin = i;
            while (i < ids.size() && ids[i] < first+n) {
                std::memcpy(dst.data()+(i-begin)*stride,src.data()+(ids[i]-first)*stride,stride);
                ++i;
            }
            ggml_backend_tensor_set(weight,dst.data(),begin*stride,(i-begin)*stride);
        }
    }

    ggml_tensor * project(ggml_context * c, ggml_tensor * full, ggml_tensor * x) const {
        auto * w = weight ? weight : ggml_view_2d(c,full,full->ne[0],prefix,full->nb[1],0);
        auto * scores = ggml_mul_mat(c,w,x);
        int64_t n = scores->ne[0], rows = scores->ne[1], vocab = full->ne[1];
        auto * out = ggml_fill(c,ggml_new_tensor_2d(c,GGML_TYPE_F32,vocab,rows),-INFINITY);
        if (!map) return ggml_set_2d_inplace(c,out,scores,out->nb[1],0);
        auto * mapped = ggml_set_rows(c,ggml_reshape_3d(c,out,1,vocab,rows),
            ggml_reshape_3d(c,scores,1,n,rows),ggml_reshape_3d(c,map,n,1,1));
        return ggml_reshape_2d(c,mapped,vocab,rows);
    }
};
