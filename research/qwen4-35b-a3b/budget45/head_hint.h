// Only an I/O suggestion. The ordinary reader still checks every row tag.
static const llama_model_qwen4exp * hint_model;
static std::vector<uint64_t> hint_prefix;
extern "C" void prefetch_next(void * data) {
    auto * model = hint_model;
    if (!model || hint_prefix.empty()) return;
    const auto & p = model->hparams;
    const auto & r = model->mosaic_mtp.reader;
    if (r.fd < 0) return;
    uint64_t now = uint64_t(*static_cast<int *>(data)) * p.ple_layer_multipliers[0];
    std::lock_guard<std::mutex> guard(r.lock);
    for (size_t i = 0; i < hint_prefix.size(); ++i) {
        int64_t row = ((now ^ hint_prefix[i]) % p.ple_head_vocab_sizes[i]) + p.ple_head_offsets[i];
        if (row >= 0 && row < r.n && r.tags[size_t(row)%r.slots] != row &&
            r.hot_tags[(uint32_t(row)*0x9e3779b9u)>>19] != row)
            (void) posix_fadvise(r.fd, r.offset+size_t(row)*r.bytes, r.bytes, POSIX_FADV_WILLNEED);
    }
}
