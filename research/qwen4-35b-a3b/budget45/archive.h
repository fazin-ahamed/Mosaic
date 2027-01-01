// Private Qwen4 build only. The archived sequence was saved by the standard
// decoder. Its convolution rows are [channels][window], with no pending
// tokens. Delta-net rollback stores [window + pending][channels] instead.
static bool read_committed_row(llama_io_read_i &io,ggml_tensor *dst,size_t index,
                               int64_t window,int64_t pending) {
    if(window<=0 || pending<=0 || dst->ne[0]%(window+pending)!=0 ||
       ggml_blck_size(dst->type)!=1 || index>=size_t(dst->ne[1])) return false;
    const size_t channels=dst->ne[0]/(window+pending);
    const size_t bytes=ggml_type_size(dst->type);
    uint64_t size;
    io.read(&size,sizeof(size));
    if(size!=channels*window*bytes || dst->nb[1]!=channels*(window+pending)*bytes) return false;
    std::vector<unsigned char> src(size), row(dst->nb[1],0);
    io.read(src.data(),size);
    for(size_t ch=0;ch<channels;ch++) {
        for(size_t col=0;col<size_t(window);col++) {
            memcpy(row.data()+(col*channels+ch)*bytes,src.data()+(ch*window+col)*bytes,bytes);
        }
    }
    ggml_backend_tensor_set(dst,row.data(),index*row.size(),row.size());
    return true;
}
