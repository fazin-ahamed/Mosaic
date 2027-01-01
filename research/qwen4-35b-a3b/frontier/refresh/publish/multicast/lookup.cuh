static __host__ __device__ inline unsigned mosaic_key(const void * p) {
    unsigned key=(uintptr_t(p)>>26)&127;
    for(unsigned probe=0;probe<128;++probe){
#ifdef __CUDA_ARCH__
        const void *origin=mosaic_table[key].origin;
#else
        const void *origin=mosaic_host[key].origin;
#endif
        if(!origin || origin==p)break;
        key=(key+1)&127;
    }
    return key;
}
