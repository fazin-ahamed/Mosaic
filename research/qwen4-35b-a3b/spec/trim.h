
// Called on the inference thread, never from a CUDA callback. A retile can
// exchange expert IDs, so classify every packet by its current address.
extern "C" int live_trim_cache() try {
    if(!split_bank) return 0;
    // During prefill the Python runner can call here only between complete
    // chunks. No verifier transaction or borrowed spill can span that gap.
    CHECK(fixed_native && !pending && staging_fixed==prompt && !ahead::mode);
    if(staging_fixed) CHECK(borrowed_end==overflow_start);
    GPU(cudaDeviceSynchronize());
    reset_spill();
    for(int l=0;l<layers;l++) {
        int kept_host=0, kept_device=0;
        for(auto &entry:control->bank[l]) {
            auto &w=entry.weights;
            if(!w.gate) continue;
            if(on_gpu(w)) { ++kept_device; continue; }
            const size_t offset=uintptr_t(w.gate)-uintptr_t(cold);
            CHECK(offset<overflow_start && length(l,1)<=overflow_start-offset);
            if(offset>=core_end) w=Expert{};
            else {
                CHECK(length(l,1)<=core_end-offset);
                ++kept_host;
            }
        }
        CHECK(kept_host==core_slots[l] && kept_device==device_slots[l]);
        host_slots[l]=kept_host;
    }
    // Retire stale pointers before dropping any page, then republish the
    // core for graph readers that run before the next fill callback.
    memset(published,0,layers*experts*sizeof(Expert));
    GPU(cudaMemset(lookup,0,layers*experts*sizeof(Expert)));
    GPU(cudaDeviceSynchronize());
    GPU(cudaHostUnregister(cold));
    registered=false;
    split_bank=false;
    CHECK(madvise(cold+core_bytes,cold_bytes-core_bytes,MADV_DONTNEED)==0);
    cold_bytes=core_bytes;
    overflow_start=borrowed_end=core_end;
    GPU(cudaHostRegister(cold,cold_bytes,cudaHostRegisterMapped));
    registered=true;
    void *mapped=nullptr;
    GPU(cudaHostGetDevicePointer(&mapped,cold,0));
    CHECK(mapped==cold);
    frozen_table();
    reset_spill();
    return 1;
} END_CATCH
