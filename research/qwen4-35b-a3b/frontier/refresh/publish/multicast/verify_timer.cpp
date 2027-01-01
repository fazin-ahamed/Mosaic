#include <cstring>
#include "llama-batch.h"
#include <chrono>
#include <cstdio>
#include <dlfcn.h>
extern "C" int32_t llama_process(llama_context *ctx,llama_process_type type,llama_batch_ext *batch) {
    static auto process=(decltype(&llama_process))dlsym(RTLD_NEXT,"llama_process");
    using clock=std::chrono::steady_clock;
    auto start=clock::now();
    int rc=process(ctx,type,batch);
    llama_synchronize(ctx);
    double ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
    Dl_info info{};
    dladdr(__builtin_return_address(0),&info);
    fprintf(stderr,"TIMED %s %zu %.4f",info.dli_fname && strstr(info.dli_fname,"server")?"target":"other",batch->tokens.size(),ms);

    fprintf(stderr,"\n");
    return rc;
}
