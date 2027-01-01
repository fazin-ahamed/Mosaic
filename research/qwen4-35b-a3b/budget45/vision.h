// Optional libmtmd front end. Use shipped experts for all image and text rows.
#include <mtmd.h>
#include <mtmd-helper.h>
static mtmd::context_ptr projector;
extern "C" int live_projector(const char *path) try {
    if(!path) { projector.reset(); return 0; }
    mtmd_helper_log_set([](ggml_log_level level,const char *msg,void*){
        if(level>=GGML_LOG_LEVEL_WARN && level!=GGML_LOG_LEVEL_CONT) fputs(msg,stderr);
    },nullptr);
    auto opts=mtmd_context_params_default();
    opts.n_threads=2;
    opts.warmup=false;
    opts.use_gpu=true;
    projector.reset(mtmd_init_from_file(path,model,opts));
    CHECK(projector && mtmd_support_vision(projector.get()));
    full_routes=true;
    return live_prime();
} END_CATCH

extern "C" int live_media(const char *prefix,const char *suffix,const char **images,
                          int count,int allowance,int *positions) try {
    CHECK(projector && cold && packed<0 && count>=0 && allowance>0);
    if(!prompt) CHECK(live_prime_table()==0);
    std::vector<mtmd::bitmap_ptr> owned;
    std::vector<const mtmd_bitmap *> inputs;
    std::string text(prefix);
    for(int i=0;i<count;i++) {
        auto b=mtmd_helper_bitmap_init_from_file(projector.get(),images[i],false,mtmd_helper_init_opt_default());
        owned.emplace_back(b.bitmap);
        if(b.video_ctx) mtmd_helper_video_free(b.video_ctx);
        CHECK(b.bitmap && !b.video_ctx && !mtmd_bitmap_is_audio(b.bitmap));
        inputs.push_back(b.bitmap);
        text+=mtmd_default_marker();
    }
    text+=suffix;
    mtmd_input_text input{text.c_str(),text.size(),false,true};
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    CHECK(mtmd_tokenize(projector.get(),chunks.get(),&input,inputs.data(),inputs.size())==0);
    size_t image_rows=0;
    for(size_t i=0;i<mtmd_input_chunks_size(chunks.get());i++) {
        const auto *c=mtmd_input_chunks_get(chunks.get(),i);
        if(mtmd_input_chunk_get_type(c)==MTMD_INPUT_CHUNK_TYPE_IMAGE)
            image_rows+=mtmd_input_chunk_get_n_tokens(c);
    }
    CHECK((count==0)==(image_rows==0));
    CHECK(mtmd_helper_get_n_tokens(chunks.get())+allowance<=llama_n_ctx(ctx));
    llama_memory_clear(llama_get_memory(ctx),true);
    llama_pos past=0;
    CHECK(mtmd_helper_eval_chunks(projector.get(),ctx,chunks.get(),0,0,batch,true,&past)==0);
    llama_synchronize(ctx);
    CHECK(visited==layers && past>0 && live_position()==past-1);
    positions[0]=past;
    positions[1]=int(image_rows);
    // Reuse the physical native bank in place. No promotion or replay of a
    // previous request. Only cache location survives the context reset.
    for(auto &s:state) {
        std::fill_n(s.mass,experts,0.);
        std::fill_n(s.debt,experts,0.);
    }
    graph_replays=step_number=origin=0;
    reads=admissions=moved=swap_bytes=0;
    prompt=false;
    publish(false);
    budget_control(device);
    last_logits=llama_get_logits_ith(ctx,-1);
    return winner(last_logits);
} END_CATCH
