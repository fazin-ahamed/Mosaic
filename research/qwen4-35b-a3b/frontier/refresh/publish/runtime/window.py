"""Opt-in pinned GGUF prompt reuse, shared by Vulkan, HIP and CUDA."""
from pathlib import Path
import sys

def replace(s,a,b):
    if s.count(a)!=1:raise ValueError(f'Expected pinned source near {a[:64]}')
    return s.replace(a,b)

def cache(s):
    # The native lookup protects every selected slot until the layer completes.
    # Require room for even a worst-case packet, including all 256 experts.
    s=replace(s,'n_tokens > max_batch ||', '''(n_tokens > max_batch && !(std::getenv("MOSAIC_WIDE_MOE") &&
                !cpu_part && n_tokens<=1024 && n_expert_used==8 && l.slot_map->ne[1]==256 &&
                groups[l.ig].n_slots>=256)) ||''')
    s=replace(s,'        uniq.clear();','''        // Count reuse within the current prompt group. Cache priority only.
        const bool wide = n_tokens>32 && n_expert==256 && n_used==8 && std::getenv("MOSAIC_WIDE_MOE");
        uint16_t frequency[256];
        if (wide) std::fill_n(frequency,256,0);
        uniq.clear();''')
    s=replace(s,'            if (seen[ids[i]] != seen_gen) {','''            if (wide) ++frequency[ids[i]];
            if (seen[ids[i]] != seen_gen) {''')
    s=replace(s,'            use(il, key);','''            use(il, key);
            if (wide) {
                // Reward repeated selections, capped so old prompt hits can age out.
                for (int threshold=2; threshold<=16 && threshold<=frequency[e]; threshold*=2)
                    use(il, key);
            }''')
    return '#include <cstdlib>\n'+s

def packed(s):
    # The packed words use the original row stride. The raw history is still
    # needed for arbitrary prefix edits, which can regroup old quartets.
    return '#include <cstdlib>\n'+replace(s,
        '    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);',
        '''    auto * pk = kpool_cache.pooled_storage();
    auto * cells = inp_kpool->pool_cells;
    ggml_tensor * pooled = nullptr;
    if (std::getenv("MOSAIC_WIDE_MOE") && pk->type==GGML_TYPE_Q8_0 &&
            n_idx_h==4 && pk->ne[0]==128 && pk->nb[0]==34 &&
            pk->nb[1]%4==0 && pk->view_offs%4==0 && ggml_is_matrix(pk) && ggml_is_vector(cells)) {
        // Gather exactly 136 bytes/key, avoiding an intermediate 512-byte FP32 key.
        auto * words=ggml_view_2d(ctx0,pk,128,pk->ne[1],pk->nb[1],0);
        words->type=GGML_TYPE_I32;
        words->ne[0]=34;
        words->nb[0]=4;
        auto * selected=ggml_get_rows(ctx0,words,cells);
        GGML_ASSERT(selected->type==GGML_TYPE_I32 && selected->nb[1]==136);
        pooled=ggml_view_2d(ctx0,selected,34,selected->ne[1],136,0);
        pooled->type=pk->type;
        pooled->ne[0]=128;
        pooled->nb[0]=34;
        GGML_ASSERT(ggml_is_contiguous(pooled));
    } else {
        pooled=kpool_cache.gather_pooled(cells);
    }''')

def schedule(s):
    # Downshift only before splitting a whole logical batch. Leave the pinned
    # sequence and recurrent rollback rules in control of actual boundaries.
    anchor='llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {'
    return (Path(__file__).with_name('window-pressure.h').read_text()+'\n'+replace(s,anchor,anchor+'''
    if (n_ubatch>128 && balloc.get_n_tokens()>128 && std::getenv("MOSAIC_WIDE_MOE")) {
        n_ubatch = mosaic_window_batch(n_ubatch);
    }'''))

def install(root,ring=False):
    src=Path(root)/'src'
    edits={'llama-memory-hybrid-idx.cpp':schedule}
    if not ring:
        key='        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;'
        edits.update({'llama-moe-cache.cpp':cache,'models/qwen4exp.cpp':packed,
                      'llama-memory-hybrid-idx.h':lambda h:replace(h,key,key+'\n        ggml_tensor * pooled_storage() const { return pooled; }')})
    results={src/name:fn((src/name).read_text(encoding='utf8')) for name,fn in edits.items()}
    for path,text in results.items():path.write_text(text,encoding='utf8')

if __name__=='__main__':install(sys.argv[1],sys.argv[2:]==['ring'])
