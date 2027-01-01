"""Inspect patch contracts against an unpacked, unmodified d317870 source tree."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from runtime import index_packet,pool_rows,window

root=Path(sys.argv[1])
base=root/'ggml/src'
cuda=index_packet.cuda((base/'ggml-cuda/lightning-indexer.cu').read_text(encoding='utf8'))
packet=cuda.split('void mosaic_index_packet(',1)[1].split('\n}',1)[0]
assert packet.index('start_kv>=n_kv')<packet.index('dequantize_k(k_base')<packet.index('for (int i_batch')
assert packet.count('ggml_cuda_mad(')==4 and '__syncthreads()' not in packet
tiled=cuda.split('void mosaic_query_packet(',1)[1].split('\n}',1)[0]
assert tiled.index('__syncthreads()')<tiled.index('start_kv>=n_kv')
assert 'q_base' not in tiled and tiled.count('ggml_cuda_mad(')==4
assert 'queries[i_batch*N_HEAD+h][i_lane]' in tiled
assert 'MOSAIC_SHORT_GRID' in cuda and 'const dim3 block(32,WARPS_PER_BLOCK)' in cuda
for keys in (1024,1025,4095,8192):
    assert [k for base in range(0,keys,16) for warp in range(4)
            for k in range(base+4*warp,min(keys,base+4*warp+4))]==list(range(keys))
for width in (2,3,4):
    assert sorted(q for warp in range(8) for q in range(warp,4*width,8))==list(range(4*width))
assert 'warp_reduce_sum<WARP_SIZE, true>' in packet and 'i_batch*nbm1' in packet
assert packet.index('ggml_cuda_shfl(score_k[k],0,32)')<packet.index('kv<n_kv')
assert 'K_VECS_PER_WARP==4 || K_VECS_PER_WARP==8' in packet
assert 'start_kv+K_VECS_PER_WARP<=n_kv && !(uintptr_t(out+start_kv)%16)' in packet
assert packet.index('make_float4(score_k[j]')<packet.index('ggml_cuda_shfl(score_k[k],0,32)')
assert '4*WARPS_PER_BLOCK' in cuda and 'grid.x=num_kv_blocks;' in cuda
assert 'grid.y=n_batch;' in cuda and 'candidate[i]!=reference[i]' in cuda
cpu=index_packet.cpu((base/'ggml-cpu/ops.cpp').read_text(encoding='utf8'))
packet=cpu.split('mosaic_packet_enabled()) {',1)[1].split('return;',1)[0]
assert packet.index('for (int ik')<packet.index('k_to_float(k_row')<packet.index('for (int t')
assert '_mm256_cvtepi8_epi32(x)' in packet and 'std::memcmp(reference,k_row_f32' in packet
assert 'nbk0==34' in packet and 'n_tokens>=1' in cpu
assert packet.count('ggml_vec_dot_f32(')==1 and 't*nbm1' in packet
src=(base/'ggml-vulkan/vulkan-shaders/lightning_indexer.comp').read_text(encoding='utf8')
patched=index_packet.vulkan(src)
assert patched.count('(c4 ^ (kl & 31u))')==2 and '(c4 ^ (r & 31u))' in patched
assert {32*r+(c^(r&31)) for c in range(32) for r in range(64)}==set(range(2048))
assert 'if (h != 0u) barrier();' in patched
assert 'if (t < n_tokens) q_tile[r][c4]' in patched and 'if (ik0 + r < n_kv) k_tile' in patched
assert patched.count('barrier();')==src.count('barrier();')
assert '#define Q_ROWS 16' in patched and 'q_tile[Q_ROWS]' in patched and 'w_tile[Q_ROWS]' in patched
for n in range(1,9):
    pack=4 if n<=4 else 1
    assert all(t*pack+h<16 for t in range(n) for h in range(pack))
    assert [(t,h+s) for t in range(n) for h in range(0,4,pack) for s in range(pack)]==[
        (t,h) for t in range(n) for h in range(4)]
assert 'if (t0 + tl + j * TS >= n_tokens) continue;' in patched
assert 'h+=pack_heads' in patched and patched.count('* pack_heads + sub]')==2
assert 'acc[sub]+=float(dot(kv,qv))' in patched and 'score[0]+=max(acc[sub],0.0)' in patched
for n in range(1,9):
    pack=4 if n<=2 else 2 if n<=4 else 1
    for token in range(n):
        rows=[(h+sub,token*pack+sub) for h in range(0,4,pack) for sub in range(pack)]
        assert [h for h,r in rows]==list(range(4))
        assert all(r<8 and r//pack==token and r%pack==h%pack for h,r in rows)
with TemporaryDirectory() as tmp:
    path=Path(tmp)/'src/llama-memory-hybrid-idx.cpp'
    path.parent.mkdir()
    path.write_bytes((root/'src'/path.name).read_bytes())
    pool_rows.install(tmp)
    patched=path.read_text()
    assert 'r=st.first_new' in patched and 'st.first_new=lay.n_pool_real' in patched
    assert 'std::fill(row + p0 + nv, row + n_pool, drop);' in patched
    for name in ('llama-memory-hybrid-idx.h','models/qwen4exp.cpp','llama-moe-cache.cpp'):
        dst=path.parent/name
        dst.parent.mkdir(exist_ok=True)
        dst.write_bytes((root/'src'/name).read_bytes())
    window.install(tmp)
    assert 'mosaic_window_batch(n_ubatch)' in path.read_text()
    cache=(path.parent/'llama-moe-cache.cpp').read_text()
    assert 'groups[l.ig].n_slots>=256' in cache and 'threshold<=frequency[e]' in cache
    model=(path.parent/'models/qwen4exp.cpp').read_text()
    assert 'selected->nb[1]==136' in model and 'pooled=kpool_cache.gather_pooled(cells)' in model

moe=index_packet.cpu_experts((base/'ggml-cpu/ggml-cpu.c').read_text(encoding='utf8'))
section=moe.split('const bool sparse_reset =',1)[1].split('ggml_barrier(params->threadpool);',1)[0]
assert section.index('if (i02 == -1)')<section.index('if (!counts8[i02])')
assert section.index('atomic_current_chunk + i02')<section.index('counts8[i02]++;')
assert '!sparse_reset && cur_a < n_as' in section
assert 'active[++active[0]]' in section and 'sparse_reset ? 257' in section
assert 'sparse_reset ? active[job+1] : job' in moe and 'sparse_reset ? counts8[cur_a]' in moe
