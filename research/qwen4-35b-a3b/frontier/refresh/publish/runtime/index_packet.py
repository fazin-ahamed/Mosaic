"""Reuse each key across short verification packets on pinned llama.cpp d317870."""
from pathlib import Path
import sys
from textwrap import indent

SWITCH="""#include <cstdlib>
#include <vector>
#include <type_traits>
#include <cstdio>
static bool mosaic_packet_enabled() {
    const char * p=std::getenv("MOSAIC_INDEX_PACKET");
    return p && p[0]=='1' && !p[1];
}
"""

def once(src,old,new):
    if src.count(old)!=1:
        raise ValueError(f"Unexpected pinned source near {old[:55]}")
    return src.replace(old,new)

def cuda(src):
    # Inherit all K decoders, strides and the exact dot/reduction expressions.
    begin=src.index('static __global__ void lightning_indexer_kernel_vec(')
    begin=src.rindex('template <',0,begin)
    end=src.index('\n}',begin)+2
    vec=src[begin:end]
    head=vec[:vec.index('    const int i_batch')]
    head=once(head,'lightning_indexer_kernel_vec','mosaic_index_packet')
    head=once(head,'    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;', '')
    head+=vec[vec.index('    const int i_stream'):vec.index('    const char  * q_base')]
    head+='    if (start_kv>=n_kv) return;\n'
    head+=vec[vec.index('    // phase 1'):vec.index('    float score_k')]
    pointers=vec[vec.index('    const char  * q_base'):vec.index('    // phase 1')]
    math=vec[vec.index('            float qk['):vec.index('        }\n\n        __syncthreads();\n    }\n\n    // phase 4')]
    math=once(math,'q_shared_f[i_head_inner][i_lane]', '*(const float4 *)(q_base + h*nbq1 + i_lane*sizeof(float4))')
    packet=head+'''
    // Each warp owns all of its keys and publishes its own scores.
    for (int i_batch=0; i_batch<n_batch; ++i_batch) {
'''+indent(pointers,'    ')+'''
        float score_k[K_VECS_PER_WARP] = {};
        #pragma unroll
        for (int h=0; h<N_HEAD; ++h) {
            const float w_val=w_base[h];
'''+math+'''
        }
        const auto *mask=(const half *)((const char *)M+i_batch*nbm1+(i_stream%nem3)*nbm3);
        float *out=(float *)((char *)dst+i_batch*nb1+i_stream*nb3);
        // Lane zero already owns the full reduction for every key in this wave.
        if constexpr (K_VECS_PER_WARP==4 || K_VECS_PER_WARP==8) {
            if (start_kv+K_VECS_PER_WARP<=n_kv && !(uintptr_t(out+start_kv)%16)) {
                if (i_lane==0) {
                    #pragma unroll
                    for (int j=0;j<K_VECS_PER_WARP;j+=4) {
                        #pragma unroll
                        for(int k=0;k<4;++k)score_k[j+k]+=__half2float(mask[start_kv+j+k]);
                        *reinterpret_cast<float4 *>(out+start_kv+j)=make_float4(score_k[j],score_k[j+1],score_k[j+2],score_k[j+3]);
                    }
                }
                continue;
            }
        }
        // Broadcast before the tail guard.
        float mine=0.0f;
        #pragma unroll
        for (int k=0; k<K_VECS_PER_WARP; ++k) {
            const float score=ggml_cuda_shfl(score_k[k],0,32);
            if(i_lane==k)mine=score;
        }
        const int kv=start_kv+i_lane;
        if(i_lane<K_VECS_PER_WARP && kv<n_kv) {
            out[kv]=mine+__half2float(mask[kv]);
        }
    }
}
'''
    packet=once(packet,'    const int tid      = i_warp * WARP_SIZE + i_lane;', '')
    # All waves load the same queries. Share one aligned tile per block.
    tiled=once(packet,'void mosaic_index_packet(', 'void mosaic_query_packet(')
    tiled=once(tiled,'    if (start_kv>=n_kv) return;', '''    __shared__ float4 queries[4*N_HEAD][32];
    for (int q=i_warp; q<n_batch*N_HEAD; q+=WARPS_PER_BLOCK) {
        const char *row=(const char *)Q+i_stream*nbq3+(q/N_HEAD)*nbq2+(q%N_HEAD)*nbq1;
        queries[q][i_lane]=reinterpret_cast<const float4 *>(row)[i_lane];
    }
    __syncthreads();
    if (start_kv>=n_kv) return;''')
    tiled=once(tiled,'*(const float4 *)(q_base + h*nbq1 + i_lane*sizeof(float4))',
               'queries[i_batch*N_HEAD+h][i_lane]')
    tiled=once(tiled,next(l for l in tiled.splitlines() if 'q_base =' in l),'')
    anchor='        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)'
    launch='''
        if (n_batch>=1 && n_batch<=4 && n_kv>=1024 && ggml_cuda_info().devices[device].warp_size==32 &&
                (k->type==GGML_TYPE_Q8_0 || k->type==GGML_TYPE_Q4_0 || k->type==GGML_TYPE_F32) &&
                mosaic_packet_enabled()) {
            // Keep fewer live key vectors on wave32 HIP and pre-Volta CUDA.
            auto run_packet = [&](auto tile,auto waves) {
                constexpr int WARPS_PER_BLOCK=decltype(waves)::value;
                const dim3 block(32,WARPS_PER_BLOCK);
                constexpr int K_VECS_PER_BLOCK=decltype(tile)::value;
                static_assert(K_VECS_PER_BLOCK <= WARPS_PER_BLOCK*32, "one lane per key");
                grid.x=(n_kv+K_VECS_PER_BLOCK-1)/K_VECS_PER_BLOCK;
                grid.y=1;
                const char *tile_q = std::getenv("MOSAIC_QUERY_TILE");
                if (tile_q && tile_q[0]=='1' && !tile_q[1] && n_batch>=2) {
                    LIGHTNING_INDEXER_CASE(mosaic_query_packet, 128, 4, k, GGML_TYPE_Q8_0)
                    LIGHTNING_INDEXER_CASE(mosaic_query_packet, 128, 4, k, GGML_TYPE_Q4_0)
                    LIGHTNING_INDEXER_CASE(mosaic_query_packet, 128, 4, k, GGML_TYPE_F32)
                    GGML_ABORT("unexpected tiled K type");
                } else
                LIGHTNING_INDEXER_CASE(mosaic_index_packet, 128, 4, k, GGML_TYPE_Q8_0)
                LIGHTNING_INDEXER_CASE(mosaic_index_packet, 128, 4, k, GGML_TYPE_Q4_0)
                LIGHTNING_INDEXER_CASE(mosaic_index_packet, 128, 4, k, GGML_TYPE_F32)
                GGML_ABORT("unexpected packet K type");
            };
            const char *small=std::getenv("MOSAIC_SHORT_GRID");
            // Give short contexts enough independent blocks to fill more SMs.
            // Keep the outer launch geometry intact for the stock score check.
            using normal=std::integral_constant<int,WARPS_PER_BLOCK>;
            if (small && small[0]=='1' && !small[1] && n_kv<=8192)
                run_packet(std::integral_constant<int,16>{},std::integral_constant<int,4>{});
            else if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc<GGML_CUDA_CC_VOLTA)
                run_packet(std::integral_constant<int,4*WARPS_PER_BLOCK>{},normal{});
            else
                run_packet(std::integral_constant<int,K_VECS_PER_BLOCK>{},normal{});
            const char * check=std::getenv("MOSAIC_INDEX_CHECK");
            if (check && check[0]=='1' && !check[1]) {
                GGML_ASSERT(std::getenv("GGML_CUDA_DISABLE_GRAPHS") && ggml_is_contiguous(dst));
                const size_t count=ggml_nelements(dst);
                std::vector<uint32_t> candidate(count), reference(count);
                CUDA_CHECK(cudaMemcpyAsync(candidate.data(),dst_d,4*count,cudaMemcpyDeviceToHost,ctx.stream()));
                grid.x=num_kv_blocks;
                grid.y=n_batch;
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
                LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
                GGML_ABORT("unexpected check K type");
                CUDA_CHECK(cudaMemcpyAsync(reference.data(),dst_d,4*count,cudaMemcpyDeviceToHost,ctx.stream()));
                CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
                for (size_t i=0;i<count;i++) {
                    if (candidate[i]!=reference[i])
                        GGML_ABORT("Mosaic index score mismatch at %zu (%08x vs %08x)",i,candidate[i],reference[i]);
                }
                std::fprintf(stderr,"MSC index checked %d tokens %zu scores\\n",n_batch,count);
            }
            return;
        }
'''
    if 'i_head_inner' in math or 'q_shared_f' in math or math.count('ggml_cuda_mad(')!=4:
        raise ValueError('Unexpected four-head index reduction')
    return SWITCH+once(src[:end]+'\n'+packet+tiled+src[end:],anchor,launch+anchor)

def cpu(src):
    start=src.index('void ggml_compute_forward_lightning_indexer(')
    stream=src.index('    for (int s = 0; s < n_stream; ++s)',start)
    end=src.index('\n}',stream)
    original=src[stream:end]
    t=original.index('        for (int t = 0;')
    k=original.index('            for (int ik = ir0;')
    score=original.index('                float score =')
    # Preserve the upstream per-head dot function and ordered accumulation.
    loop=original[:t]+original[k:score]+indent(original[t:k],'        ')+indent(original[score:original.rindex('            }')],'    ')+'''
                }
            }
    }
'''
    loop=once(loop,'                if (k_to_float) {',"""
#if defined(__AVX2__)
                if (k->type==GGML_TYPE_Q8_0 && nbk0==34) {
                    // Four original Q8_0 blocks. Keep the upstream FP32 dot and head order.
                    for(int b=0;b<4;b++) {
                        const char *block=k_row+34*b;
                        ggml_fp16_t scale;
                        std::memcpy(&scale,block,sizeof(scale));
                        const auto d=_mm256_set1_ps(GGML_CPU_FP16_TO_FP32(scale));
                        for(int j=0;j<32;j+=8) {
                            const auto x=_mm_loadl_epi64(reinterpret_cast<const __m128i *>(block+2+j));
                            const auto v=_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x));
                            _mm256_storeu_ps(k_row_f32+32*b+j,_mm256_mul_ps(v,d));
                        }
                    }
                    if(check_q8) {
                        float reference[128];
                        k_to_float(k_row,reference,128);
                        GGML_ASSERT(std::memcmp(reference,k_row_f32,sizeof(reference))==0);
                    }
                } else
#endif
                if (k_to_float) {""")
    guard='''    if (n_head==4 && n_embd==128 && n_tokens>=1 && n_tokens<=4 && n_kv>=1024 &&
            mosaic_packet_enabled()) {
#if defined(__AVX2__)
        const char *check=std::getenv("MOSAIC_INDEX_CHECK");
        const bool check_q8=check && check[0]=='1' && !check[1];
#endif
'''+indent(loop,'    ')+'''        return;
    }
'''
    return SWITCH+'''#include <cstring>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
'''+src[:stream]+guard+src[stream:]

def vulkan(src):
    # XOR permutes each 32-vector row without a padding vector per key.
    src=once(src,'#define K_STRIDE (HEAD_SIZE / 4 + 1)','#define K_STRIDE (HEAD_SIZE / 4)')
    # FP16 has room to stage all four heads for a four-token verification.
    src=once(src,'shared FLOAT_TYPEV4 q_tile[BT]', '''#ifdef FLOAT16
#define Q_ROWS 16
#else
#define Q_ROWS BT
#endif
shared FLOAT_TYPEV4 q_tile[Q_ROWS]''')
    src=once(src,'w_tile[BT]', 'w_tile[Q_ROWS]')
    src=once(src,'i < BT * HEAD_SIZE / 4;', 'i < BT * pack_heads * HEAD_SIZE / 4 && i < Q_ROWS * HEAD_SIZE / 4;')
    src=once(src,'if (tid < BT)', 'if (tid < min(uint(Q_ROWS), BT * pack_heads))')
    src=once(src,'    for (uint h = 0; h < n_heads; ++h) {', """    const uint pack_heads = n_heads == 4u ? (n_tokens-t0 <= uint(Q_ROWS)/4u ? 4u : n_tokens-t0 <= 4u ? 2u : 1u) : 1u;
    for (uint h = 0; h < n_heads; h+=pack_heads) {""")
    src=once(src,'''        // the previous head is fully consumed and, on the first pass, the key tile is complete
        barrier();''','''        // First query barrier publishes both tiles. Later passes protect query reuse.
        if (h != 0u) barrier();''')
    # The guarded score loop never reads padding. Skip those shared writes.
    src=once(src,'        k_tile[r * K_STRIDE + c4] = FLOAT_TYPEV4(v);',
             '        if (ik0 + r < n_kv) k_tile[r * K_STRIDE + c4] = FLOAT_TYPEV4(v);')
    src=once(src,'            q_tile[r][c4] = FLOAT_TYPEV4(v);',
             '            if (t < n_tokens) q_tile[r][c4] = FLOAT_TYPEV4(v);')
    src=once(src,'const uint t = t0 + r;', 'const uint t = t0 + r / pack_heads;')
    src=once(src,'h * q_nb1', '(h + r % pack_heads) * q_nb1')
    src=once(src,'const uint t = t0 + tid;', 'const uint t = t0 + tid / pack_heads;')
    src=once(src,'weights[h + t * w_nb1', 'weights[h + tid % pack_heads + t * w_nb1')
    src=once(src,'q_tile[tl + j * TS]', 'q_tile[(tl + j * TS) * pack_heads + sub]')
    src=once(src,'w_tile[tl + j * TS]', 'w_tile[(tl + j * TS) * pack_heads + sub]')
    start=src.index('        float qk[TPI];')
    end=src.index('\n    }\n\n    const uint ik =',start)
    block=once(src[start:end],'                const FLOAT_TYPEV4 qv =', '''                if (t0 + tl + j * TS >= n_tokens) continue;
                const FLOAT_TYPEV4 qv =''')
    block=once(block,'            score[j] +=','            if (t0 + tl + j * TS < n_tokens) score[j] +=')
    # With <=4 verification queries each active invocation has just one query
    # (TS=4). Reuse a key vector across all packed heads in registers.
    shader=src[:start]+'''        if (pack_heads>1u) {
            if (t0 + tl < n_tokens && ik0 + kl < n_kv) {
                float acc[4];
                for (uint sub=0;sub<pack_heads;++sub) acc[sub]=0.0;
                [[unroll]] for (uint c4=0;c4<HEAD_SIZE/4;++c4) {
                    const FLOAT_TYPEV4 kv=k_tile[kl*K_STRIDE+c4];
                    for (uint sub=0;sub<pack_heads;++sub) {
                        const FLOAT_TYPEV4 qv=q_tile[tl*pack_heads+sub][c4];
                        acc[sub]+=float(dot(kv,qv));
                    }
                }
                for (uint sub=0;sub<pack_heads;++sub)
                    score[0]+=max(acc[sub],0.0)*w_tile[tl*pack_heads+sub];
            }
        } else if (t0 + tl < n_tokens && ik0 + kl < n_kv) {
            for (uint sub=0; sub<pack_heads; ++sub) {
'''+indent(block,'        ')+'\n            }\n        }'+src[end:]
    for row,count in [('r',1),('kl',2)]:
        expr=f'{row} * K_STRIDE + c4'
        shader=shader.replace(f'{row}*K_STRIDE+c4',expr)
        if shader.count(expr)!=count:raise ValueError('Unexpected key tile addressing')
        shader=shader.replace(expr,f'{row} * K_STRIDE + (c4 ^ ({row} & 31u))')
    return shader

def cpu_experts(src):
    # Short packets touch <=32 of the 256 counters, each on its own cache line.
    src=once(src,'    const int n_as  = ne02;       // n_expert',
        """    const int n_as  = ne02;       // n_expert
    const bool sparse_reset = n_as == 256 && n_ids == 8 && ids->ne[1] <= 4;""")
    # The 2 KiB count workspace also fits 256 byte counts and a 32-entry worklist.
    src=once(src,'    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled.',
        """    unsigned char * const counts8 = (unsigned char *) matrix_row_counts;
    unsigned char * const active = sparse_reset ? counts8+256 : NULL;

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled.""")
    src=once(src,'memset(matrix_row_counts, 0, n_as*sizeof(int64_t));',
             'memset(matrix_row_counts, 0, sparse_reset ? 257 : n_as*sizeof(int64_t));')
    src=once(src,'                MMID_MATRIX_ROW(i02, matrix_row_counts[i02])',
        """                if (sparse_reset) {
                    if (!counts8[i02]) {
                        active[++active[0]] = (unsigned char) i02;
                        *(atomic_int *)(atomic_current_chunk + i02) = nth;
                    }
                    const int pos = counts8[i02]++;
                    MMID_MATRIX_ROW(i02, pos) = (struct mmid_row_mapping) {id, iid1};
                    continue;
                }
                MMID_MATRIX_ROW(i02, matrix_row_counts[i02])""")
    src=once(src,'    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {',
             '    for (int cur_a = ith; !sparse_reset && cur_a < n_as; cur_a += nth) {')
    return once(src,"""    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];""",
        """    const int work = sparse_reset ? active[0] : n_as;
    for (int job = 0; job < work; ++job) {
        const int cur_a = sparse_reset ? active[job+1] : job;
        const int64_t cne1 = sparse_reset ? counts8[cur_a] : matrix_row_counts[cur_a];""")

def install(root,backend):
    base=Path(root)/'ggml/src'
    paths={'ggml-cpu/ops.cpp':cpu,'ggml-cpu/ggml-cpu.c':cpu_experts}
    if backend in ('cuda','hip'):
        paths['ggml-cuda/lightning-indexer.cu']=cuda
    elif backend=='vulkan':
        paths['ggml-vulkan/vulkan-shaders/lightning_indexer.comp']=vulkan
    else:raise ValueError('Unknown backend')
    edits={base/p:transform((base/p).read_text(encoding='utf8')) for p,transform in paths.items()}
    for p,s in edits.items():p.write_text(s,encoding='utf8')

if __name__=='__main__':install(sys.argv[1],sys.argv[2])
