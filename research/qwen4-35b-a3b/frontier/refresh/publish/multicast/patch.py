"""Apply to the pinned MSC 3060 build only, preserving the tuned dot arithmetic."""
from pathlib import Path
import hashlib,sys
here=Path(__file__).resolve().parent
src=Path(sys.argv[1])/'ggml/src/ggml-cuda'
file=src/'mmvq.cu'
if hashlib.sha256(file.read_bytes()).hexdigest()!='984b5b845bde5566d2701e176857ee1a757716f8a2a22e80fd2c71fe078cfc42':
    raise SystemExit('Expected unmodified MSC 3060 mmvq.cu after HOT=1 setup')
s=file.read_text()
sel=(src/'selectors.cuh').read_text()
assert hashlib.sha256(sel.encode()).hexdigest()=='2f86651701c258c2f3d0d794b83cd6f7bd94580e206be833e720c2df23e2f9e7'
hot=(src/'hot.cuh').read_text()
assert hashlib.sha256(hot.encode()).hexdigest()=='eff95173130f61e82faf96eea4c64910070505cbbf5faaf77d5fbc915549cdb5'
hot=hot.replace('GGML_LOG_INFO("Mosaic ready','fprintf(stderr,"Mosaic ready')
hot=hot.replace('int counts[256];','int counts[256],owners[128],jobs,seeding,seeded; unsigned recent[256],uses[256],heat[256],dirty[128],epoch,expires[128],groups[32]; int location[32]; unsigned long long favor, demand, misses, bypassed;').replace('int capacity;', 'int capacity; bool rolling, priority, pipeline, bypass, verify; const void *host; bool seed,retain;')
hot=hot.replace('weight->nb[2],cap};','weight->nb[2],cap,cap<=128 && (cap<=64 || getenv("MOSAIC_PRIORITY")) && getenv("MOSAIC_ROLLING")!=nullptr,cap>=16 && getenv("MOSAIC_PRIORITY")!=nullptr,getenv("MOSAIC_ASYNC")!=nullptr,getenv("MOSAIC_BYPASS")!=nullptr,getenv("MOSAIC_MULTICAST") && atoi(getenv("MOSAIC_MULTICAST"))==5,nullptr,getenv("MOSAIC_PREFILL")!=nullptr,getenv("MOSAIC_RETAIN")!=nullptr && cap<=64,nullptr};')
hot="struct mosaic_ahead;\n"+hot.replace('bool seed,retain;', 'bool seed,retain; struct mosaic_ahead *ahead;')
hot=hot.replace('    mosaic_host[key]=e;', '    mosaic_bind_down(weight,e);\n    mosaic_host[key]=e;')
hot=hot.replace('    const char * value=std::getenv("MOSAIC_HOT");','''    int layer=-1;
    if(std::getenv("MOSAIC_SPILL") && std::sscanf(weight->name,"blk.%d.",&layer)==1 && layer>=24)return;
    const char * value=std::getenv("MOSAIC_HOT");''')
hot=hot.replace('    GGML_ASSERT((e.stride',"""#ifdef MSC_HOST_PAIR
    if(e.priority && e.rolling && weight->type==GGML_TYPE_IQ2_XXS && weight->ne[0]==2048 &&
       weight->ne[1]==512 && getenv("MOSAIC_HOST_PAIR")){
        cudaPointerAttributes attr{};
        CUDA_CHECK(cudaPointerGetAttributes(&attr,e.origin));
        GGML_ASSERT(attr.type==cudaMemoryTypeHost && attr.hostPointer);
        e.host=attr.hostPointer;
    }
#endif
    GGML_ASSERT((e.stride""")
hot=hot.replace('void mosaic_hot_clear() {',r"""#ifdef MSC_HOST_PAIR
#include <chrono>
#include "pair_budget.h"
struct alignas(16) mosaic_pair_input {int slot,expert,pad[2];uint4 x[144];};
static_assert(sizeof(mosaic_pair_input)==2320);
struct mosaic_pair_buffer {mosaic_pair_input input;float reply[1024];};
static struct {
    mosaic_pair_budget budget;
    mosaic_pair_buffer *host;
    cudaStream_t owner;
    cudaEvent_t ready;
} pair_state{};
#endif
void mosaic_hot_clear() {
    mosaic_clear_down();
#ifdef MSC_HOST_PAIR
    if(pair_state.host){
        const auto &b=pair_state.budget;
        fprintf(stderr,"Mosaic pairs packets=%u jobs=%u late=%u cpu_us=%llu disabled=%d D2H=%llu H2D=%llu\n",
            b.packets,b.jobs,b.late,b.cpu_us,int(!b.active()),2320ull*b.packets,4096ull*b.jobs);
        CUDA_CHECK(cudaEventDestroy(pair_state.ready));
        CUDA_CHECK(cudaFreeHost(pair_state.host));
        pair_state={};
    }
#endif""")
hot=hot.replace("static __global__ void mosaic_observe(",(here/"seed.cuh").read_text()+"\nstatic __global__ void mosaic_observe(")
observer='void mosaic_observe_ids(const ggml_tensor *x,const ggml_tensor *ids,cudaStream_t stream)'
if hot.count(observer)!=1:raise ValueError('Unexpected MMQ observer')
hot=hot.replace(observer,observer[:-1]+',ggml_cuda_pool_alloc<char> &bulk,int tile_width)')
hot=hot.replace('if(e.origin!=x->data || !e.map)return;', """if(e.origin!=x->data || !e.map)return;
    if(e.rolling){
        if(e.seed && e.priority && ids->ne[1]>=32){
            mosaic_seed<<<1,256,0,stream>>>(e,(const int*)ids->data,int(ids->nb[1]/4),int(ids->ne[1]),std::getenv("MOSAIC_WIDE_MOE")!=nullptr);
            CUDA_CHECK(cudaGetLastError());
            if(std::getenv("MOSAIC_BULK") && std::getenv("MOSAIC_WIDE_MOE") &&
               ids->ne[1]>=128 && x->ne[3]==1 && e.stride==x->nb[2] &&
               ((x->type==GGML_TYPE_IQ2_XXS && e.stride==270336) ||
                (x->type==GGML_TYPE_IQ2_XS && e.stride==303104))){
                const bool reuse=std::getenv("MOSAIC_TILE_REUSE")!=nullptr;
                // Each staged cold row must account for more than one tile of selections.
                const int bound=reuse ? int(8*ids->ne[1])/(tile_width+1) : 256;
                char *storage=bulk.alloc(256*sizeof(const char *)+(bound<256?bound:256)*e.stride);
                mosaic_bulk_copy<<<dim3(reuse?8:16,256),256,0,stream>>>(e,storage,reuse?tile_width:0);
            }else{
                mosaic_seed_copy<<<dim3(16,e.capacity),256,0,stream>>>(e);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }""")
# Host registration and device lookup must follow the same collision chain.
start=hot.index('static __host__ __device__ inline unsigned mosaic_key(')
hot=hot[:start]+(here/'lookup.cuh').read_text()+(here/'ahead.cuh').read_text()+(here/'ahead.inc').read_text()+hot[hot.index('void mosaic_hot_bind(',start):]
# In mode 5 the generic MMVQ reference must read original host rows.
hot=hot.replace('mosaic_expert(const void *src,unsigned id,size_t stride)', 'mosaic_expert(const void *src,unsigned id,size_t stride,bool candidate=false)')
hot=hot.replace('id<256 && e.map->ready', 'id<256 && (candidate || !e.verify) && e.map->ready')
hot=hot.replace('long long hits=0, lookups=0;', 'long long hits=0, lookups=0; unsigned long long demand=0, misses=0, bypassed=0, seeded=0;')
hot=hot.replace('hits+=m.hits;', 'seeded+=m.seeded*e.stride; demand+=m.demand*e.stride; misses+=m.misses*e.stride; bypassed+=m.bypassed*e.stride; hits+=m.hits;')
hot=hot.replace('if (total) {',r"""if (seeded) fprintf(stderr,"Mosaic seed logical bytes=%llu\n",seeded);
    if (demand) fprintf(stderr,"Mosaic priority logical bytes demand=%llu miss=%llu bypass=%llu\n",demand,misses,bypassed);
    if (total) {""")
s=s.replace('#include "hot.cuh"',hot.replace('m->seen<1024','m->seen<32'))
codes=sel.split('codes_iq2_xs[640] = ',1)[1].split(';',1)[0]
helpers=(here/'split.inc').read_text().replace('XS_CODES',codes)
for q in ('xxs','xs'):
    a=sel.index('float cached_dot_iq2_'+q+'_q8_1(')
    start=sel.index('    int sumi',a)
    body=sel[start:sel.index('\n}',start)]
    body=body.replace('__half2float(bq2->d)','w.scale')
    if q=='xxs':body=body.replace('return d * sumi;', 'return fused ? __fmaf_rn(d,float(sumi),acc) : __fadd_rn(__fmul_rn(d,float(sumi)),acc);')
    prefix=('const int q2=w.a; const uint8_t *aux8=(const uint8_t*)&q2; const uint32_t aux32=w.b;' if q=='xxs' else
            'const int2 packed=make_int2(w.a,w.b); const uint16_t *q2=(const uint16_t*)&packed; const int ls0=w.levels&15,ls1=w.levels>>4;')
    helpers+=f'static __device__ __forceinline__ float msc_{q}(msc_lane w,const block_q8_1 *bq8_1,int iqs,float acc=0.f,bool fused=true){{\n    '+prefix+'\n'+body+'\n}\n'
anchor='void ggml_cuda_mul_mat_vec_q(\n'
switch='    mul_mat_vec_q_switch_type(\n        src0->data, src0->type, src1_q8_1.get(), ids_d, fusion_local, dst_d, ne00,'
assert s.count(anchor)==s.count(switch)==1
s=s.replace(anchor,(here/'multicast.cuh').read_text().replace('// DOT_HELPERS',helpers)+'\n'+(here/'root.cuh').read_text()+'\n'+(here/'dense.cuh').read_text()+'\n'+(here/'shared.cuh').read_text()+'\n'+(here/'pair.inc').read_text()+'\n'+anchor)
call=s[s.index(switch):s.index(');',s.index(switch))+2]
quant='        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);'
assert s.count(quant)==1
# The fused planner supplies Q8_1 for eligible single-token experts. All
# other dispatches still invoke the original quantizer exactly once.
s=s.replace(quant,'''        if (!defer_q8) {
    '''+quant+'''
        }''')
point='    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);'
assert s.count(point)==1
s=s.replace(point,point+'''
    static const bool fused_prepare=[](){const char *v=getenv("MOSAIC_FUSED_PREP");return v && !strcmp(v,"1");}();
    const bool defer_q8=fused_prepare && ids && ne2==1 && ne1==8 && ne12==1 && ne13==1 &&
        (ne11==1 || ne11==8) && (ne10==2048 || ne10==512) && ne10==ne10_padded &&
        src1->type==GGML_TYPE_F32 && ggml_is_contiguous(src1) &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].cc==GGML_CUDA_CC_AMPERE_GA10X;''')
dispatch=(here/'dense.inc').read_text()+(here/'dispatch.inc').read_text().replace('// ROOT_TILE',(here/'root.inc').read_text())
s=s.replace(switch,dispatch.replace('// REFERENCE_CALL',call.replace('fusion_local, dst_d,','fusion_local, ref.get(),'))+'\n'+switch)
Path(sys.argv[2] if len(sys.argv)>2 else file).write_text(s)

if len(sys.argv)==2:
    import hc
    hc.patch(src/"fusion.cu",src/"fusion.cu")
    # Keep the temporary rows alive through every MMQ tile and fixup on this stream.
    cu=src/'mmq.cu'
    hdr=src/'mmq.cuh'
    def edit(text,old,new,count=1):
        if text.count(old)!=count:raise ValueError(f'Unexpected MMQ anchor {old[:60]}')
        return text.replace(old,new)
    unit=edit(cu.read_text(),'void mosaic_observe_ids(const ggml_tensor *,const ggml_tensor *,cudaStream_t);',
              '''void mosaic_observe_ids(const ggml_tensor *,const ggml_tensor *,cudaStream_t,ggml_cuda_pool_alloc<char> &,int);
bool mosaic_start_down(const ggml_tensor *,const ggml_tensor *,cudaStream_t,bool);
void mosaic_join_down(cudaStream_t);''')
    unit=edit(unit,'''    if(ids) {
        mosaic_observe_ids(src0,ids,ctx.stream());
        if(fusion && fusion->gate)mosaic_observe_ids(fusion->gate,ids,ctx.stream());
    }''','')
    unit=edit(unit,'    GGML_ASSERT(J_best > 0);','''    GGML_ASSERT(J_best > 0);
    ggml_cuda_pool_alloc<char> bulk(ctx.pool()), bulk_gate(ctx.pool());
    if(ids) {
        mosaic_observe_ids(src0,ids,ctx.stream(),bulk,J_best);
        if(fusion && fusion->gate)mosaic_observe_ids(fusion->gate,ids,ctx.stream(),bulk_gate,J_best);
    }''')
    unit=edit(unit,'        ntj, J_best, fusion_device};\n\n    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);',
              '''        ntj, J_best, fusion_device,
        reinterpret_cast<const char * const *>(bulk.get()),
        reinterpret_cast<const char * const *>(bulk_gate.get())};

    const bool ahead=bulk.get() && mosaic_start_down(src0,ids,stream,true);
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
    if(ahead)mosaic_join_down(stream);''')
    header=edit(hdr.read_text(),' // gate != nullptr selects the fused gate/up/GLU path',
                ''' // gate != nullptr selects the fused gate/up/GLU path
    const char * const * bulk = nullptr;
    const char * const * bulk_gate = nullptr;''')
    header=edit(header,'mosaic_prefill_rows(args.x), mosaic_prefill_rows(args.fusion.gate)',
                'args.bulk ? args.bulk : mosaic_prefill_rows(args.x), args.bulk_gate ? args.bulk_gate : mosaic_prefill_rows(args.fusion.gate)',3)
    cu.write_text(unit)
    hdr.write_text(header)
    (src/'pair_budget.h').write_bytes((here/'pair_budget.h').read_bytes())
    selectors=sel.split('codes_iq2_xxs[384] = ',1)[1].split(';',1)[0]
    (src/'host_pair.cpp').write_text((here/'host_pair.cpp').read_text().replace('XXS_CODES',selectors))
    from layer_map import patch_loader
    patch_loader(Path(sys.argv[1])/'src/llama-model-loader.cpp')
