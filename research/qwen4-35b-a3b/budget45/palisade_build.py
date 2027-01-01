"""Private, ABI-sized GGML registry and CUDA patches for the 256D V cache."""
import shlex
import subprocess as sp


def registry(build, cuda, out):
    # Reuse a removed enum slot only inside the private DSO. Adding a new
    # enum at COUNT would resize tables in every existing backend object.
    unit = cuda.parent/'ggml.c'
    code = unit.read_text()
    a = code.index('    [4] = { // GGML_TYPE_Q4_2')
    b = code.index('    [5] = { // GGML_TYPE_Q4_3', a)
    if '"REMOVED"' not in code[a:b]:
        raise ValueError('GGML no longer reserves type 4')
    (out/'pal-base.c').write_text(code[:a]+'''    [4] = {
        .type_name = "palisade_v4_1",
        .blck_size = 256,
        .type_size = 144,
        .is_quantized = true,
    },
'''+code[b:])
    cmds = sp.check_output(['ninja','-C',build,'-t','commands'],text=True).splitlines()
    obj = 'ggml/src/CMakeFiles/ggml-base.dir/ggml.c.o'
    for target in (' -c '+str(unit), ' -o bin/libggml-base.so.1.2.0 '):
        line = next(s for s in cmds if target in s).removeprefix(': && ').removesuffix(' && :')
        args = shlex.split(line.replace(obj,str(out/'pal-base.o')).replace(str(unit),str(out/'pal-base.c')))
        args = [a for a in args if not a.startswith('-Wl,--dependency-file=')]
        if '-c' in args:
            args.insert(1,'-I'+str(cuda.parent))
        else:
            args[args.index('-o')+1]=str(out/'libggml-base.so.1')
        sp.run(args, cwd=build, check=True)


def prepare(build,cuda,out,units,patch):
    registry(build,cuda,out)
    common = '#include "palisade.cuh"\nstatic constexpr ggml_type GGML_TYPE_PAL_V4=static_cast<ggml_type>(4);\n'
    core=out/'core.cu'
    core.write_text(patch(core.read_text(), 'op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||',
        '(op->type == static_cast<ggml_type>(4) && op->src[0]->type == GGML_TYPE_F32) || op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||'))
    fa=out/'trial-fattn.cuh'
    fa.write_text(patch(fa.read_text(), '    if constexpr (type_V == GGML_TYPE_F16) {',
        '    if constexpr (type_V == GGML_TYPE_PAL_V4) { return pal_vec<T, ne>; } else if constexpr (type_V == GGML_TYPE_F16) {').replace(
        '#include "cp-async.cuh"', '#include "cp-async.cuh"\n'+common))
    with (out/'vec.cu').open('a') as f:
        f.write('\nDECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0, GGML_TYPE_PAL_V4);\n')
        # The pinned build disables mixed K4/V16. Supply just the reference
        # head size needed by the high-precision V comparison.
        f.write('#if !GGML_CUDA_FA_Q4_0_F16\nDECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0, GGML_TYPE_F16);\n#endif\n')
    # Keep the private template instance in vec.cu. Do not instantiate
    # the unpatched GGML decoder in the dispatch translation unit.
    code=patch((cuda/'fattn.cu').read_text(),'#include "fattn.cuh"',
        '#include "fattn.cuh"\n'+common+'extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0, GGML_TYPE_PAL_V4);\n'
        'extern DECL_FATTN_VEC_CASE(256, GGML_TYPE_Q4_0, GGML_TYPE_F16);')
    code=patch(code,'    FATTN_VEC_CASES_ALL_D(F16,  F16)',
        '    if(head_size==256 && type_K==GGML_TYPE_Q4_0 && type_V==GGML_TYPE_PAL_V4)\n'
        '        return ggml_cuda_flash_attn_ext_vec_case<256, GGML_TYPE_Q4_0, GGML_TYPE_PAL_V4>;\n'
        '    if(head_size==256 && type_K==GGML_TYPE_Q4_0 && type_V==GGML_TYPE_F16)\n'
        '        return ggml_cuda_flash_attn_ext_vec_case<256, GGML_TYPE_Q4_0, GGML_TYPE_F16>;\n'
        '    FATTN_VEC_CASES_ALL_D(F16,  F16)')
    code=patch(code,'!ggml_cuda_fattn_kv_type_supported(V->type)',
        '!(V->type==GGML_TYPE_PAL_V4 ? K->type==GGML_TYPE_Q4_0 && V->ne[0]==256 : ggml_cuda_fattn_kv_type_supported(V->type))')
    (out/'fattn.cu').write_text(code)
    units[cuda/'fattn.cu']='fattn'
    code=patch((cuda/'convert.cu').read_text(),'#include "dequantize.cuh"','#include "dequantize.cuh"\n'+common)
    for suffix,fun in (('','dequantize_block_cont_cuda'),('_nc','dequantize_block_cuda')):
        anchor='to_fp16%s_cuda_t ggml_get_to_fp16%s_cuda(ggml_type type) {'%(suffix,suffix)
        code=patch(code,anchor,anchor+'\n    if(type==GGML_TYPE_PAL_V4) return '+fun+'<256,2,pal_pair>;')
    (out/'convert.cu').write_text(code)
    units[cuda/'convert.cu']='convert'
    code=patch((cuda/'set-rows.cu').read_text(),'#include "cpy-utils.cuh"','#include "cpy-utils.cuh"\n'+common)
    anchor='    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);'
    code=patch(code,anchor,anchor+'''
    if(dst->type==GGML_TYPE_PAL_V4) {
        GGML_ASSERT(src0->type==GGML_TYPE_F32 && src0->ne[0]==512 && src0->nb[0]==4);
        GGML_ASSERT(ggml_nrows(src0)==src0->ne[1] && ggml_nelements(src1)==src0->ne[1]);
        GGML_ASSERT(ggml_is_contiguous(src1) && ggml_is_contiguous(dst) && dst->nb[1]==288);
        const float *x=(const float *)src0->data;
        auto *out=(PalValue *)dst->data;
        const int n=src0->ne[1];
        if(std::getenv("PAL_CAPTURE_VALUES")) {
            std::vector<float> values(size_t(n)*512);
            CUDA_CHECK(cudaMemcpy2DAsync(values.data(),2048,x,src0->nb[1],2048,n,cudaMemcpyDeviceToHost,ctx.stream()));
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            FILE *f=fopen(std::getenv("PAL_CAPTURE_VALUES"),"ab");
            GGML_ASSERT(f && fwrite(values.data(),sizeof(float),values.size(),f)==values.size());
            GGML_ASSERT(fclose(f)==0);
        }
        const dim3 grid(n,2);
        if(src1->type==GGML_TYPE_I64)
            pal_set_rows<<<grid,256,0,ctx.stream()>>>(x,src0->nb[1]/4,(const int64_t *)src1->data,out,ggml_nrows(dst));
        else
            pal_set_rows<<<grid,256,0,ctx.stream()>>>(x,src0->nb[1]/4,(const int32_t *)src1->data,out,ggml_nrows(dst));
        return;
    }
''')
    (out/'set_rows.cu').write_text(code)
    units[cuda/'set-rows.cu']='set_rows'
