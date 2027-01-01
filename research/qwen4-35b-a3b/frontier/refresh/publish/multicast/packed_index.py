"""Extend the pinned Q4 pooled-key gather without changing the cache representation."""
from pathlib import Path
import sys

def patch(source):
    start=source.index('    const char * mode = std::getenv("MOSAIC_PACKED_POOL");')
    end=source.index('        pooled = kpool_cache.gather_pooled(cells);',start)
    code=source[start:end]
    def replace(before,after):
        nonlocal code
        if code.count(before)!=1:raise ValueError('Unsupported Qwen4 pooled index')
        code=code.replace(before,after)
    replace('    if (mode && (', '''    const bool pack8 = mode && std::strcmp(mode, "ring") == 0 &&
        n_idx_h == 4 && pk->type == GGML_TYPE_Q8_0;
    const int words_per_row = pack8 ? 34 : 18;
    if (mode && (std::strcmp(mode, "ring") == 0 ||''')
    replace('pk->type == GGML_TYPE_Q4_0 &&','(pk->type == GGML_TYPE_Q4_0 || pack8) &&')
    replace('pk->nb[0] == 18', 'pk->nb[0] == size_t(words_per_row)')
    replace('4 blocks of 18 bytes.', 'Four 32-element blocks together occupy 18 or 34 words.')
    replace('words->ne[0] = 18;', 'words->ne[0] = words_per_row;')
    replace('selected->nb[1] == 72','selected->nb[1] == size_t(4*words_per_row)')
    replace('selected, 18, selected->ne[1], 72, 0','selected, words_per_row, selected->ne[1], selected->nb[1], 0')
    replace('pooled->type = GGML_TYPE_Q4_0;', 'pooled->type = pk->type;')
    replace('pooled->nb[0] = 18;', 'pooled->nb[0] = pk->nb[0];')
    return source[:start]+code+source[end:]

# Specialize the pinned CUDA integer gather for 136-byte Q8 pooled keys.
# Each 16-lane group copies 17 int2 values. The final lane group may be partial.
def cuda_gather(code):
    start=code.index('static __global__ void mosaic_pool_copy(')
    end=code.index('template<typename src0_t, typename dst_t>',start)
    kernel=code[start:end]
    check=code.index('        if (ne00 == 18 &&',end)
    finish=code.index('        }',check)+len('        }')
    dispatch=code[check:finish]
    def expand(text,changes):
        for a,b in changes:
            if text.count(a)!=1:raise ValueError('Unsupported packed gather layout')
            text=text.replace(a,b)
        return text
    q8=expand(kernel,[('mosaic_pool_copy','mosaic_pool_copy_q8'),
        ('blockIdx.x * 16 + (threadIdx.x >> 3)','blockIdx.x * 8 + (threadIdx.x >> 4)'),
        ('threadIdx.x & 7','threadIdx.x & 15'),('dst + 9 * row','dst + 17 * row'),
        ('out[8] = in[8]','out[16] = in[16]')])
    call=expand(dispatch,[('ne00 == 18','ne00 == 34'),('nb1 == 72','nb1 == 136'),
        ('nb01 == 144','nb01 == 272'),('(ne10 + 15)/16','(ne10 + 7)/8'),
        ('mosaic_pool_copy','mosaic_pool_copy_q8')])
    return code[:end]+q8+code[end:check]+call+'\n'+code[check:]

if __name__=='__main__':
    root=Path(sys.argv[1])
    file=root/'src/models/qwen4exp.cpp'
    model=patch(file.read_text())
    if len(sys.argv)>2:
        Path(sys.argv[2]).write_text(model)
    else:
        cuda=root/'ggml/src/ggml-cuda/getrows.cu'
        gather=cuda_gather(cuda.read_text())
        file.write_text(model)
        cuda.write_text(gather)
