"""Patch a clean llama.cpp checkout or replace the supplied prefix-only graph edit."""
from pathlib import Path
import sys
import re

def install(root):
    models = root/'src/models'
    h, cpp = models/'models.h', models/'qwen4exp.cpp'
    header, source = h.read_text(), cpp.read_text()
    helper = models/'mosaic-head.h'
    contents = Path(__file__).with_name(helper.name).read_text()
    # A previous build may have installed our row reader in this generated header.
    with_reader=contents.replace('struct mosaic_head {',
        '#include "row-reader.h"\nstruct mosaic_head {\n    mosaic_reader reader;')
    if helper.exists() and helper.read_text() not in (contents,with_reader):
        raise ValueError('Existing mosaic-head.h differs')
    if 'mosaic_head mosaic_mtp;' in header and 'mosaic_mtp.init(' in source:
        if not helper.exists():
            helper.write_text(contents)
        return
    anchor = 'struct llama_model_qwen4exp : public llama_model_base {'
    graph = 'llama_model_qwen4exp::graph_mtp::graph_mtp('
    if header.count(anchor)!=1 or source.count(graph)!=1 or 'mosaic_mtp' in header+source:
        raise ValueError('Unsupported or partially patched llama.cpp')
    start = source.index('    res->t_embd = cur;',source.index(graph))+len('    res->t_embd = cur;')
    stop = source.index('    cb(cur, "result_output", -1);',start)
    body = source[start:stop].strip()
    supplied = """
    {
        static const char * vt = getenv("QWEN4_MTP_VOCAB");
        const int64_t nv = vt ? atoll(vt) : 0;
        if (nv > 0 && nv < model.output->ne[1]) {
            ggml_tensor * w = ggml_view_2d(ctx0, model.output, model.output->ne[0], nv, model.output->nb[1], 0);
            cur = ggml_mul_mat(ctx0, w, cur);
            cur = ggml_scale_bias(ctx0, cur, 1.0f, 1000.0f);
            cur = ggml_pad(ctx0, cur, (int) (model.output->ne[1] - nv), 0, 0, 0);
        } else {
            cur = build_lora_mm(model.output, cur);
        }
    }
    """
    clean = re.sub(r'//[^\n]*', '', body)
    if body != 'cur = build_lora_mm(model.output, cur);' and clean.split() != supplied.split():
        raise ValueError('MTP output already customized. Refusing to overwrite.')
    header = header.replace('#pragma once','#pragma once\n#include "mosaic-head.h"',1)
    header = header.replace(anchor,anchor+'''
    mosaic_head mosaic_mtp;
    bool load_tensors(llama_model_loader & ml) override;
''')
    source = source[:start]+'''

    const auto & mh = static_cast<const llama_model_qwen4exp &>(model).mosaic_mtp;
    if ((mh.prefix || mh.weight) && loras->empty()) {
        cur = mh.project(ctx0, model.output, cur);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
'''+source[stop:]
    source += '''

bool llama_model_qwen4exp::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) return false;
    if (ml.load_mtp && !ml.no_alloc) {
        mosaic_mtp.init(output, std::getenv("QWEN4_MTP_VOCAB"), std::getenv("QWEN4_MTP_IDS"));
    }
    return true;
}
'''
    helper.write_text(contents)
    h.write_text(header)
    cpp.write_text(source)

if __name__=='__main__':
    install(Path(sys.argv[1]))
