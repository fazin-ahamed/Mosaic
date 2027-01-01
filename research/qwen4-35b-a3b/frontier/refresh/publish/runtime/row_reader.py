"""Optional Linux and Windows reader, applied after install.py."""

import shutil
import sys
from pathlib import Path


def install(root):
    base = Path(root) / "src/models"
    helper = base / "mosaic-head.h"
    file = base / "qwen4exp.cpp"
    src = file.read_text()
    if "mosaic_mtp.reader" in src:
        return
    anchor = "        per_layer_tok_embd = create_tensor("
    i = src.index(anchor)
    j = src.index("        per_layer_tok_embd_s =", i)
    src = (
        src[:i]
        + """        const bool stream = std::getenv("MOSAIC_PLE") &&
                std::strcmp(std::getenv("MOSAIC_PLE"),"read")==0 && !ml.no_alloc;
        if (stream) {
            auto * w=ml.get_weight(ple_name.c_str());
            if (!w || ml.files.at(w->idx)->has_direct_io())
                throw std::runtime_error("MOSAIC_PLE requires buffered file input");
            mosaic_mtp.reader.init(ml.files.at(w->idx)->file_id(),w->offs,w->tensor);
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
            { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY | (stream ? TENSOR_SKIP : 0));
"""
        + src[j:]
    )
    src = src.replace(
        "        ggml_tensor * ple = model.per_layer_tok_embd;",
        """        const auto & reader=static_cast<const llama_model_qwen4exp &>(model).mosaic_mtp.reader;
        if (reader.fd>=0) {
            reader.gather(idx,rows);
            return;
        }
        ggml_tensor * ple = model.per_layer_tok_embd;""",
    )
    src = src.replace(
        "    ple_inp->rows = ggml_new_tensor_1d",
        """    if (static_cast<const llama_model_qwen4exp &>(model).mosaic_mtp.reader.fd>=0) {
        ple_inp->rows=ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,n_heads*n_tokens,hparams.ple_head_dim);
        ggml_set_input(ple_inp->rows);
        auto * emb=ggml_reshape_2d(ctx0,ple_inp->rows,hparams.ple_head_dim*n_heads,n_tokens);
        res->add_input(std::move(ple_inp));
        if (model.per_layer_tok_embd_s) emb=ggml_scale(ctx0,emb,model.per_layer_tok_embd_scale);
        cb(emb,"ple_embd",-1);
        return emb;
    }
    ple_inp->rows = ggml_new_tensor_1d""",
    )
    if src.count("mosaic_mtp.reader") != 3:
        raise ValueError("Unsupported source")
    shutil.copyfile(Path(__file__).with_name("row-reader.h"), base / "row-reader.h")
    helper.write_text(
        helper.read_text().replace(
            "struct mosaic_head {",
            '#include "row-reader.h"\nstruct mosaic_head {\n    mosaic_reader reader;',
        )
    )
    file.write_text(src)


if __name__ == "__main__":
    install(sys.argv[1])
