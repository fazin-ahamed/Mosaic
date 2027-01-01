"""Map the pinned expert shapes in the release and local test loaders."""

def patch_loader(loader):
    original=loader.read_text()
    start=original.index('        if (std::sscanf(key.c_str(),"blk.%d.",&layer)==1 && layer>=0 && layer<n &&')
    end=original.index('key.find("_exps.weight")!=std::string::npos) {',start)+len('key.find("_exps.weight")!=std::string::npos) {')
    loader.write_text(original[:start]+'''        const char * mask = std::getenv("MOSAIC_LAYER_MAP");
        const char * spill = std::getenv("MOSAIC_SPILL");
        const char * extra = std::getenv("MOSAIC_RING_EXTRA");
        if (extra && spill) throw std::runtime_error("Cannot combine ring extension and spill");
        if (extra) spill=extra;
        if (spill && (mask || n!=24 || spill[0]<'1' || spill[0]>'8' || spill[1]))
            throw std::runtime_error("Expected 24 fixed layers plus 1..8 extra host layers");
        if (mask) {
            const std::string bits(mask);
            int count = 0;
            for (char bit : bits) count += bit == '1';
            if (bits.size()!=24 || bits.find_first_not_of("01")!=std::string::npos || count!=n)
                throw std::runtime_error("Invalid MOSAIC_LAYER_MAP");
        }
        if (std::sscanf(key.c_str(),"blk.%d.",&layer)==1 && layer>=0 &&
                (mask ? layer<24 && mask[layer]=='1' : layer<n+(spill ? spill[0]-'0' : 0)) &&
                key.find("_exps.weight")!=std::string::npos) {
            if (layer>=24) {
                const bool down=key.find("ffn_down_exps.weight")!=std::string::npos;
                if (t_meta.ne[0]!=(down?512:2048) || t_meta.ne[1]!=(down?2048:512) ||
                    t_meta.ne[2]!=256 || t_meta.ne[3]!=1 ||
                    t_meta.type!=(down?GGML_TYPE_IQ2_S:GGML_TYPE_IQ2_XS))
                    throw std::runtime_error("Unexpected extra host expert layout");
            }
            if (mask && (t_meta.ne[2]!=256 ||
                (t_meta.type!=GGML_TYPE_IQ2_XXS && t_meta.type!=GGML_TYPE_IQ2_XS)))
                throw std::runtime_error("Unsupported expert layout for route placement");'''+original[end:])
