"""Optional PLE lookup for an already loaded, lazy MLX-LM Qwen4 text model."""
import numpy as np
import mlx.core as mx
from verify_split import header

SIZES = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
         10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
         10000261, 10000271, 10000303, 10000339)


class Q8Rows:
    def __init__(self, path, dtype=mx.bfloat16):
        if not __debug__:
            raise RuntimeError("GGUF validation requires Python assertions")
        with open(path, 'rb') as f:
            _, tensors = header(f)
        if tensors != {'per_layer_token_embd.weight':
                       ((128, 160003584), 8, 192, 21760487424)}:
            raise ValueError('Expected the Qwen4 MSC Q8_0 second split')
        self.table = np.memmap(path, mode='r', offset=192, dtype=np.int8,
                               shape=(160003584, 4, 34))
        self.offsets = np.cumsum((0,) + SIZES[:-1])
        self.dtype = dtype

    def __call__(self, rows):
        ids = np.asarray(rows)
        if (ids.shape[-1:] != (16,) or ids.dtype.kind not in 'iu'
                or (ids < 0).any() or (ids >= SIZES).any()):
            raise ValueError('Invalid head-local row indices')
        blocks = self.table[ids.astype(np.int64, copy=False) + self.offsets]
        scales = blocks[..., :2].view('<f2').astype(np.float32)
        values = blocks[..., 2:] * scales
        return mx.array(values.reshape(*ids.shape[:-1], 2048)).astype(self.dtype)


def attach(embedding, path, dtype=mx.bfloat16):
    """Call on the single PLE ple_embedding after lazy loading with the hook installed."""
    if tuple(embedding.head_vocab_sizes) != SIZES or len(embedding.ngram_embedding) != 16:
        raise ValueError('Incompatible Qwen4 PLE layout')
    if 'msc_rows' not in type(embedding).__call__.__code__.co_names:
        raise ValueError('Install the MLX-LM hook before importing the model')
    embedding.msc_rows = Q8Rows(path, dtype)
    embedding.ngram_embedding = []


if __name__ == '__main__':
    import sys
    from pathlib import Path
    path = Path(sys.argv[1])
    source = path.read_text()
    anchor = '        rows = mx.concatenate(rows, axis=-1)\n'
    body = '        if hasattr(self, "msc_rows"):\n            return self.msc_rows(rows)\n'
    if source.count(anchor) != 1 or 'class NGramEmbedding(' not in source or 'table(rows[..., h])' not in source:
        raise SystemExit('Unsupported mlx_lm Qwen4 layers.py')
    if anchor + body not in source:
        path.write_text(source.replace(anchor, anchor + body))
