"""Experimental MLX-LM server for the pinned 4-bit text checkpoint."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx

REPO = "mlx-community/Qwen4-35B-A3B-4bit-text"
REV = "a273992c21ffb7ce7fdfd67c360a6497d5bb364f"
from msc_mlx import SIZES, Q8Rows
FIELDS = {"weight": ("U32", np.uint32, 16), "scales": ("BF16", np.uint16, 2),
          "biases": ("BF16", np.uint16, 2)}


def open_rows(root):
    tables = {}
    for file in Path(root).glob("model*.safetensors"):
        with file.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n <= 100_000_000:
                raise ValueError("Invalid safetensors header")
            header = json.loads(f.read(n))
        for key, info in header.items():
            if ".ngram_embedding." not in key:
                continue
            _, index, field = key.rsplit(".", 2)
            size = SIZES[int(index)]
            kind, dtype, width = FIELDS[field]
            start, end = info["data_offsets"]
            if (info["dtype"] != kind or info["shape"] != [size, width]
                    or end-start != size*width*np.dtype(dtype).itemsize
                    or start < 0 or end+8+n > file.stat().st_size):
                raise ValueError(f"Unsupported table {key}")
            tables[int(index), field] = np.memmap(file, dtype, "r", 8+n+start, (size,width))
    if set(tables) != {(i,k) for i in range(16) for k in FIELDS}:
        raise ValueError("Expected 16 complete Qwen4 row shards")
    return tables


def gather(tables, ids, native=None):
    # One dequantization for all local heads, independent of prompt batch size.
    if native:
        w,s,b=map(mx.array,native(ids))
    else:
        w,s,b=(mx.array(np.stack([tables[h,k][ids[...,h]] for h in range(ids.shape[-1])],axis=-2))
               for k in FIELDS)
    return mx.dequantize(w,s.view(mx.bfloat16),b.view(mx.bfloat16),group_size=64,bits=4
                         ).reshape(*ids.shape[:-1], ids.shape[-1]*128)


def configure():
    from mlx_lm import models
    from mlx_lm.models.qwen4_exp import Model
    models.MODEL_REMAPPING["qwen4_moe"] = "qwen4_exp"
    sanitize = Model.sanitize
    def without_tables(self, weights):
        ple, = [layer.ple.ple_embedding for layer in self.model.layers if layer.ple is not None]
        if tuple(ple.head_vocab_sizes) != SIZES:
            raise ValueError("Unexpected Qwen4 table sizes")
        ple.ngram_embedding = []
        return sanitize(self,{k:v for k,v in weights.items() if ".ngram_embedding." not in k})
    Model.sanitize = without_tables


def desktop_context():
    cap=int(os.getenv("CTX","8192"))
    if not 512<=cap<=131072:raise SystemExit("CTX must be 512..131072")
    return cap


def main(benchmark=False):
    from huggingface_hub import snapshot_download
    from mlx_lm import server
    from mlx_lm.models.qwen4_exp import layers
    configure()
    from experts import stream
    count = int(os.getenv("EXPERT_LAYERS","24"))
    desktop=os.getenv("MOSAIC_DESKTOP")=="1"
    window=os.getenv("MOSAIC_MLX")=="window"
    step=8 if desktop else 16 if count else 128
    if window:
        from window import prompt_step
        step=prompt_step()
    if window and not mx.metal.is_available():raise ValueError("Window requires Metal")
    if desktop or window:
        cap=desktop_context()
        if count!=40 or os.getenv("MOSAIC_MLX","stock") not in ("stock","window") or os.getenv("Q8_ROWS"):
            raise ValueError("Use 40 streamed layers and native Q4 rows")
        mx.set_cache_limit((64 if desktop else 128)*1024**2)
    if os.getenv("MOSAIC_MLX")=="direct":mx.set_cache_limit(128*1024**2)
    if os.getenv("MOSAIC_MLX") in ("bounded","parallel","pipeline","duplex"):
        if count!=40:raise ValueError("Bounded mode requires EXPERT_LAYERS=40")
        mx.set_cache_limit(256*1024**2)
    if not 0 <= count <= 40:
        raise SystemExit("EXPERT_LAYERS must be between 0 and 40")
    if os.getenv("MOSAIC_MLX")=="stationary":
        from stationary import budget
        if not count: raise ValueError("Stationary mode requires streamed expert layers")
        mx.set_cache_limit(128*1024**2)
        print(f"Stationary Q4 cache budget {budget(count)*count/2**20:.2f} MiB across {count} layers")
    if os.getenv("MOSAIC_MLX") in ("paired","metal"):
        slots=int(os.getenv("MOSAIC_SLOTS","4"))
        if not 0<=slots<=128:
            raise ValueError("MOSAIC_SLOTS must be 0..128")
        mx.set_cache_limit(256*1024**2)
        print(f"Expert cache up to {slots*count*1.6875:.1f} MiB, allocator cache limit 256 MiB")
    print(f"MSC 4-bit | {mx.default_device()} | {count} streamed layers | {19.74-count*.453:.2f} GB static weights before overhead")
    side = os.getenv("Q8_ROWS")
    reader = Q8Rows(side) if side else None
    root = snapshot_download(REPO, revision=REV,
        ignore_patterns=["model-00002-of-00007.safetensors"] if side else None)
    tables = None if side else open_rows(root)
    native=None
    if tables and os.getenv("MOSAIC_MLX") in ("pipeline","duplex","window"):
        from fill import row_reader
        native=row_reader(tables)
    original = server.load

    def load(path, **kw):
        if str(path) not in (root, REPO, "default_model"):
            raise ValueError("Use model default_model")
        model, tokenizer, cfg = original(root, lazy=True, **kw)
        ple, = [layer.ple.ple_embedding for layer in model.model.layers if layer.ple is not None]
        def lookup(self, ids, cache=None):
            n, eos = self.ngram_size, self.eos_token_id
            prev = (cache[3] ^ eos if cache is not None and cache[3] is not None
                    else mx.full((ids.shape[0], n-1), eos, ids.dtype))
            history = mx.concatenate([prev, ids], axis=1)
            if cache is not None:
                cache[3] = layers._keep_last(history, n=n-1, lengths=cache.lengths) ^ eos
            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed = tokens[0] * self._mults[0]
            rows = []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s-1)*self.heads_per_ngram
                rows.append(mixed[...,None] % self._sizes[lo:lo+self.heads_per_ngram])
            ids = np.asarray(mx.concatenate(rows, axis=-1))
            return reader(ids) if reader else gather(tables, ids, native)
        type(ple).__call__ = lookup
        stream(model,root,count)
        if window:
            from hyperstream import compact
            compact(model)
        mx.eval(model.parameters())
        mx.clear_cache()
        return model, tokenizer, cfg

    if benchmark:
        return load(root,return_config=True)
    server.load = load
    if window:
        # CompactIndex is append-only and unpadded. Never merge or trim it.
        server.ResponseGenerator._is_batchable=lambda self,args: False
    if desktop or window:
        # The pinned server otherwise raises its wired limit at startup.
        server.maybe_set_recommended_wired_limit=lambda: None
        tokenize=server.ResponseGenerator._tokenize
        def checked(self,tokenizer,request,args):
            result=tokenize(self,tokenizer,request,args)
            if len(result[0])+args.max_tokens>cap:
                raise ValueError(f"Prompt plus requested output exceeds {cap} tokens")
            return result
        server.ResponseGenerator._tokenize=checked
    sys.argv = ["mlx_lm.server", "--model", root, "--host", "127.0.0.1",
                "--port", os.getenv("PORT","8080"), "--decode-concurrency", "1",
                "--prompt-concurrency", "1", "--prompt-cache-size", "0" if desktop or window else "1",
                "--prefill-step-size", str(step)]
    server.main()


if __name__ == "__main__":
    main()
