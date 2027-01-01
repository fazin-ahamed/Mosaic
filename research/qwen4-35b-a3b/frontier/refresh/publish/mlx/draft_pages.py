"""Read selected Qwen4 draft head pages in-place. Never used for verification."""
from collections import OrderedDict
import mlx.core as mx
import mlx.nn as nn

PAGE = 64
PREFIX = 49152
SPECIAL = 248000
VOCAB = 248320
CAPACITY = 128


def project(head, x, pages, metal):
    """Treat 64 consecutive output rows as a routed matrix, one route per page."""
    n, k = x.shape
    if (n not in (1, 2, 3) or k % 512 or x.dtype != mx.bfloat16
            or head.bits != 4 or head.group_size != 64 or head.mode != "affine"
            or "bias" in head or head.weight.dtype != mx.uint32
            or head.scales.dtype != mx.bfloat16 or head.biases.dtype != mx.bfloat16
            or head.weight.shape != (VOCAB, k // 8)
            or head.scales.shape != (VOCAB, k // 64) or head.biases.shape != head.scales.shape):
        raise ValueError("Expected bias-free affine Q4/64 Qwen4 head and 1–3 BF16 rows")
    count = pages.size
    if not metal:
        planes = [v.reshape(VOCAB // PAGE, PAGE, -1) for v in (head.weight, head.scales, head.biases)]
        scores = mx.gather_qmm(x[None], *planes, lhs_indices=mx.zeros_like(pages),
                               rhs_indices=pages, transpose=True, group_size=64, bits=4)
        return scores.transpose(1, 0, 2).reshape(n, -1)

    # The grid spans pages, not tokens. Keep count dynamic to avoid recompiling
    # the shader as recent IDs change. Each SIMD group shares two output rows.
    from route_tiles import kernel
    return kernel(draft=True)(inputs=[x, pages, head.weight, head.scales, head.biases],
                    template=[("K", k), ("N", PAGE), ("R", n)],
                    grid=(16 * PAGE, count, 1), threadgroup=(64, 1, 1),
                    output_shapes=[(n, count * PAGE)], output_dtypes=[mx.bfloat16])[0]


class DraftPages:
    def __init__(self, head, metal, *, compact_top=False):
        if not isinstance(head, nn.QuantizedLinear):
            raise ValueError("Expected quantized proposal head")
        if metal and not mx.metal.is_available():
            raise RuntimeError("Metal device required")
        self.head = head
        self.metal = metal
        if compact_top and not metal:
            raise ValueError("The compact selector requires Metal")
        self.compact_top = compact_top

    def reset(self, prompt):
        self.recent = OrderedDict()
        self.index = None
        self.cooldown = self.misses = self.full = self.packets = self.scanned = 0
        self.top_packets = 0
        self.observe(prompt[-2048:], prompt=True)

    def observe(self, ids, *, prompt=False):
        for token in ids:
            if not 0 <= token < VOCAB:
                raise ValueError("Invalid committed Qwen4 ID")
            if PREFIX <= token < SPECIAL:
                page = token // PAGE
                if page in self.recent:
                    self.recent.move_to_end(page)
                    continue
                if not prompt and self.packets and not self.cooldown:
                    self.misses += 1
                    self.cooldown = 4
                self.index = None
                self.recent[page] = None
                if len(self.recent) > CAPACITY:
                    self.recent.popitem(last=False)

    def pages(self):
        if self.index is None:
            self.index = mx.array([*range(PREFIX // PAGE), *sorted(self.recent),
                                   *range(SPECIAL // PAGE, VOCAB // PAGE)], dtype=mx.uint32)
        return self.index

    def candidates(self, h):
        if self.cooldown:
            self.cooldown -= 1
            self.full += 1
            pages = None
            logits = self.head(h)
        else:
            pages = self.pages()
            logits = project(self.head, h, pages, self.metal)
            self.packets += 1
        self.scanned += logits.shape[-1]
        if self.compact_top:
            from draft_top import shortlist
            local, scores = shortlist(logits)
            self.top_packets += 1
        else:
            local = mx.argpartition(-logits, 15, axis=-1)[:, :16]
            scores = mx.take_along_axis(logits, local, axis=-1).astype(mx.float32)
        ids = local if pages is None else pages[local // PAGE] * PAGE + local % PAGE
        return ids, scores

    def stats(self):
        return dict(page_packets=self.packets, full_packets=self.full, page_misses=self.misses,top_packets=self.top_packets,
                    draft_head_rows=self.scanned, draft_head_backend="metal" if self.metal else "mlx")
