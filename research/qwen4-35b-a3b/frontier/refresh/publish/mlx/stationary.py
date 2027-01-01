"""Opt-in single-token MLX path. Only activations are joined across experts."""
import os
import numpy as np
import mlx.core as mx
from engine import Engine
from experts import Routed


def budget(layers):
    mib = int(os.environ.get("MOSAIC_STATIONARY_MIB", "540"))
    if mib < 0:
        raise ValueError("MOSAIC_STATIONARY_MIB must be nonnegative")
    return (mib << 20) // layers


def project(x, packed):
    return mx.quantized_matmul(x, *packed, transpose=True, group_size=64, bits=4)


class Stationary(Engine):
    """Reuse independently allocated Q4 experts, with a per-layer byte limit."""
    def __init__(self, activation, arrays, slots, byte_limit):
        if not 0 <= slots <= 128 or byte_limit < 0:
            raise ValueError("Invalid expert cache budget")
        planes = [a for p in ("up_proj", "gate_proj", "down_proj") for a in arrays[p]]
        n = planes[0].shape[0]
        if not n or any(a.shape[0] != n for a in planes):
            raise ValueError("Inconsistent expert counts")
        size = sum(a.nbytes for a in planes) // n
        super().__init__(activation, arrays, min(slots, byte_limit // size), False)
        self.expert_bytes = size
        self.enabled = all(a.flags.c_contiguous for a in planes)
        self.checked = False
        self.calls = self.fallbacks = 0

    def _load(self, i):
        # Create the final two-dimensional operands once. Per-call MLX slicing
        # of a cached [1, rows, cols] plane can still allocate a complete copy.
        def operand(parts):
            w, s, b = (mx.array(a) for a in parts)
            return w, s.view(mx.bfloat16), b.view(mx.bfloat16)

        a = self._arrays
        paired = (np.concatenate((u[i], g[i])) for u, g in zip(a["up_proj"], a["gate_proj"]))
        return operand(paired), operand(t[i] for t in a["down_proj"])

    def _run(self, x, rows, order):
        # Keep independent buffers alive through completion. No views into a
        # batched allocation, no mutable Metal pointers or reusable scratch.
        z = x.reshape(1, -1)
        outputs = []
        for up_gate, down in rows:
            up, gate = mx.split(project(z, up_gate), 2, axis=-1)
            outputs.append(project(self.activation(up, gate), down))
        y = mx.concatenate([outputs[i] for i in order], axis=0).reshape(*x.shape[:-1], len(order), -1)
        mx.eval(y)
        return y

    def __call__(self, x, indices):
        if self.slots:
            return super().__call__(x, indices)
        if (not self.enabled or x.dtype != mx.bfloat16 or x.size != x.shape[-1]
                or indices.shape != (*x.shape[:-1], 8)):
            self.fallbacks += 1
            return Routed.__call__(self, x, indices)
        raw = np.asarray(indices)
        if raw.dtype.kind not in "iu" or raw.min() < 0 or raw.max() >= len(self._arrays["up_proj"][0]):
            raise ValueError("Bad expert route")
        ids, order = np.unique(raw, return_inverse=True)
        if len(ids) > self.capacity:
            self.fallbacks += 1
            return Routed.__call__(self, x, indices)
        # Protect hits from eviction, including the last one in route order.
        rows = [None] * len(ids)
        try:
            for j in sorted(range(len(ids)), key=lambda i: int(ids[i]) not in self._cache):
                e = int(ids[j])
                if e not in self._cache and len(self._cache) == self.capacity:
                    self._cache.popitem(last=False)
                rows[j] = self._expert(e)
            y = self._run(x, rows, order.ravel().tolist())
        except RuntimeError:
            self.enabled = False
            self._cache.clear()
            rows.clear()
            self.fallbacks += 1
            return Routed.__call__(self, x, indices)
        if not self.checked:
            ref = Routed.__call__(self, x, indices)
            if (ref.shape != y.shape or ref.dtype != y.dtype or
                    not mx.array_equal(ref.view(mx.uint16), y.view(mx.uint16)).item()):
                self.enabled = False
                self._cache.clear()
                self.fallbacks += 1
                return ref
            self.checked = True
        self.calls += 1
        return y
