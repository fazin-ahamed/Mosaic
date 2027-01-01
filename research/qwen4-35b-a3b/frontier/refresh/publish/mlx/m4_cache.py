"""Immutable decode-only Q4 cache. Routed still owns all target arithmetic."""
from time import perf_counter_ns
from pathlib import Path
import numpy as np
import mlx.core as mx
from experts import Routed
from m4_placement import calibration, next_cache, plan, recent_scores

MIB = 1 << 20
MAX_LEASE = 540*MIB
LIMIT = 10_000_000_000


def lease(budget, observed, reserve):
    if min(budget, observed, reserve) < 0 or budget > MAX_LEASE:
        raise ValueError("Invalid expert lease")
    if observed + reserve > LIMIT:
        raise MemoryError("No headroom under the workload limit")
    return min(budget, LIMIT-observed-reserve)


def geometry(arrays):
    planes = [a for p in ("up_proj","gate_proj","down_proj") for a in arrays[p]]
    n = len(planes[0])
    if len(planes)!=9 or not n or any(len(a)!=n or not a.flags.c_contiguous for a in planes):
        raise ValueError("Expected nine dense expert planes")
    return n, sum(a[0].nbytes for a in planes)


class BlockRouted(Routed):
    def __init__(self, activation, arrays, slots, *, pinned=None, score=None, last_touch=False):
        super().__init__(activation, arrays)
        self.count, self.size_B = geometry(arrays)
        if not 0 <= slots <= self.count or sum((pinned is not None,score is not None,last_touch))>1:
            raise ValueError("Invalid cache policy")
        if pinned is not None and (pinned.shape != (self.count,) or pinned.dtype!=bool or pinned.sum()>slots):
            raise ValueError("Invalid placement")
        if score is not None and (score.ndim not in (1,2) or score.shape[-1]!=self.count or not np.isfinite(score).all()):
            raise ValueError("Invalid repeat scores")
        self.capacity, self.pinned, self.score = slots, pinned, score
        self.last_touch = last_touch
        # Plain Python ownership. MLX modules must not treat the cache as model parameters.
        object.__setattr__(self, "_hot", {})
        self.enabled = False
        self.requests = self.hits = self.admissions = self.fetch_ns = 0

    def _routes(self, raw):
        ids,inverse = super()._routes(raw)
        score = self.score
        if self.enabled and len(ids)>=self.capacity and self.capacity:
            if self.last_touch:
                if ids[0]<0 or ids[-1]>=self.count:
                    raise ValueError("Invalid expert ID")
                score = np.full(self.count,-1)
                np.maximum.at(score,raw.ravel(),np.arange(raw.size))
            elif score is not None and score.ndim==2:
                score = recent_scores(raw.reshape(-1,raw.shape[-1]),score)
        object.__setattr__(self,"_priority",score)
        return ids,inverse

    def _planes(self, name, ids):
        if not self.enabled or not self.capacity:
            if self.enabled and name=="up_proj":
                self.requests += len(ids)
            return super()._planes(name,ids)
        if ids[0]<0 or ids[-1]>=self.count:
            raise ValueError("Invalid expert ID")
        start = perf_counter_ns()
        hot = self._hot
        if name == "up_proj":
            self.requests += len(ids)
            self.hits += sum(i in hot for i in ids)
            if self.pinned is None:
                keep = next_cache(tuple(hot), ids, self.capacity, self._priority)
            else:
                keep = tuple(hot) + tuple(i for i in ids if self.pinned[i] and i not in hot)
            # Preserve any hit for this block even if it leaves the cache afterwards.
            object.__setattr__(self, "_keep", keep)
            needed = set(ids).union(keep)
            for i in tuple(hot):
                if i not in needed:
                    del hot[i]
            for i in keep:
                if i not in hot:
                    hot[i] = {}
                    self.admissions += 1
        # Group consecutive streamed rows. A retained expert owns just its own
        # buffers, never a view into a larger temporary packet.
        planes = self._arrays[name]
        parts = []
        j = 0
        while j < len(ids):
            i = ids[j]
            if i in hot:
                if name not in hot[i]:
                    hot[i][name] = tuple(mx.array(a[i:i+1]) for a in planes)
                parts.append(hot[i][name])
                j += 1
            else:
                end = j+1
                while end<len(ids) and ids[end] not in hot:
                    end += 1
                parts.append(tuple(mx.array(a[ids[j:end]]) for a in planes))
                j = end
        merged = parts[0] if len(parts)==1 else tuple(mx.concatenate(p, axis=0) for p in zip(*parts))
        if name=="down_proj":
            object.__setattr__(self, "_hot", {i:hot[i] for i in self._keep})
        self.fetch_ns += perf_counter_ns()-start
        return merged


def install(model, width, budget, policy):
    if policy == "stock":
        return [], {"bytes":0}
    if width not in (1,4,8) or not 0 <= budget <= MAX_LEASE:
        raise ValueError("Invalid profile")
    layers = [l.mlp for l in model.model.layers]
    originals = [l.switch_mlp for l in layers]
    if len(layers)!=40 or any(type(e) is not Routed or geometry(e._arrays)!=(256,1769472) for e in originals):
        raise ValueError("Calibration requires pinned 40-layer Q4 routed model")
    mask = scores = None
    if policy in ("repeat","recent","layer_lru","last_touch"):
        slots = [budget//40//1769472]*40
        info = dict(bytes=sum(slots)*1769472)
        if policy in ("repeat","recent"):
            with np.load(Path(__file__).with_name("m4_counts.npz"), allow_pickle=False) as f:
                scores = f[f"r{width}"] if policy=="repeat" else f[f"a{width}"].transpose(1,0,2)
            shape = (40,256) if policy=="repeat" else (40,width,256)
            if scores.shape!=shape or np.any((scores<0)|(scores>1)):
                raise ValueError("Invalid repeat scores")
    else:
        freq = calibration(width if policy=="robust" else 1)
        mask,info = plan(freq, 1769472, budget, mode=policy)
        slots = mask.sum(axis=1).tolist()
    engines = [BlockRouted(e.activation,e._arrays,slots[i],
                pinned=None if mask is None else mask[i],
                score=None if scores is None else scores[i],last_touch=policy=="last_touch")
               for i,e in enumerate(originals)]
    for l,e in zip(layers,engines,strict=True):
        l.switch_mlp = e
    return engines,info


def ledger(engines):
    return dict(requests=sum(e.requests for e in engines), hits=sum(e.hits for e in engines),
                admissions=sum(e.admissions for e in engines),
                retained_B=sum(len(e._hot)*e.size_B for e in engines),
                logical_cold_B=sum((e.requests-e.hits)*e.size_B for e in engines),
                host_gather_ns=sum(e.fetch_ns for e in engines))
