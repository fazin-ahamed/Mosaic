"""Decode-only static placements. Fit on complete training blocks, never on future routes."""
from pathlib import Path
import numpy as np


def blocks(trace, width, experts):
    x = np.asarray(trace)
    if (x.ndim != 3 or x.dtype.kind not in "iu" or not x.size or width < 1
            or x.min() < 0 or x.max() >= experts):
        raise ValueError("Invalid route trace")
    for i in range(0, len(x), width):
        # Distinct objects, even when one expert appears in every row of a block.
        yield np.unique(x[i:i+width].astype(np.int64) + np.arange(x.shape[1])[:, None]*experts)


def frequencies(trace, width, experts):
    if len(trace) % width:
        raise ValueError("Incomplete training block")
    hits = np.zeros((trace.shape[1], experts), dtype=np.int64)
    for block in blocks(trace, width, experts):
        hits.flat[block] += 1
    return hits / (len(trace)//width)


def plan(freq, sizes, budget, *, cold=None, slots=None, mode="robust"):
    """Two independent calibration documents. Cold defaults to logical transfer bytes."""
    f = np.asarray(freq, dtype=float)
    if f.ndim != 3 or f.shape[0] != 2 or not np.isfinite(f).all() or np.any((f<0)|(f>1)):
        raise ValueError("Expected two layers-by-experts probability tables")
    layers, experts = f.shape[1:]
    b = np.broadcast_to(sizes, f.shape[1:])
    work = f * (b if cold is None else np.broadcast_to(cold, b.shape))
    totals = work.sum(axis=(1,2), keepdims=True)
    if (not isinstance(budget, (int, np.integer)) or budget < 0 or b.dtype.kind not in 'iu'
            or np.any(b <= 0) or not np.isfinite(work).all() or np.any(work<0) or np.any(totals<=0)):
        raise ValueError("Invalid cost, size or budget")
    caps = np.broadcast_to(experts if slots is None else slots, (layers,))
    if caps.dtype.kind not in 'iu' or np.any(caps < 0):
        raise ValueError("Invalid slot limits")
    if mode not in ("robust", "uniform", "pooled", "first"):
        raise ValueError("Unknown placement")
    benefit = work / totals
    best = None
    for i in (range(11) if mode == "robust" else [10 if mode == "first" else 5]):
        density = (i*benefit[0] + (10-i)*benefit[1]) / b
        used = 0
        chosen = np.zeros(b.shape, dtype=bool)
        per_layer = [0]*layers
        used_slots = [0]*layers
        for k in np.argsort(-density.ravel(), kind="stable"):
            if density.flat[k] <= 0:
                break
            layer = k//experts
            cost = int(b.flat[k])
            if used_slots[layer] >= caps[layer] or used + cost > budget:
                continue
            if mode == "uniform" and per_layer[layer] + cost > budget//layers:
                continue
            chosen.flat[k] = True
            used += cost
            per_layer[layer] += cost
            used_slots[layer] += 1
        score = (float((benefit*chosen).sum(axis=(1,2)).min()), -abs(i-5))
        if best is None or score > best:
            best, result = score, (chosen, dict(bytes=used, alpha=i/10, train_min=score[0]))
    return result


def calibration(width, path=Path(__file__).with_name("m4_counts.npz")):
    with np.load(path, allow_pickle=False) as data:
        f = data[f"w{width}"]
        if f.shape != (2,40,256) or data["train_rows"].item() != 4096:
            raise ValueError("Wrong calibration geometry")
        return f


def repeat_score(traces, width, experts):
    """Estimate P(next block uses e | this block uses e), never crossing a document."""
    shape = (traces[0].shape[1], experts)
    count = np.zeros(shape, np.int64)
    again = np.zeros(shape, np.int64)
    for trace in traces:
        if trace.shape[1] != len(count) or len(trace)%width:
            raise ValueError("Mismatched training trace")
        prev = None
        for current in blocks(trace, width, experts):
            if prev is not None:
                count.flat[prev] += 1
                again.flat[np.intersect1d(prev, current, assume_unique=True)] += 1
            prev = current
    # Zero for unseen experts and shrink estimates based on few opportunities.
    return again/(count+2)


def next_cache(old, ids, slots, score):
    """Ordered oldest first. Select within simultaneous requests before evicting."""
    if not slots:
        return ()
    if len(ids) >= slots:
        if score is None:
            return tuple(ids[-slots:])
        return tuple(ids[np.argsort(score[ids], kind="stable")[-slots:]])
    return tuple(dict.fromkeys((*ids[::-1], *old[::-1])))[:slots][::-1]


def age_score(traces, width, experts):
    """Next-block probability conditioned on the last row that requested this expert."""
    layers = traces[0].shape[1]
    count = np.zeros((width,layers*experts),np.int64)
    hits = np.zeros_like(count)
    for trace in traces:
        if trace.shape[1]!=layers or len(trace)%width:
            raise ValueError("Mismatched training trace")
        prev = None
        for j,ids in enumerate(blocks(trace,width,experts)):
            if prev is not None:
                count[age[prev],prev] += 1
                again = np.intersect1d(prev,ids,assume_unique=True)
                hits[age[again],again] += 1
            age = np.full(layers*experts,width)
            rows = trace[j*width:(j+1)*width]+np.arange(layers)[:,None]*experts
            np.minimum.at(age,rows,np.arange(width)[::-1,None,None])
            prev = ids
    # Shrink noisy expert estimates toward the pooled rate for each age.
    prior = hits.sum(1,keepdims=True)/np.maximum(count.sum(1,keepdims=True),1)
    return ((hits+8*prior)/(count+8)).reshape(width,layers,experts)


def recent_scores(raw, table):
    """Use real chronological rows, independent of sorted compact projection IDs."""
    width,experts = table.shape
    if raw.ndim!=2 or raw.min()<0 or raw.max()>=experts:
        raise ValueError("Bad route block")
    age = np.full(experts,width-1)
    np.minimum.at(age,raw,np.arange(len(raw))[::-1,None])
    return table[age,np.arange(experts)]
