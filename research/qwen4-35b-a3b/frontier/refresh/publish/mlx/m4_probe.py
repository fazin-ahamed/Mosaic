"""Trained Q4 operator probe, separate from whole-model decoding."""
import json
import platform
import resource
import time
from statistics import median
import numpy as np
import mlx.core as mx
from experts import Routed
from m4_cache import BlockRouted, ledger


def measure(act, arrays, embeddings, out):
    rng = np.random.default_rng(29)
    report = dict(machine=platform.machine(), system=platform.system(), device=str(mx.default_device()), cases={})
    reference = Routed(act, arrays)
    for width in (1,2,4,8):
        rows = []
        for i in range(12):
            ids = np.array([rng.permutation(8) for _ in range(width)], dtype=np.uint32)
            if i%3:
                ids[ids>=5] = i%5
            x = embeddings[mx.array((np.arange(width)+i)%16)][None]
            ix = mx.array(ids[None])
            mx.eval(x,ix)
            y = reference(x,ix)
            mx.eval(y)
            assert y.dtype==mx.bfloat16
            rows.append((x,ix,np.asarray(y.view(mx.uint16)).tobytes()))
        for name,model in [
            ("stock",reference),
            ("static",BlockRouted(act,arrays,4,pinned=np.arange(8)%2==0)),
            ("layer_lru",BlockRouted(act,arrays,4)),
            ("last_touch",BlockRouted(act,arrays,4,last_touch=True)),
            ("repeat",BlockRouted(act,arrays,4,score=rng.random(8))),
            ("recent",BlockRouted(act,arrays,4,score=rng.random((width,8)))),
            ("full",BlockRouted(act,arrays,8))]:
            # Check cold prefill before activating any lease.
            x,ix,target = rows[0]
            assert np.asarray(model(x,ix).view(mx.uint16)).tobytes()==target
            if model is not reference:
                assert not model._hot
                model.enabled = True
            mx.synchronize()
            mx.clear_cache()
            mx.reset_peak_memory()
            usage = resource.getrusage(resource.RUSAGE_SELF)
            times = []
            for x,ix,target in rows:
                start = time.perf_counter_ns()
                y = model(x,ix)
                mx.eval(y)
                mx.synchronize()
                times.append(time.perf_counter_ns()-start)
                assert np.asarray(y.view(mx.uint16)).tobytes()==target, (name,width)
                if model is not reference:
                    assert len(model._hot)<=model.capacity
                    assert all(len(p)==3 for p in model._hot.values())
            end = resource.getrusage(resource.RUSAGE_SELF)
            result = dict(ns=times,median_ns=median(times),minflt=end.ru_minflt-usage.ru_minflt,
                          majflt=end.ru_majflt-usage.ru_majflt,mlx_peak_B=mx.get_peak_memory())
            if model is not reference:
                result.update(ledger([model]))
                assert result["hits"]>0
            report["cases"][f"{name}-{width}"] = result
        print("rows",width,"BF16 byte parity, median us",
              {k:v["median_ns"]/1000 for k,v in report["cases"].items() if k.endswith(f"-{width}")})
    (out/"probe.json").write_text(json.dumps(report,indent=2)+"\n")
