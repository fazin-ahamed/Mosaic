"""Export and check Core ML proposal heads. No authority over target token selection."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

VOCABS = (151936, 248320)
UNITS = ("CPU_ONLY", "CPU_AND_NE", "CPU_AND_GPU", "ALL")
K = 16


def boundaries(vocab, tiled):
    if not K + 1 <= vocab <= np.iinfo(np.int32).max:
        raise ValueError("Unsupported vocabulary")
    n = (vocab + 65535) // 65536 if tiled else 1
    return [(i * vocab // n, (i + 1) * vocab // n) for i in range(n)]


def convert(vocab, tiled=False, *, control=False):
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    spans = boundaries(vocab, tiled)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, vocab, 1, 1), dtype=types.fp16)],
                opset_version=ct.target.macOS14)
    def head(scores):
        vals, ids = [], []
        for begin, end in spans:
            x = mb.slice_by_index(x=scores, begin=[0, begin, 0, 0], end=[1, end, 1, 1]) if tiled else scores
            y, i = mb.topk(x=x, axis=1, k=K+1, ascending=False,
                           output_indices_dtype="uint16" if tiled else "int32")
            if tiled:
                i = mb.add(x=mb.cast(x=i, dtype="int32"), y=np.int32(begin))
            vals.append(y)
            ids.append(i)
        if tiled:
            return mb.concat(values=vals, axis=1), mb.concat(values=ids, axis=1)
        return vals[0], ids[0]

    pipeline = ct.PassPipeline.DEFAULT
    if not control:
        pipeline.remove_passes({"common::add_int16_cast"})
    return ct.convert(head, source="milinternal", convert_to="mlprogram", skip_model_load=True,
                      minimum_deployment_target=ct.target.macOS14, compute_precision=ct.precision.FLOAT16,
                      pass_pipeline=pipeline)


def audit(spec, vocab, tiled):
    from coremltools.proto import MIL_pb2, FeatureTypes_pb2
    spans = boundaries(vocab, tiled)
    f = spec.mlProgram.functions["main"]
    block = f.block_specializations[f.opset]
    types = [(op.type, [MIL_pb2.DataType.Name(v.type.tensorType.dataType) for v in op.outputs])
             for op in block.operations if op.type != 'const']
    wires = [t[-1] for op, t in types if op == "topk"]
    if len(wires) != len(spans):
        raise ValueError("Unexpected number of elections")
    for (lo, hi), wire in zip(spans, wires):
        if wire != "INT32" and not (wire == "UINT16" and hi-lo <= 65536):
            raise ValueError(f"Unsafe {wire} for {hi-lo} choices")
    if [t for op, t in types if op == 'add'] != [['INT32']] * (len(spans)-1):
        raise ValueError("Tile offsets must be added in INT32")
    if any(t != ["INT32"] for op, t in types if op == 'cast'):
        raise ValueError("Unexpected cast in proposal path")
    if tiled and [t for op, t in types if op == 'concat'] != [["FLOAT16"], ["INT32"]]:
        raise ValueError("Unexpected tile packet types")
    inputs = spec.description.input
    outputs = spec.description.output
    expected = [1, len(spans)*(K+1), 1, 1]
    fp16 = FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    if (len(inputs) != 1 or inputs[0].name != "scores"
            or list(inputs[0].type.multiArrayType.shape) != [1,vocab,1,1]
            or inputs[0].type.multiArrayType.dataType != fp16
            or len(outputs) != 2 or outputs[0].type.multiArrayType.dataType != fp16
            or outputs[1].type.multiArrayType.dataType != FeatureTypes_pb2.ArrayFeatureType.INT32
            or any(list(o.type.multiArrayType.shape) != expected for o in outputs)):
        raise ValueError("Unexpected external head signature")
    return types


def reference(scores):
    return np.argsort(-scores.astype(np.float32), kind="stable")[:K].astype(np.int32)


def merge(scores, values, ids, tiled):
    """Merge sorted proposals. The extra candidate exposes a cutoff tie."""
    if scores.ndim != 1 or scores.dtype != np.float16 or not np.isfinite(scores).all():
        raise ValueError("Expected finite FP16 scores")
    spans = boundaries(len(scores), tiled)
    if (ids.dtype != np.int32 or ids.size != (K+1)*len(spans)
            or values.dtype != np.float16 or values.shape != ids.shape):
        raise ValueError("Invalid candidate packet")
    for (lo, hi), batch in zip(spans, ids.reshape(len(spans), -1)):
        if batch.min() < lo or batch.max() >= hi or len(np.unique(batch)) != len(batch):
            raise ValueError("Out-of-tile or repeated ID")
    idx = ids.reshape(-1)
    vals = values.reshape(-1)
    if not np.array_equal(scores[idx], vals):
        raise ValueError("ID and score disagree")
    order = np.lexsort((idx, -vals.astype(np.float32)))
    if vals[order[K-1]] == vals[order[K]]:
        return reference(scores)
    return idx[order[:K]]


def vectors(vocab):
    rng = np.random.default_rng(93)
    for lo, hi in boundaries(vocab, True):
        for ix in (lo, hi - 1):
            s = np.zeros(vocab, np.float16)
            s[(ix + np.arange(K+1)) % vocab] = np.arange(K+1, 0, -1)
            yield s
    yield np.zeros(vocab, np.float16)
    tie = np.zeros(vocab, np.float16)
    tie[-K-2:] = 3
    yield tie
    for _ in range(8):
        yield rng.standard_normal(vocab).astype(np.float16)


def export(root):
    import coremltools as ct
    report = {}
    for v in VOCABS:
        for kind in ("i32", "tiles"):
            path = root / f"head-{v}-{kind}.mlpackage"
            tiled = kind == "tiles"
            model = convert(v, tiled)
            model.save(str(path))
            report[path.name] = audit(ct.utils.load_spec(str(path)), v, tiled)
    return report


def compute_plan(model):
    """Core ML's plan is diagnostic. Actual placement needs an on-device trace."""
    try:
        from coremltools.models.compute_plan import MLComputePlan
        plan = MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=model.compute_unit)
        ops = []
        for op in plan.model_structure.program.functions["main"].block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            ops.append(dict(op=op.operator_name,
                            preferred=type(usage.preferred_compute_device).__name__ if usage else None,
                            supported=[type(d).__name__ for d in usage.supported_compute_devices] if usage else []))
        return {"operations": ops}
    except (ImportError, AttributeError, KeyError, ValueError, RuntimeError, OSError) as exc:
        return {"unavailable": str(exc)}


def check_predictions(model, spec, vocab, tiled, cases):
    for x in vectors(vocab):
        expected = reference(x)
        begin = perf_counter_ns()
        result = model.predict({"scores":x.reshape(1, vocab, 1, 1)})
        vals, ids = (np.asarray(result[o.name]) for o in spec.description.output)
        case = dict(expected=expected.tolist(), returned=ids.ravel().tolist())
        cases.append(case)
        merged = merge(x, vals, ids, tiled)
        case.update(predict_merge_ms=(perf_counter_ns()-begin)/1e6, merged=merged.tolist())
        if not np.array_equal(merged, expected):
            raise ValueError(f"TopK mismatch at case {len(cases)}")


def native(root):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("A native Apple silicon Mac is required for prediction")
    import coremltools as ct
    report = {"os":platform.platform(), "coremltools":ct.__version__, "placement":"unverified", "checks":{}}
    for v in VOCABS:
        for kind in ("i32", "tiles"):
            path = root / f"head-{v}-{kind}.mlpackage"
            spec = ct.utils.load_spec(str(path))
            tiled = kind == "tiles"
            audit(spec, v, tiled)
            for unit in UNITS:
                model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, unit))
                run = dict(plan=compute_plan(model), cases=[], passed=False)
                report["checks"][f"{v}-{kind}-{unit}"] = run
                try:
                    check_predictions(model, spec, v, tiled, run["cases"])
                    run["passed"] = True
                finally:
                    (root/"native.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("export", "native"))
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    report = (export if args.mode == "export" else native)(args.directory)
    (args.directory / (args.mode+".json")).write_text(json.dumps(report, indent=2)+"\n")
    print(f"{args.mode} checks saved in {args.directory}")
