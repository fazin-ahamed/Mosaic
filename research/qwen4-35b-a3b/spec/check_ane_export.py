"""Build and round-trip the actual Core ML DFlash projection without device claims."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import coremltools as ct
import numpy as np

out = Path(os.environ["H2_OUTPUT_DIR"])
refresh = Path(__file__).resolve().parents[1] / "frontier/refresh"
sys.path.insert(0, str(refresh / "publish/mlx"))
from draft_ane import convert, CHANNELS, ROWS, OUTPUT

with (refresh / "draft/model.safetensors").open("rb") as f:
    try:
        identity = hashlib.file_digest(f, "sha256").hexdigest()
        assert identity == "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
        f.seek(0)
        size = int.from_bytes(f.read(8), "little")
        fc = json.loads(f.read(size))["fc.weight"]
        assert fc["dtype"] == "BF16" and fc["shape"] == [OUTPUT, CHANNELS]
        f.seek(8 + size + fc["data_offsets"][0])
        a = np.fromfile(f, "<u2", OUTPUT * CHANNELS).reshape(OUTPUT, CHANNELS)
        w = (a.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
    finally:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
model = convert(w, export_only=True)
with tempfile.TemporaryDirectory(dir=out) as temp:
    path = str(Path(temp) / "projection.mlpackage")
    model.save(path)
    spec = ct.utils.load_spec(path)
    x, = spec.description.input
    y, = spec.description.output
    assert x.name == "taps" and list(x.type.multiArrayType.shape) == [1,CHANNELS,1,ROWS]
    assert y.name == "projected" and list(y.type.multiArrayType.shape) == [1,OUTPUT,1,ROWS]
    assert x.type.multiArrayType.dataType == y.type.multiArrayType.dataType == ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    fn = spec.mlProgram.functions["main"]
    ops = [op.type for op in fn.block_specializations[fn.opset].operations if op.type != "const"]
    assert ops == ["conv"], ops
    report = dict(coremltools=ct.__version__, draft_sha256=identity, input=list(x.type.multiArrayType.shape),
                  output=list(y.type.multiArrayType.shape), ops=ops, placement="unverified", device_execution=False)
    (out / "export.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)
