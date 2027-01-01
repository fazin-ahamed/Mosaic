"""Run the archived retrieval prompt from scratch through native Studio."""
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

from native import HERE, select


def receipt(backend, model, document):
    cmd = [sys.executable, str(HERE/"native.py"), "--qualify-128k", str(model), str(document)]
    result = subprocess.run(cmd, env=dict(os.environ, MOSAIC_BACKEND=backend),
                            stdout=subprocess.PIPE, check=True)
    record = json.loads(result.stdout.splitlines()[-1])
    if (record["input_tokens"] != 130560 or record["visible_decode_tokens"] != 255
            or record["backend"] != "MSC Unified · serial " + {
                "cuda":"CUDA", "vulkan":"Vulkan", "hip":"HIP",
                "metal":"Metal", "metal-direct":"Metal-direct"}[backend]):
        raise ValueError("Unexpected native receipt")
    return record


def compare(records):
    if len({(r["prompt_sha256"], r["output_sha256"]) for r in records}) != 1:
        raise ValueError("Token, text, prompt or stop mismatch. Discard the candidate.")
    for r in records:
        r["visible_decode_tok_s"] = 255/r["decode_s"]
        r["request_tok_s"] = 256/r["request_s"]
    return records


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Pass the first verified Unified GGUF shard")
    model = Path(sys.argv[1]).resolve(strict=True)
    if platform.system() == "Darwin":
        modes = ["metal", "metal-direct"]
    else:
        import shutil
        modes = [select(platform.system(), os.getenv("MOSAIC_BACKEND"), shutil.which("nvidia-smi"))]
    with tempfile.TemporaryDirectory() as tmp:
        document = Path(tmp)/"archive.txt"
        rng = random.Random(813)
        document.write_bytes("".join(f"Item {i} is stored in room {rng.randrange(100)}, shelf {rng.randrange(80)}.\n"
                                     for i in range(12000)).encode())
        runs = [receipt(mode, model, document) for mode in modes]
    print(json.dumps(dict(platform=platform.platform(),paired=len(runs)>1,runs=compare(runs)),indent=2))


if __name__ == "__main__":
    main()
