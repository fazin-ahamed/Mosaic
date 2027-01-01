"""Build the native release worker without relying on a CI host GPU."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
# windows-x86_64 entries in NVIDIA's redistrib_12.9.1.json.
PACKAGES = {
    "cuda_nvml_dev": ("12.9.79", "1894b70c5487a739c740929263fa3fbca80e53790647abc02b74eac024b97be8"),
    "cuda_nvcc": ("12.9.86", "227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85"),
    "cuda_cccl": ("12.9.27", "17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5"),
    "cuda_cudart": ("12.9.79", "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8"),
    "libcublas": ("12.9.1.4", "d534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed"),
}


def toolkit(root):
    for name, (version, digest) in PACKAGES.items():
        package = f"{name}-windows-x86_64-{version}-archive"
        print("Installing", package, flush=True)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "component.zip"
            with urlopen(f"{BASE}{name}/windows-x86_64/{package}.zip", timeout=180) as src:
                with archive.open("xb") as out:
                    shutil.copyfileobj(src, out)
            with archive.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise ValueError(f"Unexpected {name} archive")
            with ZipFile(archive) as z:
                z.extractall(tmp)
            package_dir = Path(tmp) / package
            shutil.copytree(package_dir, root, dirs_exist_ok=True)
            for path in package_dir.glob("LICENSE*"):
                shutil.copy(path, root / f"{name}-{path.name}")


def main():
    if sys.platform != "win32":
        raise SystemExit("Run on a native Windows x64 build host.")
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "research/qwen4-35b-a3b/frontier/refresh/publish"))
    from runtime import portable
    root = repo / "backend"
    root.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        cuda = Path(tmp)
        toolkit(cuda)
        os.environ["MOSAIC_CUDA_PATH"] = str(cuda)
        portable.build(root, "cuda", compile_only=True)
        worker = portable.binary(root, "cuda")
        for name in ("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"):
            shutil.copy(cuda / "bin" / name, worker.parent)
        for name in ("cuda_cudart", "libcublas"):
            for license in cuda.glob(name + "-LICENSE*"):
                shutil.copy(license, worker.parent)
    subprocess.run([worker, "--version"], check=True)


if __name__ == "__main__":
    main()
