"""Build and run native Studio. No guest OS and no model download."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research/qwen4-35b-a3b/frontier/refresh/publish"))
from runtime import portable


def select(system, requested, nvidia):
    if system == "Darwin":
        allowed = ("metal", "metal-direct")
    elif system == "Windows":
        allowed = ("cuda" if nvidia else "vulkan", "cuda", "hip", "vulkan")
    else:
        raise ValueError("For Linux use the guarded studio/Mosaic launcher")
    choice = (requested or allowed[0]).lower()
    if choice not in allowed:
        raise ValueError(f"Unsupported {system} backend: {choice}")
    return choice


def main():
    system = platform.system()
    backend = select(system, os.getenv("MOSAIC_BACKEND"), shutil.which("nvidia-smi"))
    if system == "Darwin" and platform.machine() != "arm64":
        raise SystemExit("Use native arm64 Python on Apple silicon")
    root = HERE / "runtime" / ("macos" if system == "Darwin" else "windows")
    root.mkdir(parents=True, exist_ok=True)
    server = portable.binary(root, backend)
    if not server.exists():
        portable.build(root, backend)
    env = portable.launch_env(server, backend, os.environ.copy())
    env["MOSAIC_BACKEND"] = backend
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path",
                    str(HERE / "Cargo.toml"), "--target-dir", str(HERE / "target")], check=True)
    if sys.argv[1:] != ["--build-only"]:
        app = "mosaic-studio.exe" if system == "Windows" else "mosaic-studio"
        raise SystemExit(subprocess.call([str(HERE / "target/release" / app), *sys.argv[1:]], env=env))


if __name__ == "__main__":
    main()
