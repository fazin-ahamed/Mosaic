"""Build and run native Studio. No guest OS and no model download."""
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "research/qwen4-35b-a3b/frontier/refresh/publish"))
from runtime import portable, win_cuda


def select(system, requested, cuda_ready):
    if system == "Darwin":
        allowed = ("metal", "metal-direct")
    elif system == "Windows":
        allowed = ("cuda" if cuda_ready else "vulkan", "cuda", "hip", "vulkan")
        if requested and requested.lower() == "auto":
            requested = None
    else:
        raise ValueError("For Linux use the guarded studio/Mosaic launcher")
    choice = (requested or allowed[0]).lower()
    if choice not in allowed:
        raise ValueError(f"Unsupported {system} backend: {choice}")
    return choice


def prepare(system, root, requested):
    auto = system == "Windows" and (requested or "auto").lower() == "auto"
    cuda_ready = False
    if auto:
        # nvidia-smi alone doesn't tell us if nvcc supports the card.
        try:
            cuda = portable.binary(root, "cuda")
            if cuda.is_file():
                env = portable.launch_env(cuda, "cuda", os.environ.copy())
                if portable.binary(root, "vulkan").is_file():
                    env.pop("MOSAIC_BACKEND", None)  # Let Studio use the saved preference.
                else:
                    env["MOSAIC_BACKEND"] = "cuda"
                return env
            win_cuda.setup()
            cuda_ready = True
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print("CUDA unavailable. Trying Vulkan.", error)
    backend = select(system, requested, cuda_ready)
    server = portable.binary(root, backend)
    if not server.exists():
        portable.build(root, backend)
    env = portable.launch_env(server, backend, os.environ.copy())
    env["MOSAIC_BACKEND"] = backend
    return env


def main():
    system = platform.system()
    if system == "Darwin" and platform.machine() != "arm64":
        raise SystemExit("Use native arm64 Python on Apple silicon")
    root = HERE / "runtime" / ("macos" if system == "Darwin" else "windows")
    root.mkdir(parents=True, exist_ok=True)
    env = prepare(system, root, os.getenv("MOSAIC_BACKEND"))
    subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path",
                    str(HERE / "Cargo.toml"), "--target-dir", str(HERE / "target")], check=True)
    if sys.argv[1:] != ["--build-only"]:
        app = "mosaic-studio.exe" if system == "Windows" else "mosaic-studio"
        raise SystemExit(subprocess.call([str(HERE / "target/release" / app), *sys.argv[1:]], env=env))


if __name__ == "__main__":
    main()
