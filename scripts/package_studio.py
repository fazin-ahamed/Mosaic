"""Assemble portable archives from verified Native Studio artifacts."""
from pathlib import Path
from hashlib import sha256
import argparse
import plistlib
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
STUDIO = ROOT / "studio"
VERSION = tomllib.loads((STUDIO / "Cargo.toml").read_text())["package"]["version"]
TARGETS = {"windows": ("windows-2025", "x86_64"), "macos": ("macos-15", "arm64"),
           "linux": ("ubuntu-24.04", "x86_64")}


def extract(archive, destination, files):
    with zipfile.ZipFile(archive) as z:
        for name in files:
            output = destination / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, output.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if output.name in ("llama-server", "mosaic-studio"):
                output.chmod(0o755)


def notices(out):
    # Keep attribution for cached registry dependencies in the locked build.
    seen = {}
    for pkg in tomllib.loads((STUDIO / "Cargo.lock").read_text())["package"]:
        if not pkg.get("source", "").startswith("registry+"):
            continue
        label = pkg["name"] + "-" + pkg["version"]
        registry = Path.home() / ".cargo/registry/src"
        folder = next(registry.glob("*/" + label), None)
        if not folder:
            continue
        for path in sorted(folder.iterdir()):
            if path.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")) and path.is_file():
                seen.setdefault(path.read_bytes(), []).append(label + "/" + path.name)
    # The interface ships these libraries and fonts inside the executable.
    for path in sorted((STUDIO / "ui").rglob("LICENSE*")):
        seen.setdefault(path.read_bytes(), []).append(path.relative_to(STUDIO).as_posix())
    with out.open("wb") as dst:
        for body, labels in seen.items():
            dst.write(("\n".join(labels) + "\n\n").encode() + body + b"\n\n")


def portable_owner(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def extract_worker(archive, destination, backend):
    prefix = f"build-unified-{backend}/bin/"
    windows = backend != "metal"
    required = {"llama-server.exe" if windows else "llama-server", "llama.cpp-license.txt"}
    if windows:
        required.update({"ggml-" + backend + ".dll", "ggml-cpu.dll", "ggml-base.dll",
                         "ggml.dll", "llama.dll", "llama-server-impl.dll", "llama-common.dll", "mtmd.dll"})
    if backend == "cuda":
        required.update({"cudart64_12.dll", "cublas64_12.dll", "cublaslt64_12.dll",
                         "cuda_cudart-license", "libcublas-license"})
    with zipfile.ZipFile(archive) as z:
        files = [f for f in z.namelist() if f.startswith(prefix) and Path(f).parent == Path(prefix)
                 and (Path(f).name.lower() in required or f.lower().endswith(".dll"))]
        missing = required.difference(Path(f).name.lower() for f in files)
        if missing:
            raise ValueError(f"Incomplete {backend} worker: {sorted(missing)}")
    extract(archive, destination, files)


def bundle_draft(directory):
    name = "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"
    revision = "66d7eb473e4a26ce6331e7cf78a2551b439e341a"
    digest = "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac"
    url = f"https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/{revision}/{name}"
    folder = directory / "runtime/dflash2"
    folder.mkdir(parents=True)
    local = STUDIO / "runtime/dflash2" / name
    output = folder / name
    checksum = sha256()
    try:
        with (local.open("rb") if local.is_file() else urllib.request.urlopen(url, timeout=120)) as src, output.open("xb") as dst:
            while chunk := src.read(1024 * 1024):
                if dst.tell() + len(chunk) > 240356608:
                    raise ValueError("Oversized DFlash2 file")
                checksum.update(chunk)
                dst.write(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError("Bad DFlash2 checksum")
    except Exception:
        output.unlink(missing_ok=True)
        raise
    for notice in ("DFlash2-NOTICE.txt", "DFlash2-APACHE-2.0.txt"):
        shutil.copy(STUDIO / "assets" / notice, folder)


def package(platform, inputs, out, llama):
    runner, arch = TARGETS[platform]
    stem = f"Mosaic-Studio-{VERSION}-{platform}-{arch}"
    root = out / "staging" / stem / "Mosaic Studio"
    root.mkdir(parents=True, exist_ok=False)
    for src in [ROOT / "README.md", STUDIO / "assets/LUCIDE-LICENSE"]:
        shutil.copy(src, root)
    notices(root / "DEPENDENCIES.txt")
    directory = root
    if platform == "macos":
        contents = root / "Mosaic Studio.app/Contents"
        directory = contents / "MacOS"
        directory.mkdir(parents=True)
        info = dict(CFBundleName="Mosaic Studio", CFBundleExecutable="mosaic-studio",
                    CFBundleIdentifier="com.github.fazin-ahamed.mosaic-studio",
                    CFBundleVersion=VERSION, CFBundleShortVersionString=VERSION,
                    CFBundlePackageType="APPL", NSHighResolutionCapable=True)
        (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    if platform == "linux":
        directory = root / "studio"
        directory.mkdir()
        for name in ["scripts/mosaic_local_run.py", "scripts/mosaic_heartbeat.py",
                     "mosaicvm/__init__.py", "mosaicvm/runtime/__init__.py",
                     "mosaicvm/runtime/contracts.py", "mosaicvm/runtime/governor.py",
                     "mosaicvm/runtime/scope_init.py", "mosaicvm/runtime/telemetry.py",
                     "studio/Mosaic", "studio/assets/mosaic-studio.svg"]:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, root / name)
        libs = directory / "runtime/linux-sm86-dist"
        libs.mkdir(parents=True)
        for line in (STUDIO / "msc-dist.sha256").read_text().splitlines():
            digest, name = line.split("  ")
            source = inputs / "linux-runtime" / name
            if sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Bad Linux library {name}")
            shutil.copy(source, libs / name)
        shutil.copy(llama / "LICENSE", root / "llama.cpp-LICENSE.txt")
        shutil.copytree(llama / "licenses", root / "licenses")
    else:
        workers = directory / "runtime" / platform
        extract_worker(inputs / f"worker-{runner}.zip", workers,
                       "metal" if platform == "macos" else "vulkan")
        if platform == "windows":
            extract_worker(inputs / "worker-windows-cuda.zip", workers, "cuda")
    bundle_draft(directory)
    name = "mosaic-studio" + (".exe" if platform == "windows" else "")
    extract(inputs / f"studio-{runner}.zip", directory, [name])
    if platform == "windows":
        (directory / name).rename(root / "Mosaic Studio.exe")
        with zipfile.ZipFile(out / (stem + ".zip"), "x", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(root.parent))
    else:
        if platform == "macos" and sys.platform == "darwin":
            subprocess.run(["bash", "scripts/packaging/macos.sh", (root / "Mosaic Studio.app").resolve(),
                            out.resolve() / (stem + ".dmg")], cwd=ROOT, check=True)
        with tarfile.open(out / (stem + ".tar.gz"), "x:gz", compresslevel=5) as t:
            t.add(root, arcname=root.name, filter=portable_owner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=TARGETS)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--llama", type=Path, help="matching Linux llama.cpp source folder")
    args = parser.parse_args()
    if args.platform == "linux" and not args.llama:
        parser.error("Linux packages require --llama")
    package(args.platform, args.inputs, args.out, args.llama)
