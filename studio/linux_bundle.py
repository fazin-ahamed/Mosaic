"""Relocate the pinned CUDA libraries before assembling a Linux release."""
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def relocate(out):
    source = HERE / "runtime/linux-sm86-zup-v2"
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "relocate.cmake"
        script.write_text('file(RPATH_CHANGE FILE "${file}" OLD_RPATH "${old}" NEW_RPATH "$ORIGIN")\n')
        for record in (HERE / "msc.sha256").read_text().splitlines():
            digest, name = record.split("  ")
            path = out / name
            raw = (source / name).read_bytes()
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unverified input {name}")
            path.write_bytes(raw)
            dynamic = subprocess.check_output(["readelf", "-d", path], text=True,
                                              env=dict(os.environ, LC_ALL="C"))
            match = re.search(r"\(RUNPATH\).*?\[(.*?)\]", dynamic)
            if match:
                subprocess.run(["cmake", f"-Dfile={path}", f"-Dold={match[1]}", "-P", script],
                               check=True, stdout=subprocess.DEVNULL)
            # Keep diagnostic string offsets intact when removing build paths.
            prefix = os.fsencode(Path.home()) + b"/"
            cleaned = path.read_bytes().replace(prefix, b"/build/".ljust(len(prefix), b"/"))
            path.write_bytes(cleaned)
            path.chmod(0o755)
            print(sha256(cleaned).hexdigest(), name, sep="  ")


if __name__ == "__main__":
    relocate(Path(sys.argv[1]).resolve())
