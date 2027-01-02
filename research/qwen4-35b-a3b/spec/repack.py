"""Write the original expert weights once more, one page-aligned contiguous packet per expert.

The bytes are unchanged, only their order on the drive is. The file can be rebuilt at any time.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"budget45"), str(HERE)]
PAGE = 4096


def sizes(layer):
    g, d = (66, 74) if layer < 24 else (74, 82) if layer < 32 else (82, 98)
    return g*PAGE, g*PAGE, d*PAGE


def cool(sensor, limit=83000):
    while int(sensor.read_text()) >= limit:
        time.sleep(2)


def main(target):
    from live import SHIP, layout
    target = Path(target)
    sensor = next(p.parent/"temp2_input" for p in Path("/sys/class/hwmon").glob("hwmon*/name")
                  if p.read_text().strip() == "nvme")
    off = layout().reshape(40, 3)
    digest, pos, starts = hashlib.sha256(), 0, []
    with SHIP.open("rb") as src, target.open("xb") as out:
        for layer in range(40):
            cool(sensor)
            parts = [os.pread(src.fileno(), 256*n, int(o)) for n, o in zip(sizes(layer), off[layer])]
            if [len(p) for p in parts] != [256*n for n in sizes(layer)]:
                raise OSError("short read")
            starts.append(pos)
            for e in range(256):
                packet = b"".join(p[e*n:(e+1)*n] for p, n in zip(parts, sizes(layer)))
                out.write(packet)
                digest.update(packet)
                pos += len(packet)
            out.flush()
            os.fsync(out.fileno())
            for f in (src, out):
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    check = hashlib.sha256()
    with target.open("rb") as f:
        for _ in range(40):
            cool(sensor)
            check.update(f.read(pos//40+1))
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if check.digest() != digest.digest():
        raise OSError("the copy does not match what was written")
    st, own = SHIP.stat(), target.stat()
    record = dict(bytes=pos, sha256=digest.hexdigest(), starts=starts,
                  identity=[own.st_dev, own.st_ino, own.st_size, own.st_mtime_ns, own.st_ctime_ns],
                  source=dict(file=SHIP.name, size=st.st_size, mtime_ns=st.st_mtime_ns))
    target.with_suffix(".json").write_text(json.dumps(record, indent=1)+"\n")
    print(pos, record["sha256"])


if __name__ == "__main__":
    main(sys.argv[1])
