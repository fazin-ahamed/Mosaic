"""Build a private, pinned Splash tree. Never patch a system installation."""
import hashlib
import native_edits
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

REV = "0f6074d4fb75d46f692ba410fe993916ae7b6cec"
SHA = "53d349c61716664427f434563833a1edeabaa62404227c69ce4b8b8ce814ccd3"
ORIGINAL = "3831e42adf4c0f8ff43ad71cf413a1ee6342d95b989903cd2f0f45a58712f44b"
CPP = "runtime/model/Runtime.cpp"
HERE = Path(__file__).resolve().parent


def patch(source):
    if hashlib.sha256(source).hexdigest() != ORIGINAL:
        raise ValueError("Unexpected Splash Runtime.cpp revision")
    text = source.decode()
    # Keep calibration, scheduling, target math, cache commit and rollback intact.
    start = "  const ops::StepRows step = choice.step;"
    end = "  for (Impl::DecodeLaneResult &lane : lanes)\n    lane.drafted = drafted;"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError("Unexpected decode layout")
    return ('// Modified by MosaicVM for a serial verification control.\n#include <cstdlib>\n' +
            text.replace(start, """  static const bool mosaicSerial = std::getenv("MOSAIC_IQ1_SERIAL") != nullptr;
  const ops::StepRows step = mosaicSerial ? StepCosts::forced(width, width, std::nullopt) : choice.step;""")
            .replace(end, """  // A one-row step has room for the target anchor alone.
  if (mosaicSerial) {
    drafted = false;
    ahead = false;
  }
""" + end)).encode()


def prepare(archive, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        if not archive.exists():
            archive = Path(scratch) / "splash.tgz"
            url = f"https://codeload.github.com/incoai/splash/tar.gz/{REV}"
            with urllib.request.urlopen(url, timeout=120) as response, archive.open("xb") as stream:
                shutil.copyfileobj(response, stream)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
            raise ValueError("Wrong Splash source archive")
        with tarfile.open(archive) as bundle:
            bundle.extractall(scratch, filter="data")
        src = Path(scratch) / f"splash-{REV}"
        (src / CPP).write_bytes(patch((src / CPP).read_bytes()))
        native_edits.install(src, CPP)
        if destination.exists():
            for path in src.rglob("*"):
                if path.is_file() and path.read_bytes() != (destination / path.relative_to(src)).read_bytes():
                    raise ValueError(f"Private source changed at {path.relative_to(src)}. Use a fresh kit.")
        else:
            src.rename(destination)


if __name__ == "__main__":
    prepare(HERE / "splash.tgz", HERE / ".native" / "splash-iq1-v2")
