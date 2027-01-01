"""Create an unpack-and-build Mac/Windows source kit without user state or weights."""
import hashlib
import os
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parents[3]
studio=root/"studio"
publish=Path(__file__).resolve().parents[1]/"frontier/refresh/publish"
out=Path(os.environ["H2_OUTPUT_DIR"])
archive=out/"Studio-native-source.zip"
paths=[studio/n for n in ("Cargo.toml","Cargo.lock","build.rs","native.py","qualify.py",
                          "Mosaic.command","Mosaic.cmd","msc.sha256","msc-dist.sha256")]
for name in ("assets","benchmarks","src","xattr-compat"):
    paths.extend(p for p in (studio/name).rglob("*") if p.is_file())
paths.extend(publish/n for n in ("mosaic.sh","benchmark-mac.sh","multicast/holdout.json"))
for name in ("runtime","mlx"):
    paths.extend(p for p in (publish/name).glob("*") if p.suffix in (".py",".h",".md",".sh",".c",".cpp",".json"))
with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
    z.write(root/"README.md","README.md")
    for p in sorted(paths):
        assert p.is_file() and not p.is_symlink() and p.stat().st_size<2**20
        z.write(p,p.relative_to(root))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    for p in paths:
        data=z.read(p.relative_to(root).as_posix())
        assert data==p.read_bytes()
        if p.suffix==".py":compile(data,str(p),"exec")
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
(out/"SHA256SUMS").write_text(digest+"  "+archive.name+"\n")
print(len(paths)+1,archive.stat().st_size,digest)
