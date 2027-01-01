"""Read only pinned ZUP records. Never import, extract or run uploaded code."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[3]
DEST = Path(os.environ["H2_OUTPUT_DIR"])
FIX = ROOT/"artifacts/goal_loop/run-20261228-passes301-700/fixture"
ORA = ROOT/"artifacts/goal_loop/run-20261231-ora"
ZIP = "6f7eec099b1cee17bb3546b1aaedcf7830a0efd55db220e63a5dd900a74dceed"
DOC = "ca96c90315ce51dc9290d8e0c404aac79ae88643d2d358b4aa47185ffb7da415"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(name, data):
    with (DEST/name).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def receipt(folder, filename):
    status = json.loads((folder/"supervisor.json").read_bytes())
    need(status["exit_code"] == 0 and status["stopped_reason"] is None and
         status["cgroup_swap_peak_bytes"] == 0, "unclean input")
    return json.loads((folder/filename).read_bytes())


def records(z, path):
    lines = z.read(path).decode().splitlines()
    return list(csv.DictReader(lines)) if path.endswith(".csv") else list(map(json.loads, lines))


def verify(path):
    need(sha(Path(path).read_bytes()) == ZIP, "wrong ZIP")
    with ZipFile(path) as z:
        manifest = json.loads(z.read("SHA256_MANIFEST.json"))
        need(len(z.namelist()) == len(manifest)+1 and set(z.namelist()) ==
             set(manifest)|{"SHA256_MANIFEST.json"}, "unexpected archive members")
        for name, entry in manifest.items():
            data = z.read(name)
            need(len(data) == entry["bytes"] and sha(data) == entry["sha256"], name)
        tracks = json.loads(z.read("PRIMARY_CASES_VERIFIED.json"))["tracks"]
        counts = dict(W=1800, K=1800, V=1800, E=1600, P=1500, Q=1500)
        need(tracks.keys() == counts.keys(), "track mismatch")
        result = {}
        for letter, n in counts.items():
            ids = []
            for ledger in tracks[letter]["paths"]:
                rows = records(z, ledger)
                ids.extend(r["case" if letter=="K" else "id"] for r in rows)
                result[ledger] = len(rows)
            need(sorted(ids) == [f"{letter}{i:04d}" for i in range(1,n+1)], letter)
        sources = json.loads(z.read("kernels/SOURCES.json"))
        spans = 0
        for p in sources["q4_fixture"]:
            for name,digest in zip(p["parts"],p["hashes"],strict=True):
                need(sha((FIX/name).read_bytes())==digest, name)
                spans += 1
        need(sha((FIX/"trained_embed.npz").read_bytes()) ==
             sources["real_embedding_fixture"]["sha256"], "embedding")
        return dict(archive_sha256=ZIP, members_verified=len(manifest), primary_ids=sum(counts.values()),
                    counts=result, local_q4_spans=spans, embedding_verified=True)


if __name__ == "__main__":
    need(sha(Path(sys.argv[2]).read_bytes())==DOC, "wrong handoff")
    proof = dict(handoff_sha256=DOC, **verify(sys.argv[1]))
    save("verified.json", proof)
    print(proof)
