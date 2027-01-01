"""Restore and fork an existing DFlash2 snapshot. Never install the expert bank."""
import ctypes as ct
import json
import os
import sys
import tempfile
import time
from pathlib import Path

from audit import ORA, ROOT, DEST, need, receipt, save

sys.path.insert(0, str(ROOT/"research/qwen4-35b-a3b/ora"))
from profile import ARCHIVE, BUILD, MSC, validate
sys.path.insert(0, str(MSC.parent/"dflash120"))
import session
from live import SENSOR


def probe_snapshot(folder,tmp):
    profile = receipt(ORA/"prior","profiles.json")
    validate(profile)
    need(session.HERE/os.environ["BUDGET45_BUILD"] == BUILD and session.STATE == ARCHIVE
         and os.environ["MOSAIC_KV"] == "edges" and os.environ["MOSAIC_PLE"] == "read","layout")
    need(float(os.environ["H2_HOST_ENVELOPE_GIB"]) >= 3 and
         float(os.environ["H2_GPU_ENVELOPE_GIB"]) >= 8, "restore headroom")
    need(int((SENSOR/"temp2_input").read_text()) < 80000, "NVMe warm")
    result = dict(recipe=profile["recipe_key"], capacity=session.CTX, prefix=session.PREFIX,
                  snapshot_bytes=ARCHIVE.stat().st_size, expert_bank=False)
    if folder:
        from context import restore
        folder = (DEST.parent/folder).resolve()
        need(folder.parent==DEST.parent,"unexpected cold folder")
        info = receipt(folder,"context.json")
        need(info["kept"] and info["recipe_key"]==profile["recipe_key"],"different snapshot")
        session.STATE = Path(tmp)/"prefix.bin"
        with session.STATE.open("xb") as f:
            result["cold_decode"] = restore(folder/"work/prefix.zup",f,profile["recipe_key"],info["index_sha256"])
        result["temporary_bytes"] = session.STATE.stat().st_size
    runtime = ct.CDLL("libcudart.so.13")
    def sample(name):
        free,total = ct.c_size_t(),ct.c_size_t()
        need(runtime.cudaDeviceSynchronize()==0 and runtime.cudaMemGetInfo(ct.byref(free),ct.byref(total))==0,
             "CUDA memory")
        result[name] = total.value-free.value
    original = session.run
    def probe(lib,args):
        need(args.probe and args.mode=="suite" and args.speculate==3, "restore only")
        sample("device_open")
        start = time.perf_counter()
        original(lib,args)
        result["restore_and_validate_s"] = time.perf_counter()-start
        sample("device_restored")
        need(lib.live_fork(session.PREFIX,1)==0 and lib.live_position()==session.PREFIX-1, "fork")
        sample("device_fork")
        lib.live_mapped_bytes.restype = ct.c_int64
        need(lib.live_mapped_bytes()==0, "unexpected expert bank")
        result.update(positions=lib.live_position()+1, checked_prompts=len(json.loads(session.PROMPTS.read_bytes())))
    session.run = probe
    sys.argv = ["session.py","suite","--probe"]
    session.main()
    sample("device_closed")
    validate(profile)
    save("restore.json",result)
    print(result)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold",help="supervised snapshot run name")
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        probe_snapshot(parser.parse_args().cold,tmp)
