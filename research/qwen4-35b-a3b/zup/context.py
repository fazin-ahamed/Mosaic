"""Private cold snapshot codec bound to the original 130048-position DFlash2 recipe."""
from collections import Counter
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np

from audit import DEST, ROOT, ORA, need, receipt, save, sha

sys.path.insert(0,str(ROOT/"research/qwen4-35b-a3b/ora"))
from profile import ARCHIVE, validate

N = 130048
PAGE = 256 << 10
HEADER = struct.Struct("<8sQQ32s32s")
ENTRY = struct.Struct("<QIB3x32s")
SNAPSHOT = "67f827a9c872d9a930b796a0063056640cda02a7b38178e3d13c0a41cad79592"
Z = ct.CDLL("libzstd.so.1")
for fn in (Z.ZSTD_compress,Z.ZSTD_decompress):
    fn.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t]
    fn.restype = ct.c_size_t
Z.ZSTD_compress.argtypes += [ct.c_int]
Z.ZSTD_isError.argtypes = [ct.c_size_t]
Z.ZSTD_compressBound.argtypes = [ct.c_size_t]
Z.ZSTD_compressBound.restype = ct.c_size_t
SCRATCH = ct.create_string_buffer(Z.ZSTD_compressBound(PAGE))
SENSORS = [p.parent for p in Path("/sys/class/hwmon").glob("hwmon*/name") if p.read_text().strip()=="nvme"]


def thermal():
    for sensor in SENSORS:
        need(int((sensor/"temp1_input").read_text())<70000 and
             int((sensor/"temp2_input").read_text())<85000,"NVMe thermal stop")


def recipe():
    config = receipt(ORA/"prior","profiles.json")
    validate(config)
    need(config["recipe"]["artifacts"][str(ARCHIVE.relative_to(ROOT))]==SNAPSHOT,"snapshot pin")
    return config["recipe_key"]


def regions():
    # The serializer writes token IDs, attention, recurrence, then the index.
    # Only this exact file version, checkpoint and token sequence are supported.
    def fixed(fmt,*values):
        data = struct.pack("<"+fmt,*values)
        return ("headers",len(data),1,data)
    yield fixed("IIIiii",0x67677371,4,N+4,-1,1,N)
    yield ("tokens",4*N,4,None)
    yield fixed("I",0)
    for index in (False,True):
        yield fixed("II",1,N)
        yield ("positions",24*N,24,None)
        yield fixed("IIII",0,10,256,0 if index else 64)
        for name in (["index"] if index else ["keys","values"]):
            for layer in range(3,40,4):
                q8 = index or layer in (3,39)
                unit = 34 if q8 else 18
                stride = (8 if index else 16)*unit
                yield fixed("IQ",8 if q8 else 2,stride)
                yield (name,N*stride,unit,None)
        if index:
            break
        yield fixed("IIIII",1,N-1,0,0,40)
        for layer in range(40):
            if layer%4==3:
                continue
            yield fixed("IQ",0,98304)
            yield ("conv",98304,4,None)
            if layer==1:
                yield fixed("Q",294912)
                yield ("ple",294912,4,None)
        for _ in range(30):
            yield fixed("IQ",0,2097152)
            yield ("gdn",2097152,4,None)


def pages():
    for name,n,unit,expected in regions():
        step = PAGE//unit*unit
        for start in range(0,n,step):
            yield name,min(step,n-start),unit,expected


def header(plan,key):
    return HEADER.pack(b"MSCZUP01",sum(p[1] for p in plan),len(plan),bytes.fromhex(key),bytes.fromhex(SNAPSHOT))


def compress(raw):
    size = Z.ZSTD_compress(SCRATCH,len(SCRATCH),raw,len(raw),3)
    need(not Z.ZSTD_isError(size),"compression failed")
    return ct.string_at(SCRATCH,size)


def transpose(data,width):
    return np.ascontiguousarray(np.frombuffer(data,"u1").reshape(-1,width).T).tobytes()


def decode(payload,mode,n,unit,digest):
    need(unit in (1,4,18,24,34) and mode in (0,1,2) and
         0<len(payload)<=n<=PAGE and n%unit==0,"page bounds")
    if mode==0:
        raw = payload
    else:
        size = Z.ZSTD_decompress(SCRATCH,n,payload,len(payload))
        need(size==n,"bad frame")
        raw = ct.string_at(SCRATCH,size)
        if mode==2:
            raw = transpose(raw,n//unit)
    need(len(raw)==n and hashlib.sha256(raw).digest()==digest,"canonical checksum")
    return raw


def evict(f):
    # Leave prefetched future blocks alone while streaming.
    os.posix_fadvise(f.fileno(),0,f.tell(),os.POSIX_FADV_DONTNEED)


def flush(f):
    f.flush()
    os.fdatasync(f.fileno())
    evict(f)


def disk_read():
    return int(next(line.split()[1] for line in Path("/proc/self/io").read_text().splitlines()
                    if line.startswith("read_bytes:")))


def encode(target,key):
    plan = list(pages())
    start = time.monotonic()
    digest = hashlib.sha256()
    table = bytearray()
    stats = {}
    overhead = HEADER.size+len(plan)*ENTRY.size
    with ARCHIVE.open("rb",buffering=0) as f, target.open("xb") as output:
        need(ARCHIVE.stat().st_size==sum(r[1] for r in plan),"snapshot length")
        evict(f)
        before = disk_read()
        output.seek(overhead)
        for i,(name,n,unit,expected) in enumerate(plan):
            if i%64==0:
                thermal()
                evict(f)
                if i:
                    flush(output)
            raw = f.read(n)
            need(len(raw)==n and (expected is None or raw==expected),
                 ("bad native field",i,f.tell()-n,raw[:20].hex(),expected))
            digest.update(raw)
            plain = compress(raw)
            options = [raw,plain]
            if unit>1:
                options.append(compress(transpose(raw,unit)))
            mode,payload = min(enumerate(options),key=lambda x:len(x[1]))
            table.extend(ENTRY.pack(output.tell(),len(payload),mode,hashlib.sha256(raw).digest()))
            output.write(payload)
            row = stats.setdefault(name,Counter())
            row.update(dict(raw=n,zstd=len(plain),chosen=len(payload),pages=1))
            row[("raw_pages","zstd_pages","split_pages")[mode]] += 1
        evict(f)
        need(digest.hexdigest()==SNAPSHOT and not f.read(1),"snapshot changed")
        output.seek(0)
        output.write(header(plan,key)+table)
        output.seek(0,os.SEEK_END)
        output.flush()
        os.fsync(output.fileno())
        evict(output)
    return dict(seconds=time.monotonic()-start,disk_read=disk_read()-before,sections=stats,pages=len(plan),
                header_and_index=overhead,canonical_bytes=ARCHIVE.stat().st_size,
                zstd_indexed_bytes=sum(s["zstd"] for s in stats.values())+overhead,
                indexed_bytes=target.stat().st_size,allocated_bytes=target.stat().st_blocks*512,
                index_sha256=sha(header(plan,key)+table))


def restore(source,output,key,index_sha):
    # All bounds derive from the pinned serializer, never from a page length in the input.
    plan = list(pages())
    start = time.monotonic()
    digest = hashlib.sha256()
    with source.open("rb",buffering=0) as f:
        evict(f)
        before = disk_read()
        blob = f.read(HEADER.size+ENTRY.size*len(plan))
        need(len(blob)==HEADER.size+ENTRY.size*len(plan) and
             blob[:HEADER.size]==header(plan,key) and sha(blob)==index_sha,"recipe or index")
        entries = list(ENTRY.iter_unpack(blob[HEADER.size:]))
        need(len(entries)==len(plan),"index count")
        for i,((name,n,unit,expected),(offset,size,mode,checksum)) in enumerate(zip(plan,entries,strict=True)):
            if i%64==0:
                thermal()
                evict(f)
                if output and i:
                    flush(output)
            need(offset==f.tell() and 0<size<=n,"index bounds")
            payload = f.read(size)
            need(len(payload)==size,"truncated payload")
            raw = decode(payload,mode,n,unit,checksum)
            need(expected is None or raw==expected,"native field")
            digest.update(raw)
            if output:
                output.write(raw)
        evict(f)
        need(not f.read(1) and digest.hexdigest()==SNAPSHOT,"incomplete or different state")
        if output:
            output.flush()
            os.fsync(output.fileno())
            evict(output)
    return dict(seconds=time.monotonic()-start,disk_read=disk_read()-before,sha256=digest.hexdigest())


def main():
    key = recipe()
    folder = DEST/"work"
    folder.mkdir()
    path = folder/"prefix.zup"
    result = encode(path,key)
    result["readback"] = restore(path,None,key,result["index_sha256"])
    result["recipe_key"] = key
    if "--keep" not in sys.argv or result["indexed_bytes"]>=result["canonical_bytes"]:
        path.unlink()
    result["kept"] = path.exists()
    save("context.json",result)
    print({k:v for k,v in result.items() if k!="sections"})


if __name__=="__main__":
    main()
