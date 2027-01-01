"""Exercise the native build overlays and launch logic without GPU emulation."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent
refresh=here.parent/"frontier/refresh"
sys.path[:0]=[str(here.parents[2]/"studio"),str(refresh/"publish/mlx")]
import native
from qualify import compare
from runtime import metal, portable
from test_route_tiles import check_plan

check_plan()
rec=dict(output_sha256='same',prompt_sha256='prompt',decode_s=5,request_s=10)
assert compare([rec.copy(),rec.copy()])[1]["visible_decode_tok_s"]==51
for k in ("prompt_sha256","output_sha256"):
    try:compare([rec,dict(rec,**{k:"different"})])
    except ValueError:pass
    else:raise AssertionError("Changed replay accepted")
subprocess.run([sys.executable,"-B",str(refresh/"publish/test_portable.py")],check=True)
assert native.select("Darwin",None,False)=="metal"
assert native.select("Darwin","metal-direct",False)=="metal-direct"
assert native.select("Windows",None,False)=="vulkan"
assert native.select("Windows",None,True)=="cuda"
assert native.select("Windows","Auto",False)=="vulkan"
assert native.select("Windows","CUDA",False)=="cuda"
assert native.select("Windows","vulkan",True)=="vulkan"
with tempfile.TemporaryDirectory(dir=os.environ["H2_OUTPUT_DIR"]) as directory:
    root=Path(directory)
    vulkan=portable.binary(root,"vulkan")
    vulkan.parent.mkdir(parents=True)
    vulkan.touch()
    with patch.object(native.win_cuda,"setup",side_effect=native.win_cuda.CompatibilityError("unsupported nvcc")), \
         patch.object(portable,"launch_env",side_effect=lambda server,backend,env:env):
        assert native.prepare("Windows",root,"auto")["MOSAIC_BACKEND"]=="vulkan"
        cuda=portable.binary(root,"cuda")
        cuda.parent.mkdir(parents=True)
        cuda.touch()
        assert "MOSAIC_BACKEND" not in native.prepare("Windows",root,None)
        assert native.prepare("Windows",root,"cuda")["MOSAIC_BACKEND"]=="cuda"
        assert native.prepare("Windows",root,"vulkan")["MOSAIC_BACKEND"]=="vulkan"
assert native.select("Windows","hip",True)=="hip"
for bad in ("cuda","vulkan","../metal"):
    try:native.select("Darwin",bad,False)
    except ValueError:continue
    raise AssertionError(bad)
for backend,name in (("metal","MTL0"),("metal-direct","MTL0"),("cuda","CUDA0"),("hip","ROCm0"),("vulkan","Vulkan1")):
    with patch("subprocess.run",return_value=subprocess.CompletedProcess([],0,"  "+name+": GPU")):
        portable.check_device("server",backend,{})
with patch("subprocess.run",return_value=subprocess.CompletedProcess([],0,"CPU: none")):
    try:portable.check_device("server","metal",{})
    except RuntimeError:pass
    else:raise AssertionError("CPU accepted as Metal")
with tempfile.TemporaryDirectory(dir=os.environ["H2_OUTPUT_DIR"]) as tmp:
    root=Path(tmp)
    for name in ("src","ggml/src","tools/server","common","ggml/include","include"):
        shutil.copytree(refresh/"pristine70"/name,root/name)
    for step in ("install","row_reader","server_effort","demand","tier_kv","pool_rows","window"):
        subprocess.run([sys.executable,"-B",str(portable.HERE/(step+".py")),str(root)],check=True)
    subprocess.run(["g++","-std=c++17","-fsyntax-only","-x","c++","-I",str(root/"ggml/include"),
                    str(root/"src/models/row-reader.h")],check=True)
    metal.install(root)
    base=root/"ggml/src/ggml-metal"
    mv=(base/"kernels/mul_mv.metal").read_text()
    assert mv.count("constant uchar4 * pairs =")==3
    assert "threadgroup half   * sq  = sk;" in (base/"kernels/fa_aux.metal").read_text()
    assert (base/"ggml-metal-device.cpp").read_text().count("// Mosaic direct IQ2")==4
    try:metal.install(root)
    except ValueError:pass
    else:raise AssertionError("Double patch allowed")
print("Passed launch policy, enumeration, pinned native source patch and 2080 route plans.")
