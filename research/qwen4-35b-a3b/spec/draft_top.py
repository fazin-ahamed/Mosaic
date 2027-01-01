"""Compile a separate proposal library and compare the CUDA shortlist with a CPU sort."""
import hashlib
from pathlib import Path
import subprocess

from build import B, OUT

flags=["nvcc","-std=c++17","-O3","-arch=sm_86","-Xcompiler=-fPIC,-mavx2"]
test=OUT/"test_draft_top"
subprocess.run([*flags,"-I"+str(B),Path(__file__).with_name("test_draft_top.cu"),"-o",test],check=True)
subprocess.run([test],check=True)
library=OUT/"draft.so"
subprocess.run([*flags,"-DMOSAIC_DRAFT_TOP","-shared",B/"dflash.cu","-lcublas","-o",library],check=True)
print(hashlib.sha256(library.read_bytes()).hexdigest())
