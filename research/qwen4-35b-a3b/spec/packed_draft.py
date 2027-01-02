"""Build and test the proposal-only Q8 DFlash2 extension under the local guard."""
import hashlib
from pathlib import Path
import subprocess
from build import B, OUT

flags=["nvcc","-std=c++17","-O3","-arch=sm_86","-Xcompiler=-fPIC,-mavx2","-I"+str(B)]
for name in ("draft_q8","draft_top"):
    test=OUT/("test_"+name)
    subprocess.run([*flags,Path(__file__).with_name(test.name+".cu"),"-o",test],check=True)
    subprocess.run([test],check=True)
library=OUT/"draft.so"
subprocess.run([*flags,"-DMOSAIC_DRAFT_TOP","-DMOSAIC_DRAFT_Q8","-shared",
                B/"dflash.cu","-lcublas","-o",library],check=True)
print(hashlib.sha256(library.read_bytes()).hexdigest())
