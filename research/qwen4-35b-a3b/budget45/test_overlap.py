"""Run the differential CUDA checks under scripts/mosaic_local_run.py."""
import os
import subprocess
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv('H2_OUTPUT_DIR'), 'requires the local resource guard')
def test_overlap(trial=False):
    here = Path(__file__).resolve().parent
    build = Path(os.getenv('MSC_BUILD', Path.home()/'Documents/Mosaic-Test/Qwen4-35B-A3B-RTX3060-MSC/build-msc'))
    lib = here/os.getenv('BUDGET45_BUILD', 'build/overlap')
    binary = Path(os.environ['H2_OUTPUT_DIR'])/'test_overlap'
    base = build/'build/bin'
    subprocess.run([
        'g++', '-std=c++17', '-O3', '-UNDEBUG', '-I/usr/local/cuda/include', '-I'+str(build/'llama/ggml/include'),
        *(['-DTEST_TRIAL'] if trial else []),
        *(['-DTEST_NATIVE_SWAP',lib/'native_swap.o']
          if trial and os.getenv('BUDGET45_EDGES')=='1' else []),
        here/'test_overlap.cpp', '-L'+str(lib), '-L'+str(base), '-l:libggml-cuda.so.1', '-lggml', '-lggml-base',
        '-L/usr/local/cuda/lib64', '-lcudart', '-Wl,-rpath,'+str(lib)+':'+str(base), '-o', binary
    ], check=True)
    subprocess.run([binary], check=True)


if __name__ == '__main__':
    test_overlap('--trial' in sys.argv)
