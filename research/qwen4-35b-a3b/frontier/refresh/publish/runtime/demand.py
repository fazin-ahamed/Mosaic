"""Avoid MAP_POPULATE and WILLNEED on tight host memory."""
import sys
from pathlib import Path
path = Path(sys.argv[1])/'src/llama-model-loader.cpp'
old = 'const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;'
new = 'const size_t prefetch_size = prefetch && use_mmap && !getenv("MSC_DEMAND") ? -1 : 0;'
source = path.read_text()
if new not in source:
    if source.count(old) != 1:
        raise SystemExit('Unsupported llama.cpp prefetch implementation')
    path.write_text(source.replace(old,new))
