"""Fetch the slices the tests need: Q8_0 experts, imatrix sums. usage: fetch.py tune|test|full LAYER.."""
import sys, os, numpy as np
from concurrent.futures import ThreadPoolExecutor
from gg import *
H = os.path.dirname(os.path.abspath(__file__)); D = H + '/data/'; U = HF + 'unsloth/Qwen4-35B-A3B-GGUF/resolve/main/'
SETS = {'tune': [2, 16, 29, 36], 'test': [4, 12, 20, 27, 33, 38]}
q8 = lambda: GGUF(U + 'Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'); imat = lambda: GGUF(U + 'imatrix_unsloth.gguf_file', 8 << 20)
if __name__ == '__main__':
    im = imat(); q = q8(); full = sys.argv[1] == 'full'; L = [int(x) for x in sys.argv[2:]] if full else SETS[sys.argv[1]]; jobs = []
    for l in L:
        s = {}
        for k in ('gate', 'up', 'down'):
            n = f'blk.{l}.ffn_{k}_exps.weight'; c = np.frombuffer(im.raw(n + '.counts'), '<f4'); a = np.frombuffer(im.raw(n + '.in_sum2'), '<f4').reshape(256, -1); s[k] = a / np.maximum(c[:, None], 1); s[k + '_n'] = c
        e = np.argsort(-s['gate_n'])[np.linspace(6, 249, 8).astype(int)]                        # from busy to rare
        np.savez(D + f'imat{l}.npz', pick=e, **s); print(l, 'experts', e, 'uses', s['gate_n'][e].astype(int), flush=True)
        for k in ('gate', 'up', 'down'):
            n = f'blk.{l}.ffn_{k}_exps.weight'
            if full:
                p = D + f'q8_{l}_{k}.bin'; z = q.nbytes(n) // 16
                if not os.path.exists(p): open(p, 'wb').truncate(q.nbytes(n)); jobs += [(p, i * z, n, (i, 16)) for i in range(16)]
            else: jobs += [(D + f'q8_{l}_{k}_{i}.bin', None, n, (int(i), 256)) for i in e]
    def go(j):
        p, o, n, part = j; b = q.raw(n, part)
        if o is None: open(p, 'wb').write(b)
        else:
            fd = os.open(p, os.O_WRONLY); assert os.pwrite(fd, b, o) == len(b); os.close(fd)
        return len(b)
    with ThreadPoolExecutor(8) as ex: print('fetched MB', sum(ex.map(go, jobs)) / 1e6)
