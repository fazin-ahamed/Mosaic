"""Read GGUF headers and tensors, local or by HTTP range. Tensors come back as raw bytes plus (type, dims)."""
import struct, subprocess, numpy as np
TYPES = {0: ('F32', 1, 4), 1: ('F16', 1, 2), 8: ('Q8_0', 32, 34), 10: ('Q2_K', 256, 84), 12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176), 14: ('Q6_K', 256, 210), 16: ('IQ2_XXS', 256, 66),
         17: ('IQ2_XS', 256, 74), 18: ('IQ3_XXS', 256, 98), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110), 22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 30: ('BF16', 1, 2)}
HF = 'https://huggingface.co/'
def read(src, off, n):
    if not src.startswith('http'):
        with open(src, 'rb') as f: f.seek(off); return f.read(n)
    b = subprocess.run(['curl', '-sSLf', '-m', '600', '--retry', '3', '-r', f'{off}-{off + n - 1}', src], check=True, capture_output=True).stdout
    assert len(b) == n, (len(b), n); return b
class GGUF:
    def __init__(s, src, head=24 << 20):
        s.src = src; b = read(src, 0, head); p = 0
        def u(c):
            nonlocal p; v = struct.unpack_from('<' + c, b, p)[0]; p += struct.calcsize('<' + c); return v
        def st():
            nonlocal p; n = u('Q'); v = b[p:p + n]; p += n; return v.decode('utf8', 'replace')
        def val(t):
            if t == 8: return st()
            if t == 9: e = u('I'); return [val(e) for _ in range(u('Q'))]
            return u({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t])
        assert b[:4] == b'GGUF'; p = 8; nt, nk = u('Q'), u('Q'); s.kv = {}
        for _ in range(nk): k = st(); s.kv[k] = val(u('I'))
        s.t = {}
        for _ in range(nt): n = st(); d = [u('Q') for _ in range(u('I'))]; s.t[n] = (u('I'), d, u('Q'))
        a = s.kv.get('general.alignment', 32); s.base = (p + a - 1) // a * a; s.header = b[:s.base]
    def nbytes(s, n): t, d, _ = s.t[n]; _, k, z = TYPES[t]; return int(np.prod(d)) // k * z
    def raw(s, n, part=None):
        """part=(i, count): slice i of count along the last axis"""
        z = s.nbytes(n); o = s.base + s.t[n][2]
        if part: i, c = part; assert z % c == 0; z //= c; o += i * z
        return read(s.src, o, z)
