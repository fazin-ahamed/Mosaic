"""Memory rules replayed on the development texts (recorded router weights of all 40 layers, shipped model's doubt). No model run.
harm = sum of router weight^2 x ERR(level) x doubt, relative to the shipped file: a stand-in for quality, used only to rank rules. usage: longsim.py [part of a rule name] -> data/longsim.json"""
import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); D = H + '/../compact/data/'; NL = 40; ERR = np.array([1., .1139, .0313, .0073]); SB = np.repeat([843776, 942080, 1073152], [24, 8, 8]) * 8 / (3 * 2 ** 20); MB = np.repeat([843776, 942080, 1073152], [24, 8, 8]) / 1e6
bits = lambda l: np.array([0., SB[l], 3.4375, 4.5]); GIB = 3 * 2 ** 20 / 8 / 2 ** 30; pri = [(lambda x: x / x.sum())(np.load(D + f'imat{l}.npz')['gate_n']) for l in range(NL)]
def rate(g, T, P, prior, tau):
    """how much an expert is used per token, recent tokens counting more (tau tokens; None: all equal), with 150 tokens' worth of general popularity"""
    G2 = g[:P] ** 2; w = np.ones(P) if tau is None else np.exp((np.arange(P) - P + 1) / tau); m = 150 * prior * 8 * G2.mean(); np.add.at(m, T[:P].ravel(), (G2 * w[:, None]).ravel()); return m / (150 + w.sum()), 150 + w.sum()
levels = lambda m, lam, b: (m[:, None] * ERR + lam * b).argmin(1)
def price(R, gib):
    """one price per bit for all layers, so that the whole model takes gib GiB"""
    a, z = 1e-9, 1.
    for _ in range(40): q = (a * z) ** .5; h = sum(bits(l)[levels(R[l], q, bits(l))].sum() for l in range(NL)) * GIB; a, z = (q, z) if h > gib else (a, q)
    return z
def decode(g, T, d, P, n, m, tot, st, b, tau, th):
    st = st.tolist(); cap = now = sum(b[s] for s in st); debt = [0.] * 256; k = (m * tot).tolist(); reads = np.zeros(n, np.int32); out = np.ones((n, 8), np.int8)
    # All eviction scores share the same multiplier. Rebase it periodically
    # so long continuations cannot overflow exp (at ~91K rows for tau=128).
    origin = 0
    for i, t in enumerate(range(P, P + n)):
        if tau is not None and (i + 1 - origin) / tau > 32:
            scale = float(np.exp(-(i + 1 - origin) / tau))
            k = [x * scale for x in k]
            origin = i + 1
        f = 1. if tau is None else np.exp((i + 1 - origin) / tau); te, tw = T[t].tolist(), g[t].tolist()
        for j, (e, w) in enumerate(zip(te, tw)):
            w2 = w * w
            if st[e] == 0:
                debt[e] += w2 * d[t]
                if debt[e] > th: st[e] = 1; now += b[1]; reads[i] += 1; debt[e] = 0.
            out[i, j] = st[e]; k[e] += w2 * f
        while now > cap + 1e-6: q = min((e for e in range(256) if st[e] and e not in te), key=lambda e: k[e] / b[st[e]]); now -= b[st[q]]; st[q] = 0
    return out, reads, cap
def start(G, T, P, tau, gib):
    """what a conversation holds after a prompt of P tokens: per layer the levels, the use counts decode() goes on from"""
    R, tot = zip(*[rate(G[l].astype(float), T[l], P, pri[l], tau) for l in range(NL)]); q = price(R, gib); return [(R[l], tot[l], levels(R[l], q, bits(l))) for l in range(NL)]
def case(a):
    name, (kind, x, tau, th), tx, P, n, o = a; G, T, d = (np.load(H + f'/data/long_dev_{k}.npy', mmap_mode='r') for k in 'GTd'); G, T, d = np.array(G[:, o:o + P + n], float), np.array(T[:, o:o + P + n]), np.array(d[o:o + P + n])
    R, tot = zip(*[rate(G[l], T[l], P, pri[l], tau) for l in range(NL)]); lam = {'old': lambda: x / tot[0], 'price': lambda: x, 'budget': lambda: price(R, x)}[kind](); r = np.zeros(n); mb = harm = cap = 0.
    for l in range(NL): v, q, c = decode(G[l], T[l], d, P, n, R[l], tot[l], levels(R[l], lam, bits(l)), bits(l), tau, th); r += q; mb += q.sum() * MB[l]; harm += (G[l][P:] ** 2 * ERR[v] * d[P:, None]).sum(); cap += c
    ship = sum((G[l][P:] ** 2 * d[P:, None]).sum() for l in range(NL)) * ERR[1]; return name, tx, P, dict(GiB=cap * GIB, MB=mb / n, retry=float((r > 0).mean()), harm=harm / ship)
RULES = {'old': ('old', .04, None, .002)}
for B in (3.5,): RULES |= {f'budget {B} tau {t}': ('budget', B, t, .002) for t in (None, 2048, 512, 128)}
RULES['chosen: budget 4.5 tau 128 theta 0.004'] = ('budget', 4.5, 128, .004)
RULES |= {f'price tau {t}': ('price', .04 / 200, t, .002) for t in (None, 512)}
if __name__ == '__main__':
    z = np.load(H + '/data/long_dev.npz'); o = np.cumsum([0, *z['n']]); rules = {k: v for k, v in RULES.items() if len(sys.argv) < 2 or sys.argv[1] in k}; jobs = []
    for k, v in rules.items():
        for kind, P, a, b in zip(z['kind'], z['P'], o, o[1:]): jobs += [(k, v, str(kind), int(p), min(256, b - a - p), int(a)) for p in ([128, 512, 1024, 2048, 4096] if b - a > 1000 else [P])]
    with ProcessPoolExecutor(6) as ex: out = list(ex.map(case, jobs, chunksize=4))
    json.dump(out, open(H + '/data/longsim.json', 'w')); show = lambda v: '%5.2f GiB %5.1f MB %3.0f%% retry %.2f harm' % tuple(np.mean([[x[q] for q in ('GiB', 'MB', 'retry', 'harm')] for x in v], 0) * [1, 1, 100, 1])
    for k in rules:
        print(k); g = {}; [g.setdefault('chat' if t == 'chat' else p, []).append(x) for q, t, p, x in out if q == k]; [print('   ', str(p).rjust(5), show(v)) for p, v in g.items()]
        print('    at 4096:', *[f'{t}: {x["MB"]:.1f} MB {x["harm"]:.2f}' for q, t, p, x in out if q == k and p == 4096])
