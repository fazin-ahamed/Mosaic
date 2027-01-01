"""Guarded Linux-only MLX CPU component test. No target generation."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

out = Path(os.environ["H2_OUTPUT_DIR"])
prior = out.parents[1] / "run-20261231-ora"
root = Path(__file__).resolve().parents[3]
refresh = Path(__file__).resolve().parents[1] / "frontier/refresh"
sys.path.insert(0, str(refresh / "publish/mlx"))

from dflash import Drafter, proposal_logits, weights
from draft_pages import DraftPages, PAGE, PREFIX, SPECIAL, VOCAB
from test_draft_pages import check_scores

mx.set_default_device(mx.cpu)
fixed = 65536
mx.random.seed(2031)
head = nn.QuantizedLinear(2048, 64, bias=False, group_size=64, bits=4)
receipts = json.loads((prior / "prior/profiles.json").read_text())["artifacts"]
digests = {}
for name in ("weight", "scales", "biases"):
    path = refresh / "draft" / ("lm_head." + name)
    with path.open("rb") as f:
        try:
            digests[name] = hashlib.file_digest(f, "sha256").hexdigest()
            assert digests[name] == receipts[str(path.relative_to(root))]["sha256"]
            f.seek(0)
            raw = np.fromfile(f, dtype="<u4" if name == "weight" else "<u2")
            a = mx.array(raw.reshape(VOCAB, 256 if name == "weight" else 32))
            setattr(head, name, a if name == "weight" else a.view(mx.bfloat16))
            mx.eval(getattr(head, name))
            del raw
        finally:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

check_scores(head, False)
selector = DraftPages(head, False)
selector.reset([PREFIX + PAGE * i for i in range(128)])
x = mx.random.normal((3, 2048)).astype(mx.bfloat16)
mx.eval(x)
def bench(mode):
    start = time.perf_counter_ns()
    if mode == "pages":
        ids, values = selector.candidates(x)
    else:
        logits = proposal_logits(head, x, fixed if mode == "prefix" else 0)
        ids = mx.argpartition(-logits, 15, axis=-1)[:, :16]
        values = mx.take_along_axis(logits, ids, axis=-1).astype(mx.float32)
    mx.eval(ids, values)
    return (time.perf_counter_ns() - start) / 1e6

times = {"full": [], "prefix": [], "pages": []}
for name in times:
    bench(name)
for order in (list(times), list(reversed(times))) * 4:
    for name in order:
        times[name].append(bench(name))

coverage = {}
for line in (prior / "routeControl/answers.jsonl").read_text().splitlines():
    record = json.loads(line)
    tokens = record["tokens"]
    selector.reset([])
    selector.observe(tokens[:1])
    selected = prefix = full = rows = 0
    for anchor, token in zip(tokens, tokens[1:]):
        # One hypothetical decision per reference step. Never draft from future IDs.
        refill = selector.cooldown > 0
        common = token < PREFIX or token >= SPECIAL
        selected += int(refill or common or token // PAGE in selector.recent)
        prefix += int(token < fixed or anchor >= fixed)
        rows += VOCAB if refill else selector.pages().size * PAGE
        if refill:
            full += 1
            selector.cooldown -= 1
        else:
            selector.packets += 1
        selector.observe([token])
    coverage[record["task"]] = dict(decisions=len(tokens)-1, pages_selected=selected,
                                   prefix_selected=prefix, full_fallbacks=full, scanned_rows=rows)
assert len(coverage) == 5
report = dict(device=str(mx.default_device()), head_sha256=digests,
              shape=list(x.shape), input="synthetic hidden rows", samples_ms=times,
              median_ms={k: median(v) for k, v in times.items()}, replay=coverage,
              rows=dict(full=VOCAB, prefix=fixed, pages=PREFIX+VOCAB-SPECIAL+128*PAGE))
report["totals"]={key:sum(row[key] for row in coverage.values()) for key in next(iter(coverage.values()))}
report["totals"]["prefix_rows_min"]=fixed*report["totals"]["decisions"]

# Smoke-test the real five-layer network on controlled tap inputs. Load just
# the anchor and mask embeddings. Never treat these IDs as generated output.
anchor = 151902
embeds = []
for name in ("weight", "scales", "biases"):
    path = refresh / "draft" / ("model.embed_tokens." + name)
    with path.open("rb") as f:
        try:
            assert hashlib.file_digest(f, "sha256").hexdigest() == receipts[str(path.relative_to(root))]["sha256"]
            step = 1024 if name == "weight" else 64
            data = []
            for token in (anchor, 248077):
                f.seek(token * step)
                data.append(f.read(step))
            a = mx.array(np.frombuffer(b"".join(data), "<u4" if step == 1024 else "<u2").reshape(2, -1))
            embeds.append(a if step == 1024 else a.view(mx.bfloat16))
        finally:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
def embed(ids):
    assert ids.tolist() == [anchor] + [248077] * (ids.size-1)
    return mx.dequantize(*[plane[(ids != anchor).astype(mx.uint32)] for plane in embeds],
                         group_size=64, bits=4)

checkpoint = refresh / "draft/model.safetensors"
with checkpoint.open("rb") as f:
    try:
        target = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed,
            layers=[SimpleNamespace(attn_hyper_connection=lambda x:(x,None)) for _ in range(40)]), lm_head=head)
        draft = Drafter(target, weights(checkpoint), defer=True)
        draft.pages = selector
        selector.reset([anchor])
        draft.reset(16)
        for tap in draft.taps:
            tap(mx.random.normal((1,16,2048)).astype(mx.bfloat16))
        draft.commit()
        guesses = draft.propose(anchor,3)
        assert len(guesses)==3 and all(0<=t<VOCAB for t in guesses)
        assert draft.propose(anchor,3)==guesses and draft.offset==16
        report["draft_smoke"] = dict(proposals=guesses, same_on_repeat=True, input="synthetic taps",
                                    layers=len(draft.layers), **selector.stats())
    finally:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
(out / "component.json").write_text(json.dumps(report, indent=2)+"\n")
print(report["median_ms"])
print("Candidate inclusion only", coverage)
