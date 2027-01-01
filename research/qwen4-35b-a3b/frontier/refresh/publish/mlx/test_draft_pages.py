"""Device-independent Qwen4 draft checks. Add --metal on Apple silicon."""
import argparse
from concurrent.futures import Future
from unittest.mock import patch
import mlx.core as mx
import mlx.nn as nn

from dflash import Drafter
from draft_pages import DraftPages, PAGE, CAPACITY, PREFIX, SPECIAL, VOCAB, project
from verified import generate


def check_policy(head):
    p = DraftPages(head, False)
    p.reset([80000] + [1] * 2048)
    assert not p.recent
    p.observe([PREFIX, PREFIX + 1, SPECIAL - 1, SPECIAL, VOCAB - 1])
    assert len(p.recent) == 2 and not p.cooldown
    pages = p.pages().tolist()
    assert pages == sorted(set(pages)) and pages[-1] == VOCAB // PAGE - 1
    for token in (-1, VOCAB):
        try:
            p.observe([token])
        except ValueError:
            continue
        raise AssertionError("Invalid ID accepted")
    p.reset([PREFIX + PAGE * i for i in range(CAPACITY)])
    p.observe([PREFIX, PREFIX + PAGE * CAPACITY])
    assert len(p.recent) == CAPACITY and PREFIX // PAGE + 1 not in p.recent
    p.reset([])
    assert not p.recent and p.packets == p.full == p.misses == 0

    class Target:
        eos_token_ids = {3}
        def make_cache(self):
            return []
        def __call__(self, ids, cache):
            return (mx.arange(4) == (ids[..., None] + 1)).astype(mx.float32)

    class Wrong:
        pages = p
        def reset(self, length): pass
        def commit(self): pass
        def propose(self, anchor, limit):
            return [80001] * limit

    t = Target()
    ids, _ = generate(t, t, [0], 12, 4, drafter=Wrong())
    assert ids == [1, 2, 3] and not p.recent

    # A delayed Core ML job must never block proposal generation.
    draft = Drafter.__new__(Drafter)
    draft.layers = [{}]
    draft.defer = draft.skip_late = True
    draft.w = {'fc.weight': mx.eye(2), 'hidden_norm.weight': mx.ones(2)}
    draft.kv_rows = lambda h, w, start: h
    draft.reset(64)
    draft.offloads[0] = Future()
    draft._project(mx.ones((64, 2)), 0)
    assert draft.coreml_late_rows == 64 and not draft.coreml_rows and not draft.offloads


def check_receipts():
    from compare import page_result
    rows = [dict(prompt=i, steps=200, prompt_tokens=2048, prompt_sha256=str(i),
                 prefill_tps=100, peak_GB=4, seconds=1.5, sha256=str(i),
                 token_ids=[i]*201, draft_head_backend='metal', offered=210, accepted=150,
                 shared_packets=3, page_packets=53, coreml_draft_rows=128) for i in range(1,7)]
    result = page_result('hybrid', rows, rows)
    assert result['passed100'] and result['accepted'] == 900 and result['coreml_draft_rows'] == 768
    combined = [dict(r, continuation=True, top_packets=54, full_packets=1) for r in rows]
    assert page_result('hybrid-combined',combined,rows)['top_packets']==324
    try:
        page_result('combined',[dict(combined[0],top_packets=0),*combined[1:]],rows)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Missing selector dispatch passed")
    for change in (dict(token_ids=[1,2]), dict(page_packets=0), dict(coreml_draft_rows=0),
                   dict(coreml_failures=1), dict(draft_head_backend='mlx')):
        try:
            page_result('hybrid', [dict(rows[0], **change), *rows[1:]], rows)
        except RuntimeError:
            continue
        raise AssertionError("Invalid comparison passed")


def check_source():
    from draft_top import reducer
    reducer.cache_clear()
    with patch.object(mx.fast,"metal_kernel",side_effect=lambda **kw:kw):
        first, merge = reducer(True), reducer(False)
    reducer.cache_clear()
    assert first['input_names']==['values'] and 'labels[' not in first['source']
    assert merge['input_names']==['values','labels'] and 'labels[at]' in merge['source']
    # Only validate the generated variants here. --metal checks actual results.
    from route_tiles import kernel
    kernel.cache_clear()
    with patch.object(mx.fast, "metal_kernel", side_effect=lambda **kw: kw):
        expert = kernel()
        draft = kernel(draft=True)
    kernel.cache_clear()
    assert expert['name'] != draft['name']
    assert 'routes[tile+2+r] / F' in expert['source'] and 'routes_shape' not in expert['source']
    assert 'r * uint(routes_shape[0]) + tile' in draft['source'] and ' / F' not in draft['source']
    assert 'const uint count = R;' in draft['source']


def check_top(metal):
    from draft_top import shortlist
    import numpy as np
    # Check every tile merge on CPU. A device run also checks real shader dispatch.
    def reference(*,inputs,grid,threadgroup,output_shapes,output_dtypes):
        data=np.asarray(inputs[0].astype(mx.float32))
        labels=np.asarray(inputs[1]) if len(inputs)>1 else np.broadcast_to(np.arange(data.shape[1]),data.shape)
        n,width=data.shape
        tiles=(width+255)//256
        assert grid==(32*tiles,n,1) and threadgroup==(32,1,1)
        assert output_shapes==[(n,16*tiles)]*2 and output_dtypes==[mx.float32,mx.uint32]
        def padded(x,value):
            return np.pad(x,((0,0),(0,tiles*256-width)),constant_values=value).reshape(n,tiles,256)
        v=padded(data,-np.inf)
        ids=padded(labels,0xffffffff)
        take=np.lexsort((ids,-v),axis=-1)[:,:,:16]
        return [mx.array(np.take_along_axis(x,take,axis=2).reshape(n,-1),dtype=d)
                for x,d in zip((v,ids),output_dtypes)]
    rng=np.random.default_rng(45)
    for width in (16,255,257,4097,49472,65536,248320):
        x=rng.integers(-128,128,size=(3,width)).astype(np.float32)
        x[0]=0
        x[1,-1]=200
        picks=np.argsort(-x,kind="stable")[:,:16]
        scores=np.take_along_axis(x,picks,axis=1)
        logits=mx.array(x,dtype=mx.bfloat16)
        if metal:
            ids,vals=shortlist(logits)
        else:
            with patch("draft_top.reducer",return_value=reference):
                ids,vals=shortlist(logits)
        np.testing.assert_array_equal(np.asarray(ids),picks)
        np.testing.assert_array_equal(np.asarray(vals),scores)


def fixture(k):
    # Use a small backing matrix repeated over the full ID space.
    head = nn.QuantizedLinear(k, 64, bias=False, group_size=64, bits=4)
    w = mx.random.normal((PAGE * 5, k)).astype(mx.bfloat16)
    arrays = mx.quantize(w, group_size=64, bits=4)
    head.weight, head.scales, head.biases = [
        mx.tile(a, (VOCAB // (PAGE * 5), 1)) for a in arrays]
    return head


def check_scores(head, metal):
    p = DraftPages(head, metal)
    p.reset([65537, 151902, 200100, 165242])
    k = head.weight.shape[-1] * 8
    pages = p.pages()
    rows = (pages[:, None] * PAGE + mx.arange(PAGE, dtype=mx.uint32)).reshape(-1)
    assert rows.dtype == mx.uint32
    for n in (1, 2, 3):
        x = mx.random.normal((n, 2 * k)).astype(mx.bfloat16)[:, ::2]
        ref = head(x)
        compact = project(head, x, pages, metal)
        assert compact.shape == (n, rows.size)
        # Small differences from the Metal reduction can only affect proposals.
        control = ref[:, rows].astype(mx.float32)
        err = mx.max(mx.abs(compact.astype(mx.float32) - control)).item()
        assert err <= max(0.001, 0.01 * mx.max(mx.abs(control)).item()), (n, err)
        ids, scores = p.candidates(x)
        local = mx.argpartition(-compact, 15, axis=-1)[:, :16]
        assert mx.array_equal(ids, rows[local]).item()
        assert mx.array_equal(scores, mx.take_along_axis(compact, local, axis=-1)).item()
        assert ids.dtype == mx.uint32 and mx.max(ids).item() < VOCAB
        print("rows", n, "max absolute draft error", err)
    p.observe([180000])
    assert p.misses == 1
    for _ in range(4):
        ids, scores = p.candidates(x)
        assert mx.array_equal(ids, mx.argpartition(-ref, 15, axis=-1)[:, :16]).item()
    assert p.cooldown == 0 and p.full == 4
    p.candidates(x)
    assert p.packets == 4
    assert 180000 // PAGE in p.pages().tolist()
    p.reset([])
    # All zero scores expose tie handling and integer remapping.
    ids, scores = p.candidates(mx.zeros((1, k), dtype=mx.bfloat16))
    assert len(set(ids.tolist()[0])) == 16 and mx.max(mx.abs(scores)).item() == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    mx.set_default_device(mx.gpu if args.metal else mx.cpu)
    mx.random.seed(1148)
    check_source()
    check_receipts()
    check_top(args.metal)
    head = fixture(2048 if args.metal else 512)
    check_policy(head)
    check_scores(head, args.metal)
    print("Draft page tests passed on", mx.default_device())
