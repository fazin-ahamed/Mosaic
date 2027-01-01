"""Small CPU or Metal tests of streamed routing and draft-only projection handoff."""
from concurrent.futures import Future
from types import SimpleNamespace
import os
import tempfile
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.moe import SwitchGLU
import numpy as np

from dflash import Drafter, WINDOW
from experts import Routed, stream
from stationary import Stationary


class Experts(unittest.TestCase):
    def setUp(self):
        mx.random.seed(73)
        self.moe = SwitchGLU(128, 64, 12)
        self.moe.set_dtype(mx.bfloat16)
        nn.quantize(self.moe, bits=4, group_size=64)
        self.planes = {}
        for p in ("gate_proj", "down_proj", "up_proj"):
            w = getattr(self.moe, p)
            self.planes[p] = [np.asarray(w.weight), np.asarray(w.scales.view(mx.uint16)),
                              np.asarray(w.biases.view(mx.uint16))]
        self.size = sum(t.nbytes for parts in self.planes.values() for t in parts) // 12
        self.ref = Routed(self.moe.activation, self.planes)
        self.opt = Stationary(self.moe.activation, self.planes, 10, self.size*8)
        self.x = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)

    def compare(self, opt, route, x=None):
        ids = mx.array([[list(route)]], mx.uint32)
        x = self.x if x is None else x
        a, b = self.ref(x, ids), opt(x, ids)
        self.assertEqual(a.shape, b.shape)
        self.assertTrue(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())

    def test_budget_eviction_and_duplicates(self):
        for route in (range(8), range(4,12), [11,4,4,7,10,0,3,2], range(8)):
            self.compare(self.opt, route)
            self.assertLessEqual(len(self.opt._cache), 8)
        self.assertEqual(self.opt.calls, 4)
        self.assertTrue(self.opt.hits > 0)
        self.assertEqual(self.opt.expert_bytes, self.size)
        with self.assertRaises(ValueError):
            self.opt(self.x, mx.array([[[-1]*8]]))
        with self.assertRaises(ValueError):
            self.opt(self.x, mx.array([[[12]*8]]))

    def test_fallbacks(self):
        for budget in (0, self.size*8-1):
            opt = Stationary(self.moe.activation, self.planes, 8, budget)
            self.compare(opt, range(8))
            self.assertEqual((opt.calls, len(opt._cache)), (0, 0))
        for n in (2,4,8,32):
            x = mx.repeat(self.x, n, axis=1)
            ids = mx.array([[list(range(8))]*n], mx.uint32)
            self.assertTrue(mx.array_equal(self.ref(x,ids), self.opt(x,ids)).item())
        self.assertEqual(self.opt.calls, 0)
        self.assertEqual(len(self.opt._cache), 0)
        self.opt.slots = True
        self.compare(self.opt, range(8))
        self.assertEqual(self.opt.calls, 0)

    def test_reject_shadow_mismatch(self):
        with patch.object(Stationary, "_run", return_value=mx.zeros((1,1,8,128), mx.bfloat16)):
            self.compare(self.opt, range(8))
        self.assertFalse(self.opt.enabled)
        self.assertFalse(self.opt._cache)
        self.compare(self.opt, range(8))
        self.assertEqual(self.opt.calls, 0)

    def test_loader(self):
        layer = SimpleNamespace(mlp=SimpleNamespace(switch_mlp=self.moe))
        model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        tensors = {f'model.layers.0.mlp.switch_mlp.{p}.{field}':getattr(getattr(self.moe,p),field)
                   for p in self.planes for field in ('weight','scales','biases')}
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, MOSAIC_MLX="stationary",
                MOSAIC_SLOTS="8", MOSAIC_STATIONARY_MIB="1"):
            mx.save_safetensors(d+'/model.safetensors', tensors)
            stream(model,d,1)
            e = layer.mlp.switch_mlp
            self.assertIsInstance(e, Stationary)
            self.compare(e, range(8))
            self.assertEqual(e.calls, 1)


class Projection(unittest.TestCase):
    def test_projector_layout(self):
        from draft_ane import Projector, CHANNELS, ROWS, OUTPUT
        p = Projector.__new__(Projector)
        weight = np.broadcast_to(np.arange(CHANNELS,dtype=np.float16), (OUTPUT,CHANNELS))
        def predict(inputs):
            taps = inputs['taps']
            self.assertEqual(taps.shape, (1,CHANNELS,1,ROWS))
            self.assertEqual(taps.dtype, np.float16)
            out = weight[:,taps[0,:,0,:].argmax(axis=0)]
            return {'projected':out[None,:,None,:]}
        p.model = SimpleNamespace(predict=predict)
        self.assertEqual(p.check_layout(weight), 0)
        p.model = SimpleNamespace(predict=lambda inputs: {'projected':predict(inputs)['projected'][...,::-1]})
        with self.assertRaises(AssertionError):
            p.check_layout(weight)

    def probe(self, failure=False):
        class Worker:
            def submit(self, x):
                f = Future()
                if failure:
                    f.set_exception(RuntimeError('native execution unavailable'))
                else:
                    f.set_result(x)
                return f
        d = Drafter.__new__(Drafter)
        d.layers = [{}]
        d.defer = True
        d.w = {'fc.weight': mx.eye(2), 'hidden_norm.weight': mx.ones(2)}
        d.projector = Worker()
        d.kv_rows = lambda h, w, start: h
        return d

    def test_handoff(self):
        for size, complete in ((64,64), (83,64), (WINDOW+83,1984)):
            d = self.probe()
            d.reset(size)
            for i in range(0,size,16):
                d.ingest(mx.ones((min(size-i,16),2)), min(size,i+16))
            d._flush()
            # At 2131 positions, only [80,2131) remains. The aligned
            # 64-row blocks in [128,2112) are the only whole projections.
            self.assertEqual(d.coreml_rows, complete)
            self.assertFalse(d.offloads)
            self.assertEqual(d.coreml_failures, 0)
            self.assertEqual(sum(x.shape[0] for x in d.kv[0]), min(size,WINDOW+size%16))

    def test_failed_projection_replays_in_mlx(self):
        ref, d = self.probe(), self.probe(True)
        ref.projector = None
        for obj in (ref,d):
            obj.reset(64)
            for i in range(4):
                obj.ingest(mx.ones((16,2)), (i+1)*16)
            obj._flush()
        self.assertTrue(mx.array_equal(ref.kv[0][0],d.kv[0][0]).item())
        self.assertEqual((d.coreml_rows,d.coreml_failures), (0,1))
        self.assertIsNone(d.projector)


if __name__ == "__main__":
    unittest.main()
