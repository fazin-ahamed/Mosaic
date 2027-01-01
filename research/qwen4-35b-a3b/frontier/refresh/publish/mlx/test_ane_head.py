"""Run with numpy and coremltools 9. No Mac required for export and host checks."""
import unittest
from types import SimpleNamespace
import numpy as np
from ane_head import K, VOCABS, audit, boundaries, check_predictions, convert, merge, reference, vectors


class HeadTests(unittest.TestCase):
    def test_export(self):
        for vocab in VOCABS:
            for tiled in (False, True):
                audit(convert(vocab, tiled).get_spec(), vocab, tiled)
            # With coremltools 9.0 the public INT32 output masks a UINT16 TopK.
            with self.assertRaisesRegex(ValueError, "Unsafe UINT16"):
                audit(convert(vocab, control=True).get_spec(), vocab, False)

    def test_proposals(self):
        for vocab in (65536, 65537, *VOCABS):
            for tiled in (False, True):
                for x in vectors(vocab):
                    # Force the opposite tie order in the proposal. The merge
                    # must recover stable global order, even at the cutoff.
                    chunks = []
                    for a, b in boundaries(vocab, tiled):
                        local = np.argsort(-x[a:b][::-1].astype(np.float32), kind="stable")[:K+1]
                        local = (b-a-1-local).astype(np.uint16 if tiled else np.int32)
                        chunks.append(local.astype(np.int32)+a)
                    ids = np.concatenate(chunks)
                    np.testing.assert_array_equal(merge(x, x[ids], ids, tiled), reference(x))

    def test_malformed(self):
        x = np.arange(100, dtype=np.float16)
        ids = np.arange(99, 99-K-1, -1, dtype=np.int32)
        for bad in (ids[:-1], ids.astype(np.uint16), ids*0, ids+1, -ids):
            with self.assertRaises(ValueError):
                merge(x, x[ids], bad, False)
        with self.assertRaises(ValueError):
            merge(x, x[ids]+1, ids, False)
        with self.assertRaises(ValueError):
            merge(x, x[ids].astype(np.float32), ids, False)
        x[12] = np.nan
        with self.assertRaises(ValueError):
            merge(x, x[ids], ids, False)

    def test_probe_records_invalid_id(self):
        spec = SimpleNamespace(description=SimpleNamespace(output=[SimpleNamespace(name=k) for k in ("v", "i")]))
        model = SimpleNamespace(predict=lambda _:{"v":np.ones(K+1,np.float16),"i":np.arange(-1,K,dtype=np.int32)})
        cases = []
        with self.assertRaisesRegex(ValueError,"Out-of-tile"):
            check_predictions(model, spec, 65537, False, cases)
        self.assertEqual(cases[0]["returned"][0], -1)


if __name__ == "__main__":
    unittest.main()
