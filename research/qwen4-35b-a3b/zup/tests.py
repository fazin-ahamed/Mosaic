"""Regression tests for the CPU representations. No model load or CUDA required."""
from hashlib import sha256
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from audit import DEST, save, sha
from context import ENTRY, HEADER, N, PAGE, compress, decode, header, pages, restore, transpose
from index import WIDTH, compact
from packed import pack


class Pages(unittest.TestCase):
    def test_layout(self):
        plan = list(pages())
        self.assertEqual(sum(n for _, n, _, _ in plan), 1_308_898_464)
        self.assertEqual(sum(n for k, n, _, _ in plan if k == "index"), 2720 * N)
        self.assertEqual(sum(n for k, n, _, _ in plan if k in ("keys", "values")), 6784 * N)
        self.assertEqual(HEADER.size + ENTRY.size * len(plan), 245560)
        self.assertTrue(all(0 < n <= PAGE and n % unit == 0 for _, n, unit, _ in plan))

    def test_reversible(self):
        for width in (4, 18, 24, 34):
            raw = bytes(range(width)) * 177
            digest = sha256(raw).digest()
            frames = raw, compress(raw), compress(transpose(raw, width))
            for mode, frame in enumerate(frames):
                with self.subTest(width=width, mode=mode):
                    self.assertEqual(decode(frame, mode, len(raw), width, digest), raw)

    def test_reject_bad_page(self):
        raw = bytes(1024)
        digest = sha256(raw).digest()
        frame = compress(raw)
        for args in ((raw, 3, 1024, 4, digest), (raw, 0, 1024, 4, bytes(32)),
                     (frame[:-1], 1, 1024, 4, digest), (frame, 1, 512, 4, digest),
                     (frame, 1, 1024, 0, digest), (frame, 2, 1024, 34, digest),
                     (frame, 1, PAGE + 1, 1, digest), (raw, 0, 128, 1, digest)):
            with self.assertRaises(ValueError):
                decode(*args)

    def test_reject_wrong_recipe_index_or_offset(self):
        plan = list(pages())
        key = "12" * 32
        blob = header(plan, key) + bytes(ENTRY.size * len(plan))
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            file = Path(tmp) / "test.zup"
            file.write_bytes(blob)
            for recipe, digest in (("00" * 32, sha(blob)), (key, "00" * 32)):
                with self.assertRaisesRegex(ValueError, "recipe or index"):
                    restore(file, None, recipe, digest)
            with self.assertRaisesRegex(ValueError, "index bounds"):
                restore(file, None, key, sha(blob))
            file.write_bytes(blob[:-1])
            with self.assertRaisesRegex(ValueError, "recipe or index"):
                restore(file, None, key, sha(blob[:-1]))


class Layouts(unittest.TestCase):
    def test_sparse_plane(self):
        rows = np.zeros((N, 2, WIDTH), dtype="u1")
        rows[-1, 0, 0] = 255
        rows[3, 1, 0] = 128
        self.assertIsNone(compact(rows[:-1]))
        for extra in (-1, 8):
            if extra >= 0:
                rows[extra, 1, -1] = 42
            payload, slot = compact(rows)
            self.assertEqual(slot, extra)
            self.assertEqual(payload[-8:], struct.pack("<i4x", slot))
            self.assertEqual(payload[:N*WIDTH], rows[:, 0].tobytes())
            self.assertEqual(payload[N*WIDTH:-WIDTH-8], rows[3::4, 1].tobytes())
            self.assertEqual(payload[-WIDTH-8:-8], bytes(WIDTH) if slot < 0 else rows[slot, 1].tobytes())
        rows[0, 1, 0] = 1
        self.assertIsNone(compact(rows))

    def test_odd_rows_and_final_nibble(self):
        w = np.arange(5*32, dtype="u1").reshape(5, 32)
        s = np.array([[1], [1], [1], [1], [2]], dtype="<u2")
        b = np.full_like(s, 0x8000)
        raw, alt, entries, _ = pack(w, s, b)
        self.assertEqual(entries, 2)
        self.assertEqual(alt[128:160], raw[128:160])
        self.assertEqual(alt[160:], struct.pack("<4H", 1, 0x8000, 2, 0x8000) + bytes(6) + bytes([1, 0]))

    def test_metadata_fallback(self):
        for rows in (1, 130):
            s = np.arange(rows*32, dtype="<u2").reshape(rows, 32)
            w = np.zeros((rows, 1024), dtype="u1")
            raw, alt, entries, unique = pack(w, s, s)
            self.assertEqual((entries, unique), (0, s.size))
            self.assertEqual(alt[w.size:], raw[w.size:])
            with self.assertRaises(ValueError):
                pack(w[:, :-1], s, s)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    save("tests.json", dict(tests=result.testsRun, errors=len(result.errors), failures=len(result.failures)))
    raise SystemExit(int(not result.wasSuccessful()))
