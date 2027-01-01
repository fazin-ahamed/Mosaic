"""Portable integration checks. No model execution or speed evidence."""
import array
import hashlib
import json
import struct
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import patch
import unittest

import bootstrap
import checkpoint as ck
import native
from server import protocol as w, runtime
from install import gguf


def fixture():
    # Speak the actual engine framing on a pipe so client validation runs as in production.
    def send(kind, payload):
        sys.stdout.buffer.write(w.serialize_frame(w.Frame(kind, payload)))
        sys.stdout.buffer.flush()
    send(w.FrameType.READY, w._READY.pack(1, 135168, 0, 248320, 9, 1) + struct.pack("<I", 248001))
    stream = sys.stdin.buffer
    head = stream.read(w._HEADER.size)
    _, _, kind, size = w._HEADER.unpack(head)
    assert kind == w.FrameType.REQUEST
    req = w._REQUEST.unpack_from(stream.read(size))
    key = req[0]
    assert req[5] == 4 and req[6] == 3, req[:8]
    send(w.FrameType.START, w._START.pack(key, 0, 0, 0, 0, 0, 0, 0))
    for off, ids in ((0, [4]), (1, [7, 9]), (3, [3])):
        send(w.FrameType.TOKENS, w._TOKENS.pack(key, off, len(ids)) + array.array("I", ids).tobytes())
    send(w.FrameType.DONE, w._DONE.pack(key, 1, 0, 3, 4, 20, 300000, 300020, 0, 6, 2, 2, 0))
    stream.read()


class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The document preview worker loads libproc on import. No media tests run here.
        if sys.platform != "darwin" and "server.video_worker" not in sys.modules:
            sys.modules["server.video_worker"] = types.ModuleType("server.video_worker")
            cls.addClassCleanup(sys.modules.pop, "server.video_worker", None)

    def test_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "build"
            bootstrap.prepare(ARCHIVE, dest)
            bootstrap.prepare(ARCHIVE, dest)
            text = (dest / bootstrap.CPP).read_text()
            self.assertEqual(text.count("MOSAIC_IQ1_SERIAL"), 1)
            self.assertIn("StepCosts::forced(width, width, std::nullopt)", text)
            import native_edits as edits
            self.assertIn("MOSAIC_IQ1_TRIM", text)
            self.assertEqual((dest / edits.HEADER).read_bytes(), (bootstrap.HERE / "MosaicAdmission.hpp").read_bytes())
            self.assertIn("MosaicAdmission::guests", (dest / edits.EXPERT).read_text())
            self.assertIn("mosaic_verify_one", (dest / edits.SELECTOR).read_text())
            self.assertIn('w.object("mosaic"', (dest / edits.STATUS).read_text())
            metal = (dest / edits.METAL).read_text()
            for name in ("mosaic_verify_one", "draft_verify_rows"):
                self.assertEqual(metal.count(f"kernel void {name}("), 1)
            with self.assertRaises(ValueError):
                bootstrap.patch(text.encode())
            with self.assertRaises(ValueError):
                bootstrap.prepare(dest / "LICENSE", dest)

    def test_headers(self):
        first, second = (HEADERS / p.source for p in ck.PARTS[:2])
        draft = HEADERS / "draft-config.json"
        ck.PARTS[2].verify(draft)
        with self.assertRaises(ValueError):
            ck.PARTS[0].verify(first)
        with self.assertRaises(ValueError):
            ck.Part("bad", "bad", draft.stat().st_size, "0" * 64).verify(draft)
        self.assertEqual(ck.inspect(first, second, draft)["vocab_size"], 248320)
        with self.assertRaises(ValueError):
            ck.inspect(second, first, draft)
        with tempfile.TemporaryDirectory() as tmp:
            from install.local import _split_parts
            folder = Path(tmp)
            path = ck.aliases(folder, {ck.PARTS[0]: first, ck.PARTS[1]: second})
            self.assertTrue(path.samefile(first))
            self.assertEqual(list(_split_parts(path)), [p.alias for p in ck.PARTS[:2]])
            with self.assertRaises(FileExistsError):
                ck.aliases(folder, {ck.PARTS[0]: second})

    def test_assembly(self):
        # Use explicit test-only pins for the header fragments. The Mac engine
        # model-check is stubbed. All aliasing, assembly and locks are real.
        with tempfile.TemporaryDirectory() as tmp:
            from install import assembly, paths, upstream
            folder = Path(tmp)
            (folder / "draft").mkdir()
            parts = []
            for p, fragment in zip(ck.PARTS, [ck.PARTS[0].source, ck.PARTS[1].source,
                                              "draft-config.json", "draft-start.bin"], strict=True):
                path = HEADERS / fragment
                (folder / Path(p.alias).parent / p.source).symlink_to(path.resolve())
                parts.append(ck.Part(p.source, p.alias, path.stat().st_size,
                                     hashlib.sha256(path.read_bytes()).hexdigest()))
            buf = (HEADERS / "draft-start.bin").read_bytes()
            end = 8 + int.from_bytes(buf[:8], "little")
            weights = json.loads(buf[8:end])
            self.assertEqual(weights["candidate_selector.predecessor_codebook"]["shape"], [248320, 256])
            self.assertEqual(end + max(v["data_offsets"][1] for v in weights.values()
                                       if "data_offsets" in v), ck.PARTS[3].size)
            with (patch.object(ck, "PARTS", tuple(parts)), patch.object(paths, "DATA", folder),
                  patch.object(paths, "MODELS", folder / "models"),
                  patch.object(paths, "PIN_OWNERS", folder / "pins"),
                  patch.object(upstream, "_model_check", return_value={"family": "Qwen4-35B-A3B"})):
                link = ck.assemble(folder)
                root, lock = assembly.hold(link)
                with lock:
                    self.assertTrue((root / "tokenizer/tokenizer.json").is_file())
                    self.assertTrue((root / "draft/model.safetensors").samefile(HEADERS / "draft-start.bin"))
                    self.assertEqual(len(list((root / "target").glob("*.gguf"))), 2)

    def test_chat(self):
        from server.tokenization import load_tokenizer
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for key, data in gguf.derived_files(HEADERS / ck.PARTS[0].source).items():
                path = folder / key
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
            tok = load_tokenizer(folder / "tokenizer")
            source = folder / "sample.jsonl"
            data = json.dumps(dict(text="Calculate 17 × 19.", domain="math", id="math")) + "\n"
            source.write_text(data)
            info, tokens = native.prompts(source, tok, 0)[0]
            self.assertIn("17", tok.decode(tokens))
            self.assertGreater(info["positions"], 4)
            with self.assertRaises(ValueError):
                native.prompts(source, tok, 131072)
            source.write_text(data * 2)
            with self.assertRaises(ValueError):
                native.prompts(source, tok, 0)
            if LONG_CASES:
                batch = native.prompts(LONG_CASES, tok, 131072)
                self.assertEqual(len(batch), 5)

    def test_argv(self):
        cmd = native.command("model", 135168, "all")
        self.assertEqual(cmd[1:6], ["serve-native", "model", "135168", "9500000000", "0"])
        self.assertIn("--verify-rows", cmd)
        self.assertIn("exact", cmd)

    def test_wire(self):
        client = runtime.MultiplexedRuntime(command=[sys.executable, __file__, "fixture"])
        try:
            self.assertTrue(client.wait_ready(timeout=10))
            row = native.generate(client, array.array("I", [2, 3, 4]), 3, False)
            self.assertEqual(row["tokens"], [4, 7, 9, 3])
            self.assertEqual(row["counted"], 3)
            self.assertEqual(row["accepted"], 2)
            self.assertLessEqual(row["decode_tps"], 10)
        finally:
            client.close()

    def test_accounting(self):
        s = native.Stream()
        with self.assertRaises(ValueError):
            s.receive(None, w.StartEvent(1, 0, 0, 42))
        s.receive(None, w.StartEvent(1, 0, 0))
        with self.assertRaises(ValueError):
            s.receive(None, w.TokensEvent(1, 1, (3,)))
        s.receive(None, w.TokensEvent(1, 0, (4, 3)))
        s.receive(None, w.TokensEvent(1, 2, (9, 8)))
        done = w.DoneEvent(1, w.FinishReason.STOP, 5, 4, 1, 100, 105, (), 0, 3, 1, 1)
        args = ((8,), 5, False, 1, s.batches[0][0] + 200000)
        row = s.measure(done, *args)
        self.assertEqual(row["counted"], 1)
        self.assertEqual(row["decode_ns"], 200000)
        from dataclasses import replace
        for broken in (replace(done, bounded=True), replace(done, deduplicated_tokens=1),
                       replace(done, completion_tokens=3)):
            with self.assertRaises(ValueError):
                s.measure(broken, *args)
        with self.assertRaises(ValueError):
            s.measure(done, (8,), 5, True, 1, args[-1])

    def test_windows(self):
        batches = [(i * 2_560_000_000, 256) for i in range(5)]
        self.assertEqual(native.delivery_rates(batches, 1024, batches[-1][0]), [100] * 4)
        rates = native.delivery_rates(batches, 1023, batches[-1][0])
        self.assertEqual(len(rates), 3)
        self.assertLess(rates[-1], 100)
        self.assertEqual(native.delivery_rates(batches[:1], 0, 25), [])

    def test_counters(self):
        def status(n):
            return dict(streamed_experts=dict(decode=dict(read_bytes=n, loads=n)),
                        model_timing=dict(decode=dict(total_gpu_ms=n * 2)))
        self.assertEqual(native.decode_delta(status(2), status(9)), dict(read_bytes=7, loads=7, total_gpu_ms=14))
        self.assertEqual(native.decode_delta(status(9), status(2)), {})
        self.assertEqual(native.decode_delta(dict(streamed_experts=None), status(9)), {})
        before = dict(mosaic=dict(scheduled_rows=4, laid_rows=3, prioritized_loads=6))
        after = dict(mosaic=dict(scheduled_rows=12, laid_rows=9, prioritized_loads=14))
        self.assertEqual(native.decode_delta(before, after), dict(scheduled_rows=8, laid_rows=6))

    def test_gates(self):
        row = dict(id="a", domain="coding", positions=131072, prompt_sha256="a", tokens=[1, 2, 3], finish="STOP",
                   counted=2, decode_tps=101, fresh_input_tps=302, cycles=3, decode_delta={},
                   delivery_tps=[101, 102, 103, 104])
        result = native.compare(row, dict(row, tokens=[1, 3, 2]))
        result["trial"] = 1
        self.assertEqual(result["first_mismatch"], 1)
        self.assertFalse(native.report([result])["decode_100"])
        pairs = [dict(result, id=str(n), parity=True, first_mismatch=None, counted=1024) for n in range(5)]
        self.assertTrue(native.report(pairs)["decode_100"])
        self.assertFalse(native.report(pairs)["consistent_100"])
        repeated = pairs + [dict(p, trial=2) for p in pairs]
        self.assertTrue(native.report(repeated)["consistent_100"])
        for bad in (repeated[:-1], pairs + pairs, repeated[:-1] + [repeated[6]]):
            self.assertFalse(native.report(bad)["consistent_100"])
        for change in (dict(delivery_tps=[110, 99, 113]), dict(delivery_tps=[]),
                       dict(decode_tps=99), dict(parity=False)):
            self.assertFalse(native.report(repeated[:-1] + [dict(repeated[-1], **change)])["consistent_100"])
        for change in (dict(decode_tps=99), dict(parity=False), dict(counted=1023), dict(cycles=0),
                       dict(positions=131071)):
            self.assertFalse(native.report(pairs[:-1] + [dict(pairs[-1], **change)])["decode_100"])
        with self.assertRaises(ValueError):
            native.compare(row, dict(row, prompt_sha256="b"))


if __name__ == "__main__":
    if sys.argv[1:] == ["fixture"]:
        fixture()
    else:
        HEADERS, ARCHIVE = map(Path, sys.argv[1:3])
        LONG_CASES = Path(sys.argv[3]) if len(sys.argv) > 3 else None
        unittest.main(argv=[sys.argv[0], "-v"])
