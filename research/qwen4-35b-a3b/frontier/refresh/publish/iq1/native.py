"""Mosaic's IQ1 profile drives the pinned Metal engine via its binary protocol."""
import argparse
import array
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
import subprocess
import sys
import time

import bootstrap
import checkpoint
from install import paths
from server import protocol as wire, runtime, serve_options

BASE = Path(__file__).resolve().parent.parent
VOCAB = 248320
TIMEOUT = 7200
LIMIT = 9_500_000_000


def select_policy(policy):
    for key in ("MOSAIC_IQ1_SERIAL", "MOSAIC_IQ1_FAST", "MOSAIC_IQ1_TRIM"):
        os.environ.pop(key, None)
    if policy == "serial":
        os.environ["MOSAIC_IQ1_SERIAL"] = "1"
    if policy in ("fast", "trim"):
        os.environ["MOSAIC_IQ1_FAST"] = "1"
    if policy == "trim":
        os.environ["MOSAIC_IQ1_TRIM"] = "1"


def snapshot(client):
    status = json.loads(client.status(timeout=30).json)
    return {key: status.get(key) for key in ("thermal_state", "memory_pressure", "mosaic",
                                            "memory_actual", "streamed_experts", "streamed_table",
                                            "model_timing", "verify_rows", "draft_context")}


def decode_delta(before, after):
    previous = before.get("mosaic") or {}
    result = {k: v - previous[k] for k, v in (after.get("mosaic") or {}).items()
              if k in previous and k != "prioritized_loads" and v >= previous[k]}
    for group, keys in (("streamed_experts", ("loads", "routed", "read", "read_bytes", "prefetched", "read_ahead")),
                        ("model_timing", ("total_gpu_ms", "total_wall_ms"))):
        a, b = [(sample.get(group) or {}).get("decode", {}) for sample in (before, after)]
        for key in keys:
            if key in a and key in b and b[key] >= a[key]:
                result[key] = b[key] - a[key]
    return result


def delivery_rates(batches, counted, end):
    # Do not interpolate inside a burst. Merge the last partial window with its predecessor.
    start = batches[0][0]
    rates, current = [], 0
    for stamp, size in batches[1:]:
        current += size
        if current >= 256 and counted - current >= 256:
            if stamp <= start:
                return []
            rates.append(current * 1e9 / (stamp - start))
            counted -= current
            start, current = stamp, 0
    if counted >= 256 and end > start:
        rates.append(counted * 1e9 / (end - start))
    return rates


def options(capacity, rows):
    return ["--max-context", str(capacity), "--max-memory", str(LIMIT),
            "--weights", "original", "--kv-format", "int8", "--state-format", "fp32",
            "--max-concurrent-requests", "1", "--cached-states", "exact",
            "--verify-rows", rows, "--expert-file-cache", "off",
            "--ple-file-cache", "off", "--max-cache-disk", "0"]


def command(root, capacity, rows):
    parser = argparse.ArgumentParser()
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(options(capacity, rows))
    serve_options.check_serve_arguments(parser, args)
    return [str(paths.BINARY), "serve-native", str(root), *serve_options.engine_argv(args)]


def prompts(file, tokenizer, positions):
    result, names, seen = [], set(), set()
    for line in file.read_text().splitlines():
        record = json.loads(line)
        name, domain, text = (record[k] for k in ("id", "domain", "text"))
        if not all(isinstance(s, str) and s.strip() for s in (name, domain, text)):
            raise ValueError("Each prompt needs nonempty id, domain and text strings")
        ids = array.array("I", tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=False))
        if not ids or max(ids) >= VOCAB or (positions and len(ids) != positions):
            raise ValueError(f"{name} produced {len(ids)} prompt tokens, expected {positions}")
        key = hashlib.sha256(ids).hexdigest()
        if key in seen or name in names:
            raise ValueError("Duplicate prompt or id")
        names.add(name)
        seen.add(key)
        result.append((dict(id=name, domain=domain, prompt_sha256=key, positions=len(ids)), ids))
    if not result:
        raise ValueError("No prompts")
    return result


class Stream:
    def __init__(self):
        self.start = None
        self.tokens = []
        self.batches = []

    def receive(self, call, event):
        if isinstance(event, wire.StartEvent):
            if self.start is not None or event.prefix_tokens or event.matched_prompt_tokens:
                raise ValueError("Reused or restarted prompt")
            self.start = event
        if isinstance(event, wire.TokensEvent):
            if self.start is None or event.sequence_offset != len(self.tokens) or not event.tokens:
                raise ValueError("Non-contiguous token stream")
            self.batches.append((time.monotonic_ns(), len(event.tokens)))
            self.tokens.extend(event.tokens)

    def measure(self, done, stops, count, serial, begin, end):
        if (done.reason == wire.FinishReason.CANCELLED or done.bounded or done.deduplicated_tokens
                or done.prompt_tokens != count or len(self.tokens) != done.completion_tokens
                or not self.batches or not done.prefill_micros):
            raise ValueError("Incomplete, reused or inconsistent generation")
        if serial and (done.drafted_tokens or done.accepted_draft_tokens or done.draft_cycles):
            raise ValueError("Serial control performed speculative verification")
        if any(t in stops for t in self.tokens[:-1]) or max(self.tokens) >= VOCAB:
            raise ValueError("Unexpected stop or invalid token")
        first, batch = self.batches[0]
        # Exclude the entire first delivery, even when the transport coalesced tokens.
        n = max(0, len(self.tokens) - batch - int(self.tokens[-1] in stops))
        elapsed = max(end - first, 1000 * done.decode_micros)
        prefill = max(first - begin, 1000 * done.prefill_micros)
        if elapsed <= 0 or (n and not done.decode_micros):
            raise ValueError("Missing decode interval")
        return dict(tokens=self.tokens, batches_ns=self.batches, finish=done.reason.name,
                    delivery_tps=delivery_rates(self.batches, n, end),
                    counted=n, decode_ns=elapsed, decode_tps=n * 1e9 / elapsed,
                    engine_prefill_us=done.prefill_micros, engine_decode_us=done.decode_micros,
                    fresh_input_tps=count * 1e9 / prefill, first_ns=first - begin,
                    start_ns=begin, end_ns=end, wall_ns=end - begin, drafted=done.drafted_tokens,
                    accepted=done.accepted_draft_tokens, cycles=done.draft_cycles)


def generate(client, ids, steps, serial, monitor=None):
    frame = wire.RequestFrame(
        request_id=0, priority=wire.RequestPriority.NORMAL, absolute_deadline_unix_micros=0,
        remaining_deadline_micros=0, logical_max_output_tokens=steps + 1, prompt_tokens=ids,
        sampling=wire.SamplingParameters(), seed=1, constraint=wire.ConstraintMode.NONE,
        image_spans=(), score_tokens=(), generation_prompt_tokens=0,
        flags=wire.RequestFlag.RETURN_PROGRESS, cache_salt=secrets.randbits(128) or 1)
    req = runtime.GenerationRequest(frame, time.monotonic() + TIMEOUT, None,
                                    wire.request_fingerprint(frame))
    stream = Stream()
    begin = time.monotonic_ns()
    call = client.submit(req, on_event=stream.receive)
    while True:
        try:
            done = call.result(timeout=2)
            break
        except TimeoutError:
            if time.monotonic() >= req.deadline:
                call.cancel()
                raise
            if monitor:
                monitor()
    end = time.monotonic_ns()
    if call.callback_error:
        raise call.callback_error
    if client.restart_count:
        raise RuntimeError("Engine restarted")
    return stream.measure(done, client.capabilities.stop_token_ids, len(ids), serial, begin, end)


def compare(reference, candidate):
    if (reference["prompt_sha256"], reference["positions"]) != (candidate["prompt_sha256"], candidate["positions"]):
        raise ValueError("Unpaired prompts")
    a, b = reference["tokens"], candidate["tokens"]
    diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                None if len(a) == len(b) else min(len(a), len(b)))
    return dict(id=candidate["id"], domain=candidate["domain"], positions=candidate["positions"],
                delivery_tps=candidate["delivery_tps"], decode_delta=candidate["decode_delta"],
                first_mismatch=diff, serial_tps=reference["decode_tps"],
                parity=diff is None and reference["finish"] == candidate["finish"],
                counted=candidate["counted"], decode_tps=candidate["decode_tps"],
                fresh_input_tps=candidate["fresh_input_tps"], cycles=candidate["cycles"])


def report(pairs):
    names = {p["id"] for p in pairs}
    trials = {p["trial"] for p in pairs}
    repeated = (len(trials) >= 2 and len(pairs) == len(names) * len(trials)
                and len({(p["id"], p["trial"]) for p in pairs}) == len(pairs))
    eligible = len(names) >= 5 and all(
        p["positions"] == 131072 and p["parity"] and p["counted"] >= 1024 and p["cycles"] > 0
        for p in pairs)
    speed = eligible and all(p["decode_tps"] >= 100 for p in pairs)
    consistent = speed and repeated and all(
        len(p["delivery_tps"]) >= 3 and min(p["delivery_tps"]) >= 100 for p in pairs)
    return dict(pairs=pairs, serial_parity=bool(pairs) and all(p["parity"] for p in pairs),
                speed_sample_eligible=eligible,
                decode_100=speed, consistent_100=consistent,
                input_300=eligible and all(p["fresh_input_tps"] >= 300 for p in pairs),
                workload_memory_certified=False, quality_vs_original_certified=False)


def save(file, data):
    with file.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)


def benchmark(root, args, assembly_ns):
    from server.tokenization import load_tokenizer
    sys.path.insert(0, str(BASE / "diagnostics"))
    from capture_native import capture
    hardware = {k: subprocess.check_output(["sysctl", "-n", k], text=True).strip()
                for k in ["machdep.cpu.brand_string", "hw.memsize", "hw.model"]}
    if hardware["machdep.cpu.brand_string"] != "Apple M4" or int(hardware["hw.memsize"]) != 16 * 2**30:
        raise RuntimeError("This benchmark requires a base Apple M4 with 16 GiB")
    tokenizer = load_tokenizer(root / "tokenizer")
    cases = prompts(args.prompts, tokenizer, args.positions)
    needed = max(len(ids) for _, ids in cases) + args.steps + 1
    capacity = max(8192, (needed + 4095) // 4096 * 4096)
    if capacity > 1048576:
        raise ValueError("Context including generation exceeds model limit")
    output = args.output
    cmd = command(root, capacity, args.verify_rows)
    save(output / "run.json", dict(hardware=hardware, macos=platform.mac_ver()[0], command=cmd,
                                  splash=bootstrap.REV, checkpoint=checkpoint.manifest(),
                                  steps=args.steps, capacity=capacity, metal_budget=LIMIT,
                                  assembly_ns=assembly_ns, verify_rows=args.verify_rows,
                                  policy=args.policy, repeats=args.repeats,
                                  engine_sha256=hashlib.sha256(paths.BINARY.read_bytes()).hexdigest()))
    references, pairs = {}, []
    baseline = capture(-1)["swap_used_bytes"]

    def monitor():
        sample = capture(os.getpid())
        with (output / "memory.jsonl").open("a") as out:
            print(json.dumps(sample), file=out)
        if sample["swap_used_bytes"] - baseline >= 2 * 2**30:
            raise RuntimeError("Swap grew by 2 GiB")

    for trial in range(args.repeats + 1):
        serial = trial == 0
        mode = "serial" if serial else "speculative" if trial == 1 else f"speculative-{trial}"
        select_policy("serial" if serial else args.policy)
        started = time.monotonic_ns()
        client = None
        try:
            client = runtime.MultiplexedRuntime(command=cmd, startup_timeout=1200)
            if not client.wait_ready(timeout=1200):
                raise RuntimeError("Native engine did not become ready")
            caps = client.capabilities
            save(output / f"{mode}-startup.json", dict(ready_ns=time.monotonic_ns() - started,
                 context=caps.max_context_tokens, vocabulary=caps.vocabulary_size, stops=caps.stop_token_ids))
            if (caps.max_context_tokens < needed or caps.vocabulary_size != VOCAB
                    or caps.max_concurrent_requests != 1 or caps.vision):
                raise RuntimeError(f"Engine cannot serve the requested workload: {caps}")
            for index, (info, ids) in enumerate(cases):
                monitor()
                before = snapshot(client)
                row = dict(info, **generate(client, ids, args.steps, serial, monitor))
                after = snapshot(client)
                row.update(trial=trial, before=before, after=after, decode_delta=decode_delta(before, after))
                row["text"] = tokenizer.decode(row["tokens"], skip_special_tokens=False)
                save(output / f"{mode}-{index:03d}.json", row)
                print(mode, info["id"], row["counted"], f'{row["decode_tps"]:.2f} tok/s', flush=True)
                if serial:
                    references[index] = row
                else:
                    pairs.append(dict(compare(references[index], row), trial=trial))
                monitor()
        finally:
            select_policy("stock")
            if client is not None:
                client.close()
    summary = report(pairs)
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if not summary["serial_parity"]:
        raise SystemExit("Serial and speculative output diverged")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "verify", "serve", "bench"])
    parser.add_argument("--local", type=Path, help="Original GGUF filenames and draft/ directory")
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--verify-rows", choices=["auto", "all"], default="auto")
    if sys.argv[1:2] in (["bench"], ["serve"]):
        parser.add_argument("--policy", choices=["stock", "fast", "trim"],
                            default="fast" if sys.argv[1] == "bench" else "stock")
    if sys.argv[1:2] == ["bench"]:
        parser.add_argument("--repeats", type=int, default=1)
        parser.add_argument("prompts", type=Path)
        parser.add_argument("output", type=Path)
        parser.add_argument("--positions", type=int, default=131072)
        parser.add_argument("--steps", type=int, default=1056)
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("Native Metal requires Apple silicon")
    if args.action == "bench" and (args.vision or args.steps < 1 or args.positions < 0 or args.repeats < 1):
        parser.error("Benchmark accepts text only, positive steps and repeats and nonnegative positions")
    if getattr(args, "policy", None) == "trim" and args.verify_rows != "auto":
        parser.error("Trimming requires automatic verification rows")
    if args.action == "download" and args.local:
        parser.error("Use verify --local for existing files")
    select_policy("stock")
    if args.action != "download":
        os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "bench":
        args.output.mkdir(parents=True, exist_ok=False)
    try:
        from install.assembly import hold
        started = time.monotonic_ns()
        model = checkpoint.assemble(args.local, args.action == "download", args.vision)
        root, lock = hold(model)
        with lock:
            if args.action == "bench":
                benchmark(root, args, time.monotonic_ns() - started)
            elif args.action == "serve":
                select_policy(args.policy)
                subprocess.run([sys.executable, "-m", "server.server", str(root), "--model",
                                checkpoint.REPO, "--binary", str(paths.BINARY),
                                *options(135168, args.verify_rows)], cwd=paths.ROOT, check=True)
            else:
                print(f"Verified {checkpoint.manifest(args.vision)['file_bytes']} bytes. Model at {root}")
    except BaseException as exc:
        if args.action == "bench":
            save(args.output / "failure.json", dict(failure=type(exc).__name__, error=str(exc)))
        raise


if __name__ == "__main__":
    main()
