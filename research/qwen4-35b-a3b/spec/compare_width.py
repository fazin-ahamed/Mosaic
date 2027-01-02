"""Measure discarded work on new prompts with the same loaded expert bank."""
import json

import worker
from template import render


PROMPTS = (
    "Implement a Python generator that yields overlapping windows of length three from any iterable. Show a test.",
    "A shuttle leaves every 14 minutes starting at 07:08. A ferry leaves every 21 minutes starting at 07:15. When do they next depart together? Explain.",
    "En français, décris en trois phrases pourquoi la mer est salée, pour un enfant de huit ans.",
    "Write a JSON array of four records for a fictional museum. Give each object a distinct title, year and two tags. Output only JSON.",
)


def main():
    worker.require(worker.SHARED and worker.WINDOW == 8192 and worker.PACKED_DRAFT,
                   "Requires the shared 8K packed verifier")
    worker.TELEMETRY = True
    # Keep the diagnostic small enough to coexist with other desktop work.
    worker.CACHE_LIMIT = 1024 << 20
    records = []
    with worker.opened(True) as (complete, _):
        for i, text in enumerate(PROMPTS):
            prompt = render([dict(role="user", content=text)])
            reference = complete(prompt, 96, "serial")
            n = len(reference["tokens"])
            worker.require(len(reference["logits"]) == n and n > 1, "Missing reference")
            record = dict(case=i, ids=n)
            # Counterbalance the advantage of being second on a warm bank.
            for adaptive in ((True, False) if i % 2 else (False, True)):
                worker.AUTO_WIDTH = adaptive
                trial = complete(prompt, 96, "audit")
                for key in ("tokens", "text", "stop", "routes", "route_weights", "logits"):
                    worker.require(trial[key] == reference[key], f"Case {i} differs in {key}")
                s = trial["speculation"]
                worker.require(s["target_rows"] - s["rollback_rows"] == n - 1,
                               "Uncommitted verifier rows")
                record["adaptive" if adaptive else "fixed"] = dict(
                    rows=s["target_rows"], discarded=s["rollback_rows"], cycles=s["cycles"],
                    cuts=s.get("width_cuts", 0), misses=trial["prediction"]["missed_bytes"])
            records.append(record)
            print(record, flush=True)
    (worker.OUT / "width.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
