"""Attribute a single traced decode between completed target argmax launches."""
from collections import Counter
import json
import re
import sys

from audit import DEST, check, read_worker


def main(tag):
    path = (DEST.parent / tag).resolve()
    check(path.parent == DEST.parent, "wrong run")
    read_worker(path)
    row = json.loads((path / "answers.jsonl").read_text())
    check("dropped=" not in (path / "stderr.log").read_text(), "incomplete trace")
    kernels = []
    with (path / "kernels.log").open() as f:
        for line in f:
            start, end, stream, symbol = line.split()
            kernels.append((int(start), int(end), stream, symbol))
    kernels.sort()
    bounds = [i for i, k in enumerate(kernels) if "budget_argmaxILb1" in k[3]]
    check(len(bounds) == row["speculation"]["cycles"] > 1, "missing cycle boundaries")
    n = len(bounds) - 1
    previous = kernels[bounds[0]][1]
    counts, times, gaps = Counter(), Counter(), Counter()
    for start, end, _, symbol in kernels[bounds[0]+1:bounds[-1]+1]:
        match = re.match(r"_Z\d+(\w+?)(?:I|P|$)", symbol)
        name = match[1] if match else symbol[:30]
        if name == "ff_stage" and "ILi1ELb1E" in symbol:
            name += "_late"
        if "ggml_type" in symbol:
            name += "_" + symbol.split("ggml_type")[1].split("E")[0]
        # CUDA may remap graph launches onto many internal stream IDs.
        counts[name] += 1
        times[name] += end - start
        gaps[name] += max(0, start - previous)
        previous = max(end, previous)
    def ms(x):
        return round(x / n / 1e6, 5)
    data = dict(intervals=n, duration_ms=ms(previous-kernels[bounds[0]][1]),
                no_kernel_ms=ms(sum(gaps.values())), by_kernel=[
                    dict(name=k, calls=counts[k], kernel_ms=ms(times[k]), gap_before_ms=ms(gaps[k]))
                    for k in sorted(counts, key=lambda k: times[k]+gaps[k], reverse=True)])
    (DEST / "profile.json").write_text(json.dumps(data, indent=2)+"\n")
    print(data)


if __name__ == "__main__":
    main(sys.argv[1])
