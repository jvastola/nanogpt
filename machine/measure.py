"""Compare the same compiled fold program under three optimization settings."""

from itertools import permutations
from pathlib import Path
import json
import statistics
import subprocess
import time


def main():
    root = Path(__file__).parent
    data = (root / "examples/fold.jsonl").read_bytes() * 2000
    events = len(data.splitlines())
    binaries = [root / "dist" / f"fold-{opt}" for opt in ("s", "z", "3")]
    # Warm up and check every JSON record before timing, including cache counters.
    reference = None
    for path in binaries:
        output = subprocess.check_output([path], input=data)
        if len(output.splitlines()) != events + 1 or (reference is not None and output != reference):
            raise SystemExit(f"Different output from {path}")
        reference = output
    samples = {path: [] for path in binaries}
    for order in list(permutations(binaries)) * 3:
        for path in order:
            start = time.perf_counter_ns()
            subprocess.run([path], input=data, stdout=subprocess.DEVNULL, check=True)
            samples[path].append((time.perf_counter_ns() - start) / 1e6)
    for path, ms in samples.items():
        size = json.loads(subprocess.check_output([path, "--size"]))
        print(json.dumps(dict(build=path.name, events=events, median_ms=statistics.median(ms),
                              events_per_second=round(events * 1000 / statistics.median(ms)),
                              samples_ms=ms, **size)))


if __name__ == "__main__":
    main()
