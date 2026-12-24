"""Measure the FP32 inference-only softcap + per-token loss in ablate.evaluate_model.

Run each mode in a fresh process. See recipebook/METAL_EVAL.md for the protocol.
"""

import argparse
import json
import platform
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bench_frameworks import synthetic_data
from fixed_windows import fixed_windows
from model import GPT, GPTConfig
from run_state import atomic_save

CAP = 15.0
LIMIT = 1e-4


def softcap(logits):
    return CAP * torch.tanh(logits / CAP)


def reference(logits, targets):
    return F.cross_entropy(softcap(logits), targets, reduction="none")


def fixture():
    torch.manual_seed(17)
    cfg = GPTConfig(n_layer=4, n_head=4, n_embd=256, vocab_size=16384, block_size=128,
                    dropout=0, qk_norm=True, mlp="relu2", softcap=CAP)
    model = GPT(cfg).eval().to("mps")
    with tempfile.TemporaryDirectory() as temp:
        synthetic_data(Path(temp))
        batch = fixed_windows(temp, ["code"], 128, 16)["code"]
        x = torch.from_numpy(batch.x).to("mps")
        y = torch.from_numpy(batch.y).to("mps").flatten()
    return model, x, y


def profile_and_capture(path):
    from torch.profiler import ProfilerActivity, profile, record_function
    model, x, y = fixture()

    def measured(name, fn):
        with record_function("stage/" + name):
            result = fn()
            torch.mps.synchronize()
            return result

    def forward():
        h = measured("transformer", lambda: model.hidden(x)[:, 64:].flatten(0, 1))
        z = measured("norm", lambda: model.ln_f(h))
        raw = measured("projection", lambda: model.lm_head(z))
        capped = measured("softcap", lambda: CAP * torch.tanh(raw / CAP))
        return measured("loss", lambda: F.cross_entropy(capped, y, reduction="none"))

    for _ in range(8):
        forward()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(20):
            actual = forward()
    times = {}
    for event in prof.events():
        if event.name.startswith("stage/"):
            times.setdefault(event.name, []).append(event.cpu_time_total / 1000)
    raw = []
    hook = model.lm_head.register_forward_hook(lambda m, args, out: raw.append(out))
    try:
        h = model.hidden(x)[:, 64:].flatten(0, 1)
        expected = F.cross_entropy(model.head(h).float(), y, reduction="none")
    finally:
        hook.remove()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(reference(raw[0], y), expected, atol=0, rtol=0)
    atomic_save(path, {"logits": raw[0].cpu(), "targets": y.cpu(), "loss": expected.cpu()})
    return {"median_ms": {k: statistics.median(v) for k, v in times.items()}}


def cases():
    rng = torch.Generator().manual_seed(123)
    for name, b, length, width in [("batch1", 1, 64, 16384), ("odd", 16, 63, 1009),
                                   ("transposed", 1, 17, 259), ("offset", 1, 13, 31)]:
        rows = b * length
        if name == "transposed":
            x = torch.randn(width, rows, generator=rng).T
        elif name == "offset":
            x = torch.randn(rows, width * 2, generator=rng)[:, 1::2]
        else:
            x = torch.randn(rows, width, generator=rng)
        y = torch.randint(width, (rows * 2,), generator=rng)[1::2]
        yield name, x, y
    x = torch.randn(6, 257, generator=rng)
    x[0, 1], x[1, 2], x[2, 0] = float("nan"), float("inf"), -float("inf")
    x[3].fill_(float("inf"))
    x[4].fill_(-float("inf"))
    x[5, -1] = float("nan")
    yield "nonfinite", x, torch.tensor([1, 2, 0, 4, 1, 0])


def check(actual, expected):
    a, b = actual.cpu(), expected.cpu()
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError("output shape or dtype changed")
    if any(not torch.equal(test(a), test(b)) for test in (torch.isnan, torch.isposinf, torch.isneginf)):
        raise AssertionError("nonfinite propagation changed")
    finite = b.isfinite()
    if not finite.any():
        return {"abs": 0.0, "rel": 0.0}
    err = (a[finite].double() - b[finite]).abs()
    scale = b[finite].double().abs()
    rel = torch.where(scale == 0, torch.where(err == 0, 0., float("inf")), err / scale)
    result = {"abs": err.max().item(), "rel": rel.max().item()}
    if max(result.values()) > LIMIT:
        raise AssertionError(f"FP32 error exceeds {LIMIT}: {result}")
    return result


def benchmark(fn, inputs, warmup, count, peak):
    x, y = inputs["logits"].to("mps"), inputs["targets"].to("mps")
    for _ in range(warmup):
        out = fn(x, y)
    torch.mps.synchronize()
    errors = {}

    def record(name, actual, expected):
        try:
            errors[name] = check(actual, expected)
        except AssertionError as exc:
            errors[name] = {"reject": str(exc)}

    record("capture", out, inputs["loss"])
    elapsed = []
    for _ in range(count):
        start = time.perf_counter_ns()
        out = fn(x, y)
        torch.mps.synchronize()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    driver = torch.mps.driver_allocated_memory()
    record("last", out, inputs["loss"])
    for name, a, t in cases():
        a, t = a.to("mps"), t.to("mps")
        record(name, fn(a, t), reference(a, t))
    ms = statistics.median(elapsed)
    useful_bytes = sum(t.numel() * t.element_size() for t in (x, y, out))
    gbps = useful_bytes / (ms * 1e6)
    return dict(shape=list(x.shape), warmup=warmup, samples=count, median_ms=ms,
                p99_ms=float(np.percentile(elapsed, 99)), process_peak_rss_bytes=rss,
                driver_bytes_after=driver, useful_gbps=gbps, theoretical_gbps=peak,
                fraction_of_peak=gbps / peak if peak else None, errors=errors, times_ms=elapsed)


def paired(warmup, count):
    """Include the transformer and projection. Alternate AB/BA to reduce order bias."""
    from metal_eval import capped_loss
    model, x, y = fixture()
    compiled_cap = torch.compile(softcap, fullgraph=True, dynamic=False)

    def run(mode):
        h = model.hidden(x)[:, 64:].flatten(0, 1)
        raw = model.raw_logits(h)
        if mode == "metal":
            return capped_loss(raw, y)
        return F.cross_entropy(compiled_cap(raw), y, reduction="none")

    expected = F.cross_entropy(model.head(model.hidden(x)[:, 64:].flatten(0, 1)), y, reduction="none")
    times = {"compiled-cap": [], "metal": []}
    for name in times:
        for _ in range(warmup):
            out = run(name)
        check(out, expected)
    torch.mps.synchronize()
    for i in range(count):
        for name in (times if i % 2 == 0 else reversed(times)):
            start = time.perf_counter_ns()
            out = run(name)
            torch.mps.synchronize()
            times[name].append((time.perf_counter_ns() - start) / 1e6)
    medians = {k: statistics.median(v) for k, v in times.items()}
    return dict(median_ms=medians, p99_ms={k: float(np.percentile(v, 99)) for k, v in times.items()},
                speedup=medians["compiled-cap"] / medians["metal"], warmup=warmup, samples=count, times_ms=times)


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("capture", "eager", "compiled", "compiled-cap", "metal", "paired"))
    ap.add_argument("--fixture", type=Path, default=Path("bench/eval-head.pt"))
    ap.add_argument("--report", type=Path)
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--peak-gbps", type=float)
    args = ap.parse_args()
    if not torch.backends.mps.is_available():
        ap.error("This benchmark requires Metal")
    if min(args.warmup, args.samples) < 1 or (args.peak_gbps is not None and not args.peak_gbps > 0):
        ap.error("warmup, samples and bandwidth must be positive")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    result = dict(chip=chip, torch=str(torch.__version__), os=platform.mac_ver()[0], mode=args.mode)
    if args.mode == "capture":
        if args.fixture.exists():
            ap.error("use a new --fixture path")
        args.fixture.parent.mkdir(parents=True, exist_ok=True)
        result.update(profile_and_capture(args.fixture))
    elif args.mode == "paired":
        result.update(paired(args.warmup, args.samples))
    else:
        data = torch.load(args.fixture, weights_only=True, map_location="cpu")
        fn = reference
        if args.mode == "compiled":
            fn = torch.compile(reference, fullgraph=True, dynamic=False)
        elif args.mode == "metal":
            from metal_eval import capped_loss as fn
        elif args.mode == "compiled-cap":
            cap = torch.compile(softcap, fullgraph=True, dynamic=False)
            def fn(x, y):
                return F.cross_entropy(cap(x), y, reduction="none")
        result.update(benchmark(fn, data, args.warmup, args.samples, args.peak_gbps))
        result["passed"] = all("reject" not in error for error in result["errors"].values())
    if args.report:
        args.report.parent.mkdir(exist_ok=True, parents=True)
        atomic_save(args.report, result)
    print(json.dumps({k: v for k, v in result.items() if k != "times_ms"}, indent=2))
    if not result.get("passed", True):
        raise SystemExit("Rejected by the FP32 parity gate")


if __name__ == "__main__":
    main()
