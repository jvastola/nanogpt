"""Size and calibrate a PyTorch run on Apple Silicon without training on personal data.

    python studio.py --plan --memory-gib 80
    python studio.py --data data-v3 --repeat 3 --muon-batches 1,4
    python studio.py --data data-v3 --pilot --plan --preset medium --rows 16

Candidates share the same model, tokens/update and seed. Run each in its own
process and recommend the fastest median that fits the working-set budget.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import torch

import bench_frameworks as bench
import run_state
import train

GIB = 2**30
PILOT_STEPS = 256


def sizes(spec):
    values = sorted(set(int(s) for s in spec.split(",")))
    if values[0] <= 0:
        raise argparse.ArgumentTypeError("sizes must be positive")
    return values


def estimate(preset, vocab, batch, chunk):
    """FP32 planning estimate for dense, tied GPT. This is not an allocator limit."""
    layers, heads, width, context, _, _ = train.PRESETS[preset]
    params = vocab * width + layers * (12 * width**2 + 2 * width) + width
    tokens = batch * context
    head_rows = min(tokens, chunk or tokens)
    # Allow for gradients, optimizer state, saved activations, dense attention
    # intermediates, the soft-capped vocabulary head and allocator scratch.
    working = (params * 24 + 4 * tokens * layers * (24 * width + 2 * heads * context)
               + 4 * head_rows * vocab * 5 + GIB)
    return {"params": params, "working_bytes": working, "checkpoint_bytes": params * 12}


def plan(args, vocab):
    budget = args.memory_gib * GIB
    if args.device == "mps" and not args.plan:
        if not torch.backends.mps.is_available():
            raise SystemExit("Metal unavailable. Use --plan for sizing, or --device cpu for a small smoke test.")
        if hasattr(torch.mps, "recommended_max_memory"):
            budget = min(budget, 0.8 * torch.mps.recommended_max_memory())
    candidates = []
    for batch in args.batches:
        if args.rows % batch:
            raise SystemExit("every batch size must divide --rows (the effective batch)")
        estimate_row = estimate(args.preset, vocab, batch, args.head_chunk_size)
        for muon in args.muon_batches:
            candidates.append(dict(estimate_row, batch_size=batch, grad_accum=args.rows // batch,
                                   muon_batch_size=muon, fits=estimate_row["working_bytes"] <= budget))
    parent = Path(args.out).resolve()
    while not parent.exists():
        parent = parent.parent
    # Allow one extra file for atomic replacement. The pilot also keeps best-clean.pt.
    slots = 4 if args.pilot else 3
    steps = PILOT_STEPS if args.pilot else train.PRESETS[args.preset][-1]
    per_step = args.rows * train.PRESETS[args.preset][3]
    return dict(preset=args.preset, vocab_size=vocab, budget_bytes=int(budget),
                tokens_per_update=per_step, candidates=candidates, pilot=args.pilot,
                training_updates=steps, training_tokens=steps * per_step, training_mix=args.mix,
                free_disk_bytes=shutil.disk_usage(parent).free, disk_budget_bytes=slots * candidates[0]["checkpoint_bytes"])


def flags(args, row):
    return ["--preset", args.preset, "--device", args.device, "--recipe", "nanochat-muon",
            "--sampling", "shuffle", "--batch-size", str(row["batch_size"]), "--grad-accum", str(row["grad_accum"]),
            "--muon-batch-size", str(row["muon_batch_size"]), "--head-chunk-size", str(args.head_chunk_size)]


def calibrate(args, report, tmp):
    bench.synthetic_data(tmp, vocab=report["vocab_size"])
    rows = [r for r in report["candidates"] if r["fits"]]
    for r in rows:
        r["runs"] = []
    for trial in range(args.repeat):
        for row in (rows[::-1] if trial % 2 else rows):
            if "error" in row:
                continue
            opts = bench.parse_args(flags(args, row) + ["--synthetic", "--backend", "pytorch", "--iters",
                                    str(args.iters), "--windows", "2", "--timing-warmup", str(args.warmup),
                                    "--eval-batch-size", str(row["batch_size"])])
            opts.data = str(tmp)
            try:
                result = bench.run_isolated(opts, "pytorch")
            except subprocess.CalledProcessError as exc:
                row["error"] = f"worker exited {exc.returncode}"
                continue
            if not math.isfinite(result["tokens_per_s"]) or result["tokens_per_s"] <= 0:
                row["error"] = "invalid throughput"
                continue
            row["runs"].append(result)
            if result.get("driver_allocated_bytes", 0) > report["budget_bytes"]:
                row["error"] = "Metal driver allocation exceeded budget"
                continue
            print(f"  batch {row['batch_size']} × {row['grad_accum']}, Muon {row['muon_batch_size']}: "
                  f"{result['tokens_per_s']:,.0f} tokens/s", flush=True)
    completed = [r for r in rows if "error" not in r and len(r["runs"]) == args.repeat]
    for row in completed:
        row["median_tokens_per_s"] = statistics.median(r["tokens_per_s"] for r in row["runs"])
    if completed:
        best = max(completed, key=lambda r: r["median_tokens_per_s"])
        report["seconds_at_synthetic_rate"] = report["training_tokens"] / best["median_tokens_per_s"]
        command = ["uv", "run", "--no-default-groups", "python", "train.py", *flags(args, best),
                   "--data", str(args.data or "data"), "--out", args.out,
                   "--save-every", "128" if args.pilot else "500"]
        if args.mix:
            command.extend(["--strict-mix", "--mix", args.mix])
        if args.pilot:
            command.extend(["--max-iters", str(PILOT_STEPS), "--warmup", "25", "--eval-every", "128",
                            "--eval-iters", "2", "--fixed-windows", "64", "--eval-mix", args.mix])
        report["command"] = shlex.join(command)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", action="store_true", help="estimate only, without starting Metal workers")
    ap.add_argument("--pilot", action="store_true", help="suggest a 256-update trial on a specified dataset")
    ap.add_argument("--preset", choices=train.PRESETS, default="studio")
    ap.add_argument("--device", choices=("mps", "cpu"), default="mps")
    ap.add_argument("--data", type=Path, help="use only meta.json to match vocabulary and check streams")
    ap.add_argument("--mix", help="stream weights for the suggested command")
    ap.add_argument("--out", default="out-studio", help="destination for the suggested training command")
    ap.add_argument("--report", type=Path, default=Path("bench/studio.json"))
    ap.add_argument("--memory-gib", type=float, default=80, help="working-set planning budget, additionally capped on Metal")
    ap.add_argument("--batches", type=sizes, default="4,8,16")
    ap.add_argument("--rows", type=int, help="effective batch, defaults to largest candidate")
    ap.add_argument("--muon-batches", type=sizes, default="1,4")
    ap.add_argument("--head-chunk-size", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2, help="exclude this many updates from timing")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args(argv)
    if args.rows is None:
        args.rows = max(args.batches)
    if not (0 <= args.warmup < args.iters and args.rows > 0 and 0 < args.memory_gib < math.inf and
            args.repeat > 0 and args.head_chunk_size >= 0):
        ap.error("need positive rows, memory, repetitions and timed iterations, and nonnegative chunk size")
    vocab = 16384
    if args.data:
        meta = json.loads((args.data / "meta.json").read_text())
        vocab = meta["vocab_size"]
        groups = meta.get("groups") or {"chat": {}}
        if not args.mix and {kv.split("=")[0] for kv in bench.MIX.split(",")} <= groups.keys():
            args.mix = bench.MIX
        train.parse_mix(args.mix, groups, strict=bool(args.mix))
    if args.pilot:
        if not args.data or not args.mix:
            ap.error("--pilot needs --data and an explicit --mix unless all eight control streams are present")
        if not args.plan and (args.report.exists() or Path(args.out).exists()):
            ap.error("choose fresh --report and --out paths for a new pilot")
    report = plan(args, vocab)
    print(f"{args.preset}, {report['candidates'][0]['params']:,} parameters, {report['tokens_per_update']:,} "
          f"tokens/update. Planning budget {report['budget_bytes']/GIB:.1f} GiB.")
    print(f"Proposed training budget {report['training_updates']:,} updates, {report['training_tokens']:,} tokens.")
    print(f"Checkpoints including replacement space ≈ {report['disk_budget_bytes']/GIB:.1f} GiB. "
          f"Output volume has {report['free_disk_bytes']/GIB:.1f} GiB free.")
    for r in report["candidates"]:
        print(f"batch {r['batch_size']} × {r['grad_accum']}, Muon {r['muon_batch_size']}, "
              f"estimated {r['working_bytes']/GIB:.1f} GiB" + ("" if r["fits"] else " (skip)"))
    if args.plan:
        return
    if report["free_disk_bytes"] < report["disk_budget_bytes"]:
        raise SystemExit("insufficient room for checkpoints at --out")
    with tempfile.TemporaryDirectory() as tmp:
        calibrate(args, report, Path(tmp))
    args.report.parent.mkdir(exist_ok=True, parents=True)
    run_state.atomic_save(args.report, report)
    if "command" not in report:
        raise SystemExit(f"No successful candidates. Try smaller batches or a smaller model. See {args.report}")
    print(f"At the best synthetic rate, training updates alone would take "
          f"{report['seconds_at_synthetic_rate']/60:.1f} min. Measure a real run including evaluation and saves.")
    print(f"Saved {args.report}. Suggested training command (not run):\n{report['command']}")


if __name__ == "__main__":
    main()
