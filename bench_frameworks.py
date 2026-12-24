"""Compare PyTorch and compiled MLX with matched weights, batches, schedules and evaluation.

    python bench_frameworks.py --synthetic --iters 12 --windows 4
    python bench_frameworks.py --data data --recipe nanochat-muon --sampling shuffle
    python bench_frameworks.py --synthetic --device mps --preset small --batch-size 64 --iters 20
    python bench_frameworks.py --synthetic --device cuda --backend pytorch --precision bf16 --compile
    python bench_frameworks.py --data data --backend pytorch --cpu
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

import ablate
import optim
import train
from compute_runtime import autocast, synchronize, validate_precision
from model import GPT, GPTConfig

MIX = "chat=0.40,code=0.10,history=0.12,godot=0.08,rust=0.08,lean=0.08,docs=0.09,c=0.05"
RESULTS = Path(__file__).resolve().parent / "bench" / "RESULTS.md"


def parse_args(argv=None, *, backend="both"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = ap.add_mutually_exclusive_group()
    data.add_argument("--data", default="data", help="prepared dataset directory")
    data.add_argument("--synthetic", action="store_true", help="temporary random tokens for timing only")
    ap.add_argument("--preset", choices=train.PRESETS, default="tiny")
    for name in ("n-layer", "n-head", "n-embd", "block-size", "batch-size"):
        ap.add_argument(f"--{name}", type=int, help=f"override preset {name}")
    ap.add_argument("--recipe", choices=("baseline", "nanochat-muon"), default="baseline")
    ap.add_argument("--backend", choices=("both", "pytorch", "mlx"), default=backend)
    device = ap.add_mutually_exclusive_group()
    device.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto",
                        help="auto uses MPS for MLX comparisons and the training default for PyTorch alone")
    device.add_argument("--cpu", dest="device", action="store_const", const="cpu", help="alias for --device cpu")
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                    help="BF16 autocast for PyTorch training only, evaluation stays FP32")
    ap.add_argument("--compile", action="store_true", help="use torch.compile on the PyTorch model")
    ap.add_argument("--muon-batch-size", type=int, default=1,
                    help="group equal-shape Muon updates in PyTorch (1 disables batching)")
    ap.add_argument("--iters", "--max-iters", dest="max_iters", type=int, default=1200)
    ap.add_argument("--grad-accum", type=int, default=1, help="PyTorch microbatches per optimizer update")
    ap.add_argument("--timing-warmup", type=int, help="updates excluded from tokens/s (default up to 10)")
    ap.add_argument("--profile-stages", action="store_true",
                    help="synchronize timed update stages for diagnostics (changes throughput)")
    ap.add_argument("--windows", type=int, default=120)
    ap.add_argument("--eval-batch-size", type=int, default=16, help="validation windows per batch")
    ap.add_argument("--head-chunk-size", type=int, default=0,
                    help="limit projected tokens at once for PyTorch training and common evaluation")
    ap.add_argument("--mix", default=MIX)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--min-lr", type=float)
    ap.add_argument("--warmup", type=int, help="learning-rate warmup updates")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--sampling", choices=("random", "shuffle"))
    ap.add_argument("--json", help="optional result file")
    args = ap.parse_args(argv)
    if args.device == "auto":
        args.device = train.pick_device(None) if args.backend == "pytorch" else "mps"
    args.cpu = args.device == "cpu"
    if args.grad_accum < 1 or (args.grad_accum != 1 and args.backend != "pytorch"):
        ap.error("gradient accumulation requires --backend pytorch and a positive count")
    if args.backend != "pytorch" and (args.device == "cuda" or args.precision != "fp32"):
        ap.error("CUDA and BF16 require --backend pytorch")
    if args.backend == "mlx" and (args.compile or args.muon_batch_size != 1):
        ap.error("--compile and --muon-batch-size control the PyTorch worker only")
    if args.muon_batch_size < 1 or (args.muon_batch_size != 1 and args.recipe != "nanochat-muon"):
        ap.error("--muon-batch-size must be positive and batching requires --recipe nanochat-muon")
    for field, default in zip(("n_layer", "n_head", "n_embd", "block_size", "batch_size"), train.PRESETS[args.preset]):
        if getattr(args, field) is None:
            setattr(args, field, default)
        elif getattr(args, field) <= 0:
            ap.error(f"--{field.replace('_', '-')} must be positive")
    if args.n_embd % (2 * args.n_head):
        ap.error("rotary attention requires an even number of embedding channels per head")
    if args.eval_batch_size < 1 or args.head_chunk_size < 0:
        ap.error("--eval-batch-size must be positive and --head-chunk-size must be nonnegative")
    defaults = dict(lr=1e-3, min_lr=1e-4, warmup=100, sampling="random", optimizer="adamw",
                    muon_lr=0.02, schedule="cosine", qk_norm=False, mlp="gelu", softcap=0.0)
    if args.recipe == "nanochat-muon":
        defaults.update(train.MUON_RECIPE)
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if args.timing_warmup is None:
        args.timing_warmup = min(10, args.max_iters - 1)
    if not 0 <= args.timing_warmup < args.max_iters or args.windows < 1:
        ap.error("need at least one timed update and one evaluation window")
    if args.warmup < 0 or args.lr <= 0 or args.min_lr < 0:
        ap.error("invalid learning rate or warmup")
    return args


def synthetic_data(path: Path, tokens: int = 131072, vocab: int = 16384):
    """A reproducible, single-stream throughput fixture with the 16K vocabulary shape."""
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)})).save(str(path / "tokenizer.json"))
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        rng.integers(0, vocab, size=tokens, dtype=np.uint16).tofile(path / f"{split}_code.bin")
    (path / "meta.json").write_text(json.dumps({"vocab_size": vocab, "groups": {"code": {}}}))


class TorchTrainer:
    def __init__(self, model, args):
        self.device = args.device
        self.precision = args.precision
        self.model = model.to(self.device)
        self.opt = optim.build(self.model, args.optimizer, args.lr, args.weight_decay, args.muon_lr,
                               muon_batch_size=args.muon_batch_size)
        self.head_chunk_size = args.head_chunk_size
        self.loss_fn = torch.compile(self.model.loss_only) if args.compile else self.model.loss_only

    def step(self, x, y, scale, profile=None, *, accumulate=1, update=True):
        x, y = x.to(self.device), y.to(self.device)
        if profile:
            profile("transfer")
        for group in self.opt.param_groups:
            group["lr"] = group["base_lr"] * scale
        with autocast(self.device, self.precision):
            loss = self.loss_fn(x, y, head_chunk_size=self.head_chunk_size)
        if profile:
            profile("forward")
        (loss / accumulate).backward()
        if profile:
            profile("backward")
        if not update:
            return loss.detach()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        if profile:
            profile("optimizer")
        return loss.detach()

    def sync(self):
        synchronize(self.device)

    def torch_model(self):
        return self.model

    def memory_stats(self):
        if self.device == "cuda":
            return {"peak_device_bytes": torch.cuda.max_memory_allocated()}
        if self.device == "mps":
            # These are synchronized snapshots. MPS has no CUDA-style high-water counter.
            out = {"driver_allocated_bytes": torch.mps.driver_allocated_memory(),
                   "current_device_bytes": torch.mps.current_allocated_memory()}
            if hasattr(torch.mps, "recommended_max_memory"):
                out["recommended_max_bytes"] = torch.mps.recommended_max_memory()
            return out
        return {}


def peak_rss_bytes():
    """Worker process high-water mark. Reporting units differ on Darwin and Linux."""
    if sys.platform not in {"darwin", "linux"}:
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def runtime_info(args):
    runtime, hardware = args.device, platform.machine()
    if args.device == "cuda":
        runtime = "rocm" if torch.version.hip else "cuda"
        hardware = torch.cuda.get_device_name()
    elif args.device == "mps":
        runtime = "metal" if args.backend == "mlx" else "mps"
        if hasattr(torch.backends.mps, "get_name"):
            hardware = torch.backends.mps.get_name()
    info = {"runtime": runtime, "hardware": hardware, "torch_version": torch.__version__}
    if args.backend == "mlx":
        from importlib.metadata import version
        info["mlx_version"] = version("mlx")
    if args.device == "cuda":
        info["runtime_version"] = torch.version.hip or torch.version.cuda
    return info


def timed_train(trainer, batches, args):
    """Time the same updates on both backends, including host sampling and device transfers."""
    stages = {}

    def profile(name):
        nonlocal last
        if name != "sampling":
            trainer.sync()
        now = time.perf_counter()
        stages[name] = stages.get(name, 0.0) + (now - last)
        last = now

    trainer.sync()
    start = mark = time.perf_counter()
    for it in range(args.max_iters):
        if it == args.timing_warmup and it:
            trainer.sync()
            mark = time.perf_counter()
        scale = train.lr_at(it, args) / args.lr
        timed_profile = args.profile_stages and it >= args.timing_warmup
        for micro in range(args.grad_accum):
            if timed_profile:
                last = time.perf_counter()
            x, y = batches.get("train")
            kwargs = {}
            if timed_profile:
                profile("sampling")
                kwargs["profile"] = profile
            if args.grad_accum > 1:
                kwargs.update(accumulate=args.grad_accum, update=micro + 1 == args.grad_accum)
            loss = trainer.step(x, y, scale, **kwargs)
        if (it + 1) % 100 == 0:
            print(f"step {it + 1}/{args.max_iters}", file=sys.stderr, flush=True)
    trainer.sync()
    end = time.perf_counter()
    last_loss = loss.item()
    if not math.isfinite(last_loss):
        raise RuntimeError("non-finite training loss")
    tokens = (args.max_iters - args.timing_warmup) * batches.batch_size * batches.block_size * args.grad_accum
    return {"tokens_per_s": tokens / (end - mark), "timed_tokens": tokens, "train_minutes": (end - start) / 60,
            "warmup_seconds": mark - start, "train_seconds": end - start, "timed_seconds": end - mark,
            "last_loss": last_loss, "stage_seconds": stages}


def run_worker(args):
    start = time.perf_counter()
    device = args.device
    try:
        validate_precision(device, args.precision)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    mix = train.parse_mix(args.mix, meta["groups"])
    batches = train.Batches(args.data, list(mix), mix, args.block_size, args.batch_size, "cpu",
                            seed=args.seed, sampling=args.sampling)
    torch.manual_seed(args.seed)
    initial = GPT(GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
                            n_head=args.n_head, n_embd=args.n_embd,
                            dropout=0.0, qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap))
    if args.backend == "mlx":
        from mlx_train import MLXTrainer
        trainer = MLXTrainer(initial, args)
    else:
        trainer = TorchTrainer(initial, args)
    trainer.sync()
    setup_seconds = time.perf_counter() - start
    result = timed_train(trainer, batches, args)
    result.update(peak_rss_bytes=peak_rss_bytes(), peak_device_bytes=None)
    result.update(trainer.memory_stats())
    # Use exactly the same evaluator on both final models, outside the training timer.
    eval_start = time.perf_counter()
    model = trainer.torch_model().to(device).eval()
    metrics = ablate.evaluate_model(model, args.data, list(mix), args.windows, device,
                                    batch_size=args.eval_batch_size, head_chunk_size=args.head_chunk_size)
    synchronize(device)
    end = time.perf_counter()
    score = ablate.weighted(metrics, mix)
    if not math.isfinite(score):
        raise RuntimeError("non-finite evaluation score")
    result.update(runtime_info(args))
    return dict(result, framework=args.backend, device=trainer.device, preset=args.preset, recipe=args.recipe,
                setup_seconds=setup_seconds, eval_seconds=end - eval_start, total_seconds=end - start,
                precision=args.precision, compiled=args.compile or args.backend == "mlx",
                n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd, vocab_size=model.cfg.vocab_size,
                batch_size=args.batch_size, block_size=args.block_size, grad_accum=args.grad_accum,
                mix=mix, sampling=args.sampling,
                muon_batch_size=args.muon_batch_size if args.backend == "pytorch" else 1,
                head_chunk_size=args.head_chunk_size if args.backend == "pytorch" else 0,
                eval_head_chunk_size=args.head_chunk_size, eval_batch_size=args.eval_batch_size,
                lr=args.lr, min_lr=args.min_lr, warmup=args.warmup, weight_decay=args.weight_decay,
                windows=args.windows, profile_stages=args.profile_stages,
                seed=args.seed, iters=args.max_iters, timing_warmup=args.timing_warmup, params=model.num_params(),
                synthetic=args.synthetic, score=score, per_stream={g: metrics[f"fp32_{g}"] for g in mix})


def run_isolated(args, backend):
    """Use a fresh process per backend. Results come only from that process's successful stdout."""
    print(f"Running {backend}...", file=sys.stderr, flush=True)
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"], check=True, text=True,
                          input=json.dumps(dict(vars(args), backend=backend)), stdout=subprocess.PIPE)
    return json.loads(proc.stdout)


def report(rows, args):
    def gib(n):
        return f"{n / 2**30:.2f}" if n is not None else "—"

    lines = [f"## Framework benchmark ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"{args.preset}, {args.recipe}, seed {args.seed}, {args.sampling} sampling, {args.max_iters} updates, "
             f"{args.timing_warmup} excluded from throughput, {args.windows} validation windows per stream.", "",
             f"Depth {args.n_layer}, heads {args.n_head}, width {args.n_embd}, "
             f"{args.grad_accum} × {args.batch_size} × {args.block_size} tokens per update on {rows[0]['hardware']}. "
             f"PyTorch head chunk size {args.head_chunk_size or 'unlimited'}, eval batch size {args.eval_batch_size}.", "",
             "| Framework | Runtime | Precision | Compiled | Muon batch | Tokens/s | Relative | Train min | Eval s | Peak RSS GiB | Device peak GiB | Bits/char |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        speed = r["tokens_per_s"] / rows[0]["tokens_per_s"]
        score = "synthetic" if args.synthetic else f"{r['score']:.4f}"
        muon = r["muon_batch_size"] if args.optimizer == "muon" else "—"
        lines.append(f"| {r['framework']} | {r['runtime']} | {r['precision']} | {r['compiled']} | {muon} | "
                     f"{r['tokens_per_s']:,.0f} | {speed:.2f}× | {r['train_minutes']:.2f} | {r['eval_seconds']:.2f} | "
                     f"{gib(r['peak_rss_bytes'])} | {gib(r['peak_device_bytes'])} | {score} |")
    if args.profile_stages:
        lines.extend(["", "Synchronized stage times per timed update. Profiling changes throughput.", ""])
        for r in rows:
            timings = [f"{key} {seconds * 1000 / (args.max_iters - args.timing_warmup):.2f} ms"
                       for key, seconds in r["stage_seconds"].items()]
            lines.append(f"- {r['framework']} — {', '.join(timings)}")
    return "\n".join(lines) + "\n"


def main(argv=None, *, backend="both"):
    args = parse_args(argv, backend=backend)
    backends = ("pytorch", "mlx") if args.backend == "both" else (args.backend,)
    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            synthetic_data(Path(tmp), max(131072, args.block_size * max(args.batch_size, args.windows) + 1))
            args.data = tmp
        elif not (Path(args.data) / "meta.json").is_file():
            raise SystemExit("No prepared dataset found. Pass --data DIR or --synthetic.")
        rows = [run_isolated(args, name) for name in backends]
    text = report(rows, args)
    print(text)
    if len(rows) == 2:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        with RESULTS.open("a") as f:
            f.write(text + "\n")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rows if len(rows) > 1 else rows[0], indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        row = run_worker(argparse.Namespace(**json.load(sys.stdin)))
        print(json.dumps(row, allow_nan=False))
    else:
        main()
