"""Compare PyTorch-MPS and compiled MLX with matched weights, batches, schedules and evaluation.

    python bench_frameworks.py --synthetic --iters 12 --windows 4
    python bench_frameworks.py --data data --recipe nanochat-muon --sampling shuffle
    python bench_frameworks.py --data data --backend pytorch --cpu
"""

from __future__ import annotations

import argparse
import json
import math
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
from model import GPT, GPTConfig

MIX = "chat=0.40,code=0.10,history=0.12,godot=0.08,rust=0.08,lean=0.08,docs=0.09,c=0.05"
RESULTS = Path(__file__).resolve().parent / "bench" / "RESULTS.md"


def parse_args(argv=None, *, backend="both"):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = ap.add_mutually_exclusive_group()
    data.add_argument("--data", default="data", help="prepared dataset directory")
    data.add_argument("--synthetic", action="store_true", help="temporary random tokens for timing only")
    ap.add_argument("--preset", choices=train.PRESETS, default="tiny")
    ap.add_argument("--recipe", choices=("baseline", "nanochat-muon"), default="baseline")
    ap.add_argument("--backend", choices=("both", "pytorch", "mlx"), default=backend)
    ap.add_argument("--cpu", action="store_true", help="explicit CPU smoke test, no GPU fallback")
    ap.add_argument("--iters", "--max-iters", dest="max_iters", type=int, default=1200)
    ap.add_argument("--timing-warmup", type=int, help="updates excluded from tokens/s (default up to 10)")
    ap.add_argument("--windows", type=int, default=120)
    ap.add_argument("--mix", default=MIX)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--min-lr", type=float)
    ap.add_argument("--warmup", type=int, help="learning-rate warmup updates")
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--sampling", choices=("random", "shuffle"))
    ap.add_argument("--json", help="optional result file")
    args = ap.parse_args(argv)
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


def synthetic_data(path: Path):
    """A reproducible, single-stream throughput fixture with the 16K vocabulary shape."""
    from tokenizers import Tokenizer, models

    vocab = 16384
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(vocab)})).save(str(path / "tokenizer.json"))
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        rng.integers(0, vocab, size=131072, dtype=np.uint16).tofile(path / f"{split}_code.bin")
    (path / "meta.json").write_text(json.dumps({"vocab_size": vocab, "groups": {"code": {}}}))


class TorchTrainer:
    def __init__(self, model, args):
        self.device = "cpu" if args.cpu else "mps"
        self.model = model.to(self.device)
        self.opt = optim.build(self.model, args.optimizer, args.lr, args.weight_decay, args.muon_lr)

    def step(self, x, y, scale):
        for group in self.opt.param_groups:
            group["lr"] = group["base_lr"] * scale
        _, loss = self.model(x.to(self.device), y.to(self.device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return loss.detach()

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()

    def torch_model(self):
        return self.model


def timed_train(trainer, batches, args):
    """Time the same updates on both backends, including host sampling and device transfers."""
    trainer.sync()
    start = mark = time.perf_counter()
    for it in range(args.max_iters):
        if it == args.timing_warmup and it:
            trainer.sync()
            mark = time.perf_counter()
        x, y = batches.get("train")
        loss = trainer.step(x, y, train.lr_at(it, args) / args.lr)
        if (it + 1) % 100 == 0:
            print(f"step {it + 1}/{args.max_iters}", file=sys.stderr, flush=True)
    trainer.sync()
    end = time.perf_counter()
    if not math.isfinite(loss.item()):
        raise RuntimeError("non-finite training loss")
    tokens = (args.max_iters - args.timing_warmup) * batches.batch_size * batches.block_size
    return {"tokens_per_s": tokens / (end - mark), "timed_tokens": tokens, "train_minutes": (end - start) / 60}


def run_worker(args):
    device = "cpu" if args.cpu else "mps"
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS unavailable. Use --cpu --backend pytorch for a CPU smoke test.")
    meta = json.loads((Path(args.data) / "meta.json").read_text())
    mix = train.parse_mix(args.mix, meta["groups"])
    L, H, D, T, B, _ = train.PRESETS[args.preset]
    batches = train.Batches(args.data, list(mix), mix, T, B, "cpu", seed=args.seed, sampling=args.sampling)
    torch.manual_seed(args.seed)
    initial = GPT(GPTConfig(vocab_size=meta["vocab_size"], block_size=T, n_layer=L, n_head=H, n_embd=D,
                            dropout=0.0, qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap))
    if args.backend == "mlx":
        from mlx_train import MLXTrainer
        trainer = MLXTrainer(initial, args)
    else:
        trainer = TorchTrainer(initial, args)
    result = timed_train(trainer, batches, args)
    # Use exactly the same evaluator on both final models, outside the training timer.
    model = trainer.torch_model().to(device).eval()
    metrics = ablate.evaluate_model(model, args.data, list(mix), args.windows, device)
    score = ablate.weighted(metrics, mix)
    if not math.isfinite(score):
        raise RuntimeError("non-finite evaluation score")
    return dict(result, framework=args.backend, device=trainer.device, preset=args.preset, recipe=args.recipe,
                seed=args.seed, iters=args.max_iters, timing_warmup=args.timing_warmup, params=model.num_params(),
                synthetic=args.synthetic, score=score, per_stream={g: metrics[f"fp32_{g}"] for g in mix})


def run_isolated(args, backend):
    """Use a fresh process per backend. Results come only from that process's successful stdout."""
    print(f"Running {backend}...", file=sys.stderr, flush=True)
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker"], check=True, text=True,
                          input=json.dumps(dict(vars(args), backend=backend)), stdout=subprocess.PIPE)
    return json.loads(proc.stdout)


def report(rows, args):
    lines = [f"## Framework benchmark ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"{args.preset}, {args.recipe}, seed {args.seed}, {args.sampling} sampling, {args.max_iters} updates, "
             f"{args.timing_warmup} excluded from throughput, {args.windows} validation windows per stream.", "",
             "| Framework | Device | Tokens/s | Relative | Train min | Bits/char |",
             "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        speed = r["tokens_per_s"] / rows[0]["tokens_per_s"]
        score = "synthetic" if args.synthetic else f"{r['score']:.4f}"
        lines.append(f"| {r['framework']} | {r['device']} | {r['tokens_per_s']:,.0f} | {speed:.2f}× | "
                     f"{r['train_minutes']:.2f} | {score} |")
    return "\n".join(lines) + "\n"


def main(argv=None, *, backend="both"):
    args = parse_args(argv, backend=backend)
    backends = ("pytorch", "mlx") if args.backend == "both" else (args.backend,)
    with tempfile.TemporaryDirectory() as tmp:
        if args.synthetic:
            synthetic_data(Path(tmp))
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
        Path(args.json).write_text(json.dumps(rows if len(rows) > 1 else rows[0], indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        row = run_worker(argparse.Namespace(**json.load(sys.stdin)))
        print(json.dumps(row, allow_nan=False))
    else:
        main()
