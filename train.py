"""Train the tiny GPT on data/ (from prepare.py). Runs on Apple Silicon via MPS.

    uv run python train.py                      # default "small" preset
    uv run python train.py --preset tiny        # ~5 min smoke run
    uv run python train.py --resume             # continue from out/ckpt.pt
    uv run python train.py --extend-context-from out/ckpt.pt --block-size 512 --out out-512
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from compute_runtime import autocast, synchronize, validate_precision
import run_state

PRESETS = {
    # name: (n_layer, n_head, n_embd, block_size, batch_size, max_iters)
    "tiny": (4, 4, 256, 128, 32, 1500),
    "small": (6, 6, 384, 256, 32, 3000),
    "medium": (8, 8, 512, 512, 16, 6000),
    "studio": (12, 12, 768, 1024, 8, 10000),
}

MUON_RECIPE = {
    "dropout": 0.0, "lr": 2e-3, "min_lr": 2e-4, "warmup": 100,
    "optimizer": "muon", "muon_lr": 0.02, "schedule": "wsd", "warmdown": 0.65,
    "qk_norm": True, "mlp": "relu2", "softcap": 15.0,
}


def pick_device(requested: str | None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_mix(spec: str | None, groups: dict, *, strict=False) -> dict[str, float]:
    """"chat=0.7,code=0.3" -> normalized weights over the streams that exist."""
    if spec:
        w = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}
    else:
        w = {"chat": 0.7, "code": 0.3}
    if any(not math.isfinite(v) or v < 0 for v in w.values()):
        raise SystemExit("mix weights must be finite and nonnegative")
    missing = [k for k, v in w.items() if v and k not in groups]
    if strict and missing:
        raise SystemExit(f"missing requested streams: {missing}")
    w = {k: v for k, v in w.items() if k in groups and v > 0}
    if not w:
        raise SystemExit(f"--mix matches none of the streams in data: {list(groups)}")
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


class Batches:
    """Random windows from one or more token streams; each batch row picks a stream by mix weight."""

    def __init__(self, data_dir: str, groups: list[str], mix: dict[str, float], block_size: int, batch_size: int,
                 device: str, train_cap: int = 0, doc_aligned: bool = False, eot: int = 0,
                 role_weights: dict | None = None, tok=None, seed: int = 1337, sampling: str = "random",
                 agent_windows: bool = False, chat_aligned: bool = False, observation_weight: float = 1.0):
        """train_cap: use only the first N tokens of each train stream (simulates a small, many-epoch dataset).
        doc_aligned: training windows start right after an <|endoftext|> (a document start)."""
        def mm(split, g):
            legacy = os.path.join(data_dir, f"{split}.bin")  # single-stream layout from older prepare.py
            path = os.path.join(data_dir, f"{split}_{g}.bin")
            return np.memmap(path if os.path.exists(path) else legacy, dtype=np.uint16, mode="r")

        self.data = {(s, g): mm(s, g) for s in ("train", "val") for g in groups}
        if train_cap:
            for g in groups:
                self.data[("train", g)] = self.data[("train", g)][:train_cap]
        for key, ids in self.data.items():
            if len(ids) <= block_size:
                raise ValueError(f"{key} needs at least {block_size + 1} tokens, found {len(ids)}")
        self.seed = seed
        self.rng = {s: np.random.default_rng(seed + (0 if s == "train" else 1)) for s in ("train", "val")}
        self.sampling = sampling
        self.cursors, self.orders, self.order_rng = {}, {}, {}
        self.draws = {g: 0 for g in groups}
        self.agent_windows = agent_windows
        self.chat_plan = None
        self.chat_labels = None
        self.observation_weight = observation_weight
        if chat_aligned or observation_weight != 1.0:
            import chat_roles
            from chat_sampling import ChatPlan
            from tokenizers import Tokenizer

            if sampling != "shuffle" or doc_aligned or agent_windows or role_weights or "chat" not in groups:
                raise ValueError("chat sampling needs --sampling shuffle, chat and no other alignment or role overrides")
            if not 0 <= observation_weight <= 1:
                raise ValueError("observation weight must be between 0 and 1")
            tokenizer = tok or Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
            ids = self.data["train", "chat"]
            self.chat_labels = chat_roles.classify(ids, tokenizer)
            if chat_aligned:
                self.chat_plan = ChatPlan(ids, tokenizer, block_size, seed, self.chat_labels)
        self.starts = {}
        if doc_aligned or agent_windows:
            from tokenizers import Tokenizer
            import prepare as P
            tokenizer = tok if tok is not None else Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
            for g in groups:
                d = self.data[("train", g)]
                if doc_aligned:
                    pos = np.flatnonzero(np.asarray(d) == eot) + 1
                    self.starts[g] = pos[pos < len(d) - block_size]
                elif g == "chat":
                    roles = P.role_ids(np.asarray(d), tokenizer)
                    pos = np.flatnonzero(np.isin(roles, (2, 3)))
                    self.starts[g] = np.clip(pos - block_size // 2, 0, len(d) - block_size - 1)
        self.mix = mix
        self.block_size, self.batch_size, self.device = block_size, batch_size, device
        self.weights = {}  # per-token loss weights by role (train only), see prepare.role_ids
        if role_weights:
            import prepare as P

            lut = np.array([role_weights.get(r, 1.0) for r in P.ROLE_NAMES], dtype=np.float32)
            for g in groups:
                self.weights[g] = lut[P.role_ids(np.asarray(self.data[("train", g)]), tok)]

    def for_evaluation(self):
        """Share read-only data, use repeatable random probes without consuming a shuffled block."""
        sampler = copy.copy(self)
        sampler.rng = {"train": np.random.default_rng(self.seed + 2), "val": np.random.default_rng(self.seed + 1)}
        sampler.sampling = "random"
        sampler.chat_plan = sampler.chat_labels = None
        sampler.observation_weight = 1.0
        sampler.draws = self.draws.copy()
        return sampler

    def state_dict(self):
        # Recreate permutations from the RNG immediately before each shuffle. Even a
        # multi-billion-token corpus takes only a few hundred bytes per stream to save.
        return {"rng": self.rng["train"].bit_generator.state, "orders": self.order_rng.copy(),
                "cursors": self.cursors.copy(), "draws": self.draws.copy()}

    def load_state_dict(self, state):
        self.rng["train"].bit_generator.state = state["rng"]
        self.order_rng = state["orders"].copy()
        self.cursors = state["cursors"].copy()
        self.draws = state["draws"].copy()
        self.orders = {}
        for g, before in self.order_rng.items():
            rng = np.random.default_rng()
            rng.bit_generator.state = before
            self.orders[g] = rng.permutation((len(self.data["train", g]) - 1) // self.block_size)

    def get(self, split: str, group: str | None = None):
        if group:
            choice = [group] * self.batch_size
        else:
            choice = self.rng[split].choice(list(self.mix), size=self.batch_size, p=list(self.mix.values())).tolist()
        # Build both shifted views from a single contiguous host buffer.
        rows = np.empty((self.batch_size, self.block_size + 1), dtype=np.int64)
        ws = []
        self.last_starts = []
        observations = split == "train" and self.observation_weight != 1.0
        if observations:
            import chat_roles
            weights = np.ones((self.batch_size, self.block_size), dtype=np.float32)
        for n, (row, g) in enumerate(zip(rows, choice)):
            d = self.data[(split, g)]
            if split == "train":
                self.draws[g] += self.block_size
            if split == "train" and self.sampling == "shuffle" and not self.agent_windows and not self.weights:
                nblocks = (len(d) - 1) // self.block_size
                if g not in self.orders or self.cursors[g] + 1 >= nblocks:
                    self.order_rng[g] = self.rng[split].bit_generator.state
                    self.orders[g] = self.rng[split].permutation(nblocks)
                    self.cursors[g] = -1
                self.cursors[g] += 1
                i = int(self.orders[g][self.cursors[g]]) * self.block_size
                if g == "chat" and self.chat_plan is not None:
                    # Keep the control RNG draws so all other streams stay bit-identical.
                    i = self.chat_plan.at(self.draws[g] // self.block_size - 1)
            elif split == "train" and len(self.starts.get(g, ())):
                i = int(self.starts[g][self.rng[split].integers(len(self.starts[g]))])
            else:
                i = int(self.rng[split].integers(0, len(d) - self.block_size))
            row[:] = d[i : i + self.block_size + 1]
            self.last_starts.append(i)
            if observations and g == "chat":
                labels = self.chat_labels[i + 1:i + 1 + self.block_size]
                weights[n, labels == chat_roles.RESULT] = self.observation_weight
            if split == "train" and self.weights:
                ws.append(self.weights[g][i + 1 : i + 1 + self.block_size])
        ids = torch.from_numpy(rows).to(self.device)
        self.last_choice = list(choice)  # stream of each row (DoReMi groups the loss by it)
        self.last_w = torch.from_numpy(np.stack(ws)).to(self.device) if ws else None
        if observations:
            self.last_weight_sum = float(weights.sum(dtype=np.float64))
            self.last_w = torch.from_numpy(weights).to(self.device)
        return ids[:, :-1].contiguous(), ids[:, 1:].contiguous()


def update_batches(batches, count):
    """Normalize observation loss over all graded positions in one optimizer step.

    Only buffer inputs and weights, never graphs. The ordinary path stays lazy.
    """
    if batches.observation_weight == 1:
        for _ in range(count):
            x, y = batches.get("train")
            yield x, y, batches.last_w, None
        return
    rows, total = [], 0.
    for _ in range(count):
        x, y = batches.get("train")
        rows.append((x, y, batches.last_w))
        total += batches.last_weight_sum
    if not total:
        raise ValueError("all targets in the update have zero weight")
    for x, y, w in rows:
        yield x, y, w, total


@torch.no_grad()
def estimate_loss(model, batches, iters: int, head_chunk_size=0, target_mix=None):
    """Mixed train/val loss plus val loss per stream."""
    model.eval()
    sampler = batches.for_evaluation()
    sampler.mix = target_mix or batches.mix
    def mean_loss(split, group=None):
        losses = []
        for _ in range(iters):
            x, y = sampler.get(split, group)
            losses.append(model.loss_only(x, y, head_chunk_size=head_chunk_size) if head_chunk_size else model(x, y)[1])
        return torch.stack(losses).mean()
    out = {s: mean_loss(s) for s in ("train", "val")}
    if len(sampler.mix) > 1:
        out.update({f"val_{g}": mean_loss("val", g) for g in sampler.mix})
    model.train()
    return dict(zip(out, torch.stack(list(out.values())).tolist()))


def chars_per_token(data_dir: str, groups) -> dict[str, float]:
    """Measured on the first 200k val tokens of each stream, so loss can be reported in bits per character:
    a number that doesn't depend on the tokenizer (v1 and v2 runs become comparable)."""
    from tokenizers import Tokenizer

    path = os.path.join(data_dir, "tokenizer.json")
    if not os.path.exists(path):
        return {}
    tok = Tokenizer.from_file(path)
    out = {}
    for g in groups:
        f = os.path.join(data_dir, f"val_{g}.bin")
        if os.path.exists(f):
            ids = np.fromfile(f, dtype=np.uint16, count=200_000)
            out[g] = len(tok.decode(ids.tolist(), skip_special_tokens=False)) / max(1, len(ids))
    return out


def lr_at(it: int, args) -> float:
    """Linear warmup, then cosine decay (default) or warmup-stable-decay (--schedule wsd: constant, then linear
    decay over the last --warmdown fraction; MiniCPM, nanochat) over [sched_start, max_iters]. A resumed run
    starts a fresh segment (sched_start = resume iter) instead of jumping back into the original curve."""
    it = it - getattr(args, "sched_start", 0)
    total = args.max_iters - getattr(args, "sched_start", 0)
    if it < args.warmup:
        return args.lr * (it + 1) / args.warmup
    if getattr(args, "schedule", "cosine") == "wsd":
        decay_start = total - round(args.warmdown * total)
        if it < decay_start:
            return args.lr
        progress = min(1.0, (it - decay_start) / max(1, total - decay_start))
        return args.lr + (args.min_lr - args.lr) * progress
    progress = min(1.0, (it - args.warmup) / max(1, total - args.warmup))
    return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))


def parse_args(argv=None, inherited=None, *, context_config=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--device", default=None)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="fp32", help="training autocast precision")
    ap.add_argument("--compile", action="store_true", help="opt in to torch.compile for training")
    ap.add_argument("--head-chunk-size", type=int, default=0, help="bound vocabulary projection rows, 0 = full")
    ap.add_argument("--n-layer", type=int)
    ap.add_argument("--n-head", type=int)
    ap.add_argument("--n-kv-head", type=int, default=0, help="grouped-query K/V heads, 0 = ordinary attention")
    ap.add_argument("--n-embd", type=int)
    ap.add_argument("--block-size", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--max-iters", type=int)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--recipe", choices=("nanochat-muon",), default="", help="apply the measured Muon training stack")
    ap.add_argument("--sampling", choices=("random", "shuffle"), default="random",
                    help="random windows or shuffled non-overlapping blocks")
    ap.add_argument("--agent-windows", action="store_true", help="sample chat windows around assistant/call targets")
    ap.add_argument("--chat-aligned", action="store_true", help="prioritize complete exchanges and answer passages")
    ap.add_argument("--observation-weight", type=float, default=1.0,
                    help="training loss on tool result bodies, [0, 1]. Keep all observations in context.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000, help="full evaluation/checkpoint interval")
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--mix", help='stream weights, e.g. "chat=0.7,code=0.3" (default) or "chat=1"')
    ap.add_argument("--strict-mix", action="store_true", help="fail if a requested stream is missing")
    ap.add_argument("--eval-mix", help="freeze evaluation and clean checkpoint weights across mixture experiments")
    ap.add_argument("--fixed-windows", type=int, default=0, help="also measure fixed BPC windows per stream at evals")
    ap.add_argument("--target-bpc", type=float, help="report seconds to this clean BPC on fixed windows")
    restart = ap.add_mutually_exclusive_group()
    restart.add_argument("--resume", action="store_true", help="extend best checkpoint with a fresh schedule")
    restart.add_argument("--branch-from", help="restore an exact step, schedule and sampler from a branch or latest.pt")
    restart.add_argument("--extend-context-from", metavar="CHECKPOINT",
                         help="initialize from model weights at a larger --block-size in a fresh --out. "
                              "Start optimizer, schedule and sampling at step zero.")
    ap.add_argument("--branch-at", type=int, help="write branch-STEP.pt before this update and keep training")
    ap.add_argument("--save-every", type=int, default=0, help="overwrite latest.pt every N updates and at finish")
    # --- ablation knobs (see optim.py, model.py, hypotheses.md); defaults = the original recipe
    ap.add_argument("--optimizer", choices=("adamw", "muon", "lion"), default="adamw")
    ap.add_argument("--muon-lr", type=float, default=0.02, help="peak LR for Muon's matrices (others use --lr)")
    ap.add_argument("--muon-batch-size", type=int, default=1, help="maximum equal-shaped matrices per Muon update")
    ap.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--warmdown", type=float, default=0.65, help="wsd: fraction of steps spent decaying")
    ap.add_argument("--qk-norm", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--mlp", choices=("gelu", "relu2", "leaky_relu2"), default="gelu")
    ap.add_argument("--softcap", type=float, default=0.0)
    ap.add_argument("--untie", action="store_true")
    ap.add_argument("--mtp", type=int, default=0, help="multi-token prediction depth (extra future tokens)")
    ap.add_argument("--mtp-weight", type=float, default=0.3)
    ap.add_argument("--qat-bits", type=int, default=0, help="quantization-aware training: fake-quantize to N bits")
    ap.add_argument("--qat-start", type=float, default=0.0, help="fraction of training after which QAT turns on")
    ap.add_argument("--qk-gain", type=float, default=0.0, help="with --qk-norm: learnable per-head q scale, init value")
    ap.add_argument("--mlp-mult", type=int, default=4)
    ap.add_argument("--parallel-residual", action="store_true")
    ap.add_argument("--recur", default="", help='depth recurrence, e.g. "1-2x2" (repeat layers 1..2 twice)')
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of weights (e.g. 0.999); evals/saves use the EMA")
    ap.add_argument("--doc-aligned", action="store_true", help="training windows start at document boundaries")
    ap.add_argument("--train-cap", type=int, default=0, help="use only the first N tokens of each train stream")
    ap.add_argument("--emb-lr-mult", type=float, default=1.0, help="token-embedding LR = lr x this (own AdamW group)")
    ap.add_argument("--emb-weight-decay", type=float, help="explicit AdamW embedding decay, including a tied head")
    ap.add_argument("--embed-bottleneck", type=int, default=0, help="factored tied embedding width (0 = off)")
    ap.add_argument("--backout", action="store_true")
    ap.add_argument("--ln-scale", action="store_true")
    ap.add_argument("--embed-norm", action="store_true")
    ap.add_argument("--input-skip", action="store_true", help="learn an input embedding skip at each block transition")
    ap.add_argument("--z-loss", type=float, default=0.0)
    ap.add_argument("--doremi-ref", help="DoReMi proxy run: reference checkpoint (same data/tokenizer, trained on "
                    "the base --mix). Learns stream weights online from excess loss; writes them to OUT/doremi.json")
    ap.add_argument("--doremi-eta", type=float, default=1.0, help="DoReMi weight step size")
    ap.add_argument("--doremi-smooth", type=float, default=1e-3, help="DoReMi mixing with uniform each step")
    ap.add_argument("--role-weights", default="",
                    help='per-role training loss weights, e.g. "tool_result=0" or "user=2,assistant=2,tool_result=0.3" '
                         "(roles: other, user, assistant, tool_call, tool_result; eval loss stays unweighted)")
    ap.add_argument("--seed", type=int, default=1337)
    # Apply the recipe as defaults, then parse explicit overrides (including zero).
    restart_fields = {"out", "branch_at", "branch_from", "resume", "extend_context_from"}
    if inherited is not None:
        ap.set_defaults(**{k: v for k, v in inherited.items()
                           if k not in restart_fields})
        ap.set_defaults(out=None)
    else:
        flags = ap.parse_args(argv)
        if flags.extend_context_from is not None:
            if not flags.extend_context_from or flags.block_size is None:
                ap.error("--extend-context-from needs a checkpoint and an explicit --block-size")
            ap.set_defaults(out=None)
        if flags.recipe == "nanochat-muon":
            ap.set_defaults(**MUON_RECIPE)
    if context_config is not None:
        # A recipe can supply optimizer defaults, but the architecture comes from the weights.
        architecture = asdict(context_config)
        architecture.pop("vocab_size")
        previous = architecture.pop("block_size")
        architecture["parallel_residual"] = architecture.pop("parallel")
        ap.set_defaults(**architecture)
    args = ap.parse_args(argv)
    if args.extend_context_from:
        if not args.out:
            ap.error("--extend-context-from requires a fresh --out")
        if context_config is None:
            return args  # validate dimensions after reading the checkpoint config
        if args.block_size <= previous:
            ap.error(f"--block-size must exceed the source context of {previous}")
        changed = [k for k, v in architecture.items() if getattr(args, k) != v]
        if changed:
            ap.error(f"context extension cannot change model settings: {changed}")
    L, H, E, T, B, iters = PRESETS[args.preset]
    for key, default in zip(("n_layer", "n_head", "n_embd", "block_size", "batch_size", "max_iters"),
                            (L, H, E, T, B, iters)):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if inherited is None and args.branch_from:
        return args  # validate after inheriting the original resolved configuration
    if inherited is not None:
        allowed = restart_fields | {"mix", "save_every", "eval_every", "eval_iters", "fixed_windows",
                                    "target_bpc", "data", "device"}
        changed = [k for k, v in inherited.items() if k not in allowed and getattr(args, k) != v]
        if changed:
            ap.error(f"branch would change training settings: {changed}")
        if not args.out:
            ap.error("specify --out for a branch or restart")
    if min(args.n_layer, args.n_head, args.n_embd, args.block_size, args.batch_size, args.max_iters,
           args.grad_accum, args.eval_iters, args.eval_every, args.muon_batch_size) <= 0:
        ap.error("model dimensions, batches and step counts must be positive")
    if args.n_embd % (2 * args.n_head):
        ap.error("n-embd must be divisible by twice n-head for rotary attention")
    if args.emb_weight_decay is not None and not 0 <= args.emb_weight_decay < math.inf:
        ap.error("embedding weight decay must be finite and nonnegative")
    if args.n_kv_head < 0 or args.n_kv_head and args.n_head % args.n_kv_head:
        ap.error("n-kv-head must divide n-head")
    if min(args.warmup, args.save_every, args.fixed_windows, args.head_chunk_size) < 0:
        ap.error("warmup, save interval, fixed windows and chunk size must be nonnegative")
    if args.target_bpc is not None and not args.fixed_windows:
        ap.error("--target-bpc requires --fixed-windows")
    if args.chat_aligned or args.observation_weight != 1:
        if args.sampling != "shuffle" or args.role_weights or args.doc_aligned or args.agent_windows:
            ap.error("use --sampling shuffle without other alignment or role overrides")
        if not 0 <= args.observation_weight <= 1:
            ap.error("--observation-weight must lie in [0, 1]")
        if args.observation_weight != 1 and (args.mtp or args.z_loss or args.doremi_ref or args.head_chunk_size):
            ap.error("--observation-weight needs standard full-head cross-entropy")
    if args.head_chunk_size and (args.doremi_ref or args.role_weights or args.mtp or args.z_loss):
        ap.error("chunked output requires the standard cross-entropy objective")
    if args.branch_at is not None and not 0 < args.branch_at < args.max_iters:
        ap.error("--branch-at must be inside the training schedule")
    if args.doremi_ref and (args.branch_at or args.save_every or args.branch_from):
        ap.error("DoReMi proxy state cannot be branched")
    return args


def _context_source(args):
    """Validate an independent continuation before creating or writing any run files."""
    from tokenizers import Tokenizer

    if Path(args.out).exists():
        raise SystemExit("--extend-context-from requires a new output directory")
    checkpoint = torch.load(args.extend_context_from, map_location="cpu", weights_only=True, mmap=True)
    if not {"model", "config", "tokenizer"} <= checkpoint.keys() or not checkpoint["tokenizer"]:
        raise SystemExit("context extension needs a model, config and embedded tokenizer")
    if not {"vocab_size", "block_size", "n_layer", "n_head", "n_embd"} <= checkpoint["config"].keys():
        raise SystemExit("source checkpoint is missing core model configuration")
    cfg = GPTConfig(**checkpoint["config"])
    data = Path(args.data)
    tokenizer = (data / "tokenizer.json").read_text()
    if json.loads(checkpoint["tokenizer"]) != json.loads(tokenizer):
        raise SystemExit("checkpoint tokenizer differs from training data")
    if Tokenizer.from_str(tokenizer).get_vocab_size() != cfg.vocab_size:
        raise SystemExit("checkpoint vocabulary differs from tokenizer")
    return cfg, checkpoint["model"], checkpoint.get("iter"), tokenizer


def main(argv=None):
    start_time = time.perf_counter()
    args = parse_args(argv)
    branch = None
    if args.branch_from:
        branch = torch.load(args.branch_from, map_location="cpu", weights_only=True)
        if "sampler" not in branch:
            raise SystemExit("--branch-from requires branch-STEP.pt or latest.pt, not the best model")
        args = parse_args(argv, branch["args"])
    elif args.extend_context_from:
        source_cfg, weights, source_iter, tokenizer_json = _context_source(args)
        args = parse_args(argv, context_config=source_cfg)
        args.context_source = dict(block_size=source_cfg.block_size, iter=source_iter)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    validate_precision(device, args.precision)
    if branch and branch["device"] != device:
        raise SystemExit("replay requires the original device type")
    if not args.extend_context_from:
        os.makedirs(args.out, exist_ok=True)
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    ckpt_path = os.path.join(args.out, "ckpt.pt")

    start_iter, best_val = 0, float("inf")
    if args.resume or branch:
        ckpt = branch or torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = GPTConfig(**ckpt["config"])
        model = GPT(cfg)
        model.load_state_dict(ckpt["model"])
        start_iter, best_val = ckpt["iter"], ckpt["best_val"]
        if not branch:
            args.sched_start = start_iter
        elif Path(args.out).resolve() != Path(branch["args"]["out"]).resolve():
            best_val = float("inf")  # each new output directory needs its own best checkpoint
        if args.max_iters <= start_iter:
            raise SystemExit(f"checkpoint is at iter {start_iter}; pass --max-iters larger than that to continue")
    else:
        cfg = GPTConfig(
            vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
            n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout, n_kv_head=args.n_kv_head,
            qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap, untie=args.untie,
            mtp=args.mtp, mtp_weight=args.mtp_weight, qat_bits=args.qat_bits,
            qk_gain=args.qk_gain, mlp_mult=args.mlp_mult, parallel=args.parallel_residual, recur=args.recur,
            embed_bottleneck=args.embed_bottleneck, backout=args.backout, ln_scale=args.ln_scale,
            embed_norm=args.embed_norm, z_loss=args.z_loss, input_skip=args.input_skip,
        )
        if args.extend_context_from and cfg.vocab_size != source_cfg.vocab_size:
            raise SystemExit("training metadata vocabulary differs from source checkpoint")
        model = GPT(cfg)
        if args.extend_context_from:
            # RoPE tables are nonpersistent buffers. GPT(cfg) rebuilt them at the new length.
            model.load_state_dict(weights, strict=True)
            del weights
            print(f"extending context {source_cfg.block_size} -> {cfg.block_size}, fresh optimizer at step 0")
    model.to(device)
    import optim

    opt = optim.build(model, args.optimizer, args.lr, args.weight_decay, args.muon_lr, args.emb_lr_mult,
                      muon_batch_size=args.muon_batch_size, emb_weight_decay=args.emb_weight_decay)
    if args.resume or branch:
        opt.load_state_dict(ckpt["optim"])

    groups = meta.get("groups") or {"chat": {"train_tokens": meta["train_tokens"], "val_tokens": meta["val_tokens"]}}
    mix = parse_mix(args.mix, groups, strict=args.strict_mix)
    target_mix = branch["target_mix"] if branch else (
        parse_mix(args.eval_mix, groups, strict=True) if args.eval_mix else mix)
    if set(target_mix) != set(mix):
        raise SystemExit("evaluation and training must use the same streams")
    if branch and set(mix) != set(target_mix):
        raise SystemExit("a branch must keep all original streams")
    if branch:
        mix = {g: mix[g] for g in branch["mix"]}
    if args.branch_at is not None and args.branch_at <= start_iter:
        raise SystemExit("--branch-at must be after the starting step")
    role_w = {k: float(v) for k, v in (kv.split("=") for kv in args.role_weights.split(","))} if args.role_weights else None
    from tokenizers import Tokenizer as _Tok

    if args.sampling == "shuffle" and (args.agent_windows or args.doc_aligned or role_w):
        print("Using sampled windows instead of block shuffle with alignment or role weights.")
        args.sampling = "random"
    batches = Batches(args.data, list(mix), mix, cfg.block_size, args.batch_size, device,
                      train_cap=args.train_cap, doc_aligned=args.doc_aligned, role_weights=role_w,
                      tok=_Tok.from_file(os.path.join(args.data, "tokenizer.json")) if role_w else None,
                      seed=args.seed, sampling=args.sampling, agent_windows=args.agent_windows,
                      chat_aligned=args.chat_aligned, observation_weight=args.observation_weight)
    if args.extend_context_from:
        for (split, group), ids in batches.data.items():
            if meta.get("groups") and Path(ids.filename).name != f"{split}_{group}.bin":
                raise SystemExit(f"missing {split}_{group}.bin for context continuation")
            if int(ids.max()) >= cfg.vocab_size:
                raise SystemExit(f"token outside source vocabulary in {split}/{group}")
    cpt = chars_per_token(args.data, mix)
    print("chars/token per stream: " + ", ".join(f"{g} {c:.2f}" for g, c in cpt.items()))
    tokens_per_iter = args.batch_size * cfg.block_size * args.grad_accum
    total = args.max_iters * tokens_per_iter
    print(f"device={device} params={model.num_params() / 1e6:.2f}M config={asdict(cfg)}")
    print(f"tokens/iter={tokens_per_iter:,}  total={total / 1e6:.1f}M")
    for g, w in mix.items():
        n = len(batches.data["train", g])
        print(f"  {g:5s} weight {w:.2f}  train tokens {n:,}  epochs≈{total * w / n:.2f}")
    if not args.extend_context_from:
        tokenizer_json = (Path(args.data) / "tokenizer.json").read_text()
    signature = run_state.data_signature(batches, tokenizer_json)
    if branch and (signature != branch["data_signature"] or branch["numpy"] != np.__version__):
        raise SystemExit("dataset, tokenizer or NumPy version changed since branch creation")
    if branch and mix != branch["mix"] and Path(args.out).resolve() == Path(branch["args"]["out"]).resolve():
        raise SystemExit("choose a new --out when changing the mixture")
    if args.resume and ckpt.get("tokenizer", tokenizer_json) != tokenizer_json:
        raise SystemExit("checkpoint tokenizer differs from training data")
    run = dict(run_state.environment(), device=device, args=vars(args), config=asdict(cfg), mix=mix,
               target_mix=target_mix, data_signature=signature, start_iter=start_iter, tokens_per_iter=tokens_per_iter)
    if args.extend_context_from:
        Path(args.out).mkdir(parents=True, exist_ok=False)
    run_state.atomic_save(Path(args.out) / "run.json", run)

    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    writer = csv.writer(log)
    if log.tell() == 0:
        writer.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s"])

    ema = [p.detach().clone() for p in model.parameters()] if args.ema else None
    if branch:
        batches.load_state_dict(branch["sampler"])
        if ema is not None:
            ema = [p.to(device) for p in branch["ema"]]
        run_state.restore_rng(device, branch["rng"])
    if branch or args.resume:
        del ckpt, branch

    def swap_ema():  # exchange live weights and EMA weights in place (call twice to undo)
        with torch.no_grad():
            for p, e in zip(model.parameters(), ema):
                tmp = p.detach().clone()
                p.copy_(e)
                e.copy_(tmp)

    def config_dict():
        """Only fields that differ from GPTConfig's defaults (plus the core shape), so a checkpoint from a run
        that doesn't use a newly added option still loads in code that predates that option."""
        core = {"vocab_size", "block_size", "n_layer", "n_head", "n_embd", "dropout"}
        default = asdict(GPTConfig())
        return {k: v for k, v in asdict(cfg).items() if k in core or v != default.get(k)}

    def save(it, filename="ckpt.pt"):
        nonlocal save_seconds
        start = time.perf_counter()
        record = dict(model=model.state_dict(), optim=opt.state_dict(), config=config_dict(),
                      iter=it, best_val=best_val, args=vars(args), tokenizer=tokenizer_json)
        if filename != "ckpt.pt":
            record.update(sampler=batches.state_dict(), rng=run_state.rng_state(device), ema=ema,
                          device=device, mix=mix, target_mix=target_mix, data_signature=signature,
                          numpy=str(np.__version__))
        run_state.atomic_save(Path(args.out) / filename, record)
        save_seconds += time.perf_counter() - start

    doremi = None
    if args.doremi_ref:
        # DoReMi (Xie et al. 2023): minimax over stream weights alpha of sum_d alpha_d * (L_d(model) - L_d(ref)).
        # Batches keep sampling the base --mix; alpha reweights the per-stream loss and follows the excess loss
        # by exponentiated gradient. The learned mixture is alpha averaged over all steps.
        if role_w:
            raise SystemExit("--doremi-ref and --role-weights don't combine")
        rk = torch.load(args.doremi_ref, map_location="cpu")
        ref = GPT(GPTConfig(**rk["config"])).to(device)
        ref.load_state_dict(rk["model"])
        ref.eval()
        names = list(batches.mix)
        doremi = {"ref": ref, "names": names, "alpha": torch.full((len(names),), 1 / len(names)),
                  "sum": torch.zeros(len(names)), "steps": 0,
                  "excess": torch.zeros(len(names)), "seen": torch.zeros(len(names), dtype=torch.bool)}
        print(f"DoReMi: reference {args.doremi_ref}, streams {names}, eta {args.doremi_eta}")

    def doremi_loss(logits, y, loss, choice):
        ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none").view(y.shape)
        with torch.no_grad():
            rl, _ = doremi["ref"](x_cur, y)
            ref_ce = torch.nn.functional.cross_entropy(rl.view(-1, rl.size(-1)), y.view(-1), reduction="none").view(y.shape)
            excess = (ce.detach() - ref_ce).clamp_min(0).mean(1).float().cpu()  # per row
        idx = torch.tensor([doremi["names"].index(g) for g in choice])
        a, ex, seen = doremi["alpha"], doremi["excess"], doremi["seen"]
        present = sorted(set(idx.tolist()))
        # Small batches don't contain every stream, so keep a running excess per stream and update *all* streams
        # each step (updating only the streams in the batch inflates whichever ones happen to be sampled).
        for d in present:
            e = float(excess[idx == d].mean())
            ex[d] = e if not seen[d] else 0.9 * ex[d] + 0.1 * e
            seen[d] = True
        if seen.all():  # only relative excess matters after normalizing; centre it to keep exp() tame
            a.mul_(torch.exp(args.doremi_eta * (ex - ex.mean())))
            a /= a.sum()
        a.mul_(1 - args.doremi_smooth).add_(args.doremi_smooth / len(a))
        doremi["sum"] += a
        doremi["steps"] += 1
        row_loss = ce.mean(1)
        per = torch.stack([row_loss[idx.to(row_loss.device) == d].mean() for d in present])
        wd = torch.stack([a[d] for d in present]).to(per.device)
        return loss - ce.mean() + (wd * per).sum() / wd.sum()

    def forward(x, y):
        if args.observation_weight != 1:
            logits, _ = model(x, return_all_logits=True)
            return None, torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        if args.head_chunk_size:
            return None, model.loss_only(x, y, head_chunk_size=args.head_chunk_size)
        return model(x, y)

    training_forward = torch.compile(forward) if args.compile else forward
    fixed_scores = []
    best_clean = None
    clean_path = Path(args.out) / "best-clean.pt"
    if start_iter and args.fixed_windows and clean_path.exists():
        previous = torch.load(clean_path, weights_only=True, map_location="cpu", mmap=True)
        if (previous["data_signature"] != signature or previous["target_mix"] != target_mix or
                previous["windows"] != args.fixed_windows or previous["config"] != config_dict()):
            raise SystemExit("fixed evaluation changed, use a fresh output directory")
        best_clean = previous["score_clean"]
        del previous
    hit_seconds = None
    eval_seconds = save_seconds = 0.0
    synchronize(device)
    t0 = t_last = time.perf_counter()
    it_last = start_iter
    for it in range(start_iter, args.max_iters + 1):
        scale = lr_at(it, args) / args.lr  # every group follows the schedule relative to its own peak LR
        for g in opt.param_groups:
            g["lr"] = g.get("base_lr", args.lr) * scale
        if cfg.qat_bits and it == max(start_iter, round(args.qat_start * args.max_iters)):
            model.set_qat(cfg.qat_bits)
            print(f"QAT on: {cfg.qat_bits}-bit fake quantization of attention/MLP weights from iter {it}")

        if it % args.eval_every == 0 or it == args.max_iters:
            synchronize(device)
            eval_start = time.perf_counter()
            if ema is not None:
                swap_ema()  # evaluate (and possibly save) the averaged weights
            losses = estimate_loss(model, batches, args.eval_iters, args.head_chunk_size, target_mix)
            if not all(math.isfinite(v) for v in losses.values()):
                raise RuntimeError(f"non-finite evaluation at update {it}")
            if args.fixed_windows:
                from ablate import evaluate_model, weighted
                metrics = evaluate_model(model, args.data, list(target_mix), args.fixed_windows, device,
                                         batch_size=min(16, args.batch_size), head_chunk_size=args.head_chunk_size)
                model.train()
                clean = weighted(metrics, target_mix, "clean") if all(f"clean_{g}" in metrics for g in target_mix) else None
                elapsed = time.perf_counter() - start_time
                if hit_seconds is None and args.target_bpc is not None and clean is not None and clean <= args.target_bpc:
                    hit_seconds = elapsed
                fixed_scores.append(dict(iter=it, seconds=elapsed, score_clean=clean, metrics=metrics))
                print(f"[fixed] iter {it}: clean BPC {clean}, elapsed {elapsed:.2f}s")
                if clean is not None and not math.isfinite(clean):
                    raise RuntimeError(f"non-finite clean BPC at update {it}")
                if clean is not None and (best_clean is None or clean < best_clean):
                    best_clean = clean
                    # Selection artifact only. Optimizer and restart state belong in latest.pt.
                    run_state.atomic_save(clean_path, dict(model=model.state_dict(), config=config_dict(),
                                          tokenizer=tokenizer_json, iter=it, score_clean=clean, metrics=metrics,
                                          data_signature=signature, target_mix=target_mix, windows=args.fixed_windows))
                run_state.atomic_save(Path(args.out) / "fixed.json", fixed_scores)
            eval_seconds += time.perf_counter() - eval_start
            per = "".join(f"  {k} {v:.3f}" for k, v in losses.items() if k.startswith("val_"))
            per += "".join(f"  bpc_{g} {losses.get(f'val_{g}', losses['val']) / math.log(2) / cpt[g]:.3f}"
                           for g in batches.mix if g in cpt)
            print(f"[eval] iter {it}: train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"(ppl {math.exp(losses['val']):.1f}){per}")
            writer.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", lr_at(it, args), int(time.perf_counter() - t0)])
            log.flush()
            if it > 0 and losses["val"] < best_val:
                best_val = losses["val"]
                save(it)
                print(f"  saved {ckpt_path}")
            if ema is not None:
                swap_ema()  # back to the live weights for training
        # Step boundaries always refer to live weights and the next undrawn batch.
        if it == args.branch_at:
            save(it, f"branch-{it}.pt")
        if args.save_every and it > start_iter and (it % args.save_every == 0 or it == args.max_iters):
            save(it, "latest.pt")
        if it == args.max_iters:
            break

        for x_cur, y, w, denominator in update_batches(batches, args.grad_accum):
            with autocast(device, args.precision):
                logits, loss = training_forward(x_cur, y)
                if denominator is not None:
                    loss = (loss * w).sum() * (args.grad_accum / denominator)
                elif doremi is not None:
                    loss = doremi_loss(logits, y, loss, batches.last_choice)
                elif w is not None:
                    ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
                    loss = loss - ce.mean() + (ce * w.view(-1)).sum() / w.sum().clamp_min(1.0)
                    del ce
                del logits
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], 1 - args.ema)

        if it % 50 == 0:
            loss_val = loss.item()  # forces an MPS sync, so only do it occasionally
            dt = time.perf_counter() - t_last
            t_last = time.perf_counter()
            tps = tokens_per_iter * max(1, it + 1 - it_last) / max(dt, 1e-9)  # steps actually run since last print
            it_last = it + 1
            print(f"iter {it:5d}  loss {loss_val:.3f}  lr {lr_at(it, args):.2e}  {tps / 1e3:.1f}k tok/s"
                  + ("  alpha " + ",".join(f"{n}={v:.3f}" for n, v in zip(doremi["names"], doremi["alpha"].tolist()))
                     if doremi is not None else ""))

    log.close()
    synchronize(device)
    end = time.perf_counter()
    run.update(setup_seconds=t0 - start_time, total_seconds=end - start_time, eval_seconds=eval_seconds,
               checkpoint_seconds=save_seconds, train_seconds=end - t0 - eval_seconds - save_seconds,
               segment_tokens=(args.max_iters - start_iter) * tokens_per_iter,
               tokens_drawn=batches.draws, best_val=best_val, fixed_scores=fixed_scores, target_seconds=hit_seconds)
    if batches.chat_plan is not None:
        run["chat_sampling"] = batches.chat_plan.report(batches.draws["chat"] // cfg.block_size)
    run["best_clean"] = best_clean
    run_state.atomic_save(Path(args.out) / "run.json", run)
    print(f"done in {(end - t0) / 60:.1f} min, best val loss {best_val:.3f}")
    if doremi is not None:
        avg = (doremi["sum"] / max(1, doremi["steps"])).tolist()
        learned = dict(zip(doremi["names"], avg))
        json.dump({"weights": learned, "steps": doremi["steps"], "ref": args.doremi_ref},
                  open(os.path.join(args.out, "doremi.json"), "w"), indent=1)
        print("DoReMi learned mix: " + ",".join(f"{k}={v:.4f}" for k, v in learned.items()))


if __name__ == "__main__":
    main()
