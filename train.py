"""Train the tiny GPT on data/ (from prepare.py). Runs on Apple Silicon via MPS.

    uv run python train.py                      # default "small" preset
    uv run python train.py --preset tiny        # ~5 min smoke run
    uv run python train.py --resume             # continue from out/ckpt.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch

from model import GPT, GPTConfig

PRESETS = {
    # name: (n_layer, n_head, n_embd, block_size, batch_size, max_iters)
    "tiny": (4, 4, 256, 128, 32, 1500),
    "small": (6, 6, 384, 256, 32, 3000),
    "medium": (8, 8, 512, 512, 16, 6000),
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


def parse_mix(spec: str | None, groups: dict) -> dict[str, float]:
    """"chat=0.7,code=0.3" -> normalized weights over the streams that exist."""
    if spec:
        w = {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}
    else:
        w = {"chat": 0.7, "code": 0.3}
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
                 agent_windows: bool = False):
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
        self.rng = {s: np.random.default_rng(seed + (0 if s == "train" else 1)) for s in ("train", "val")}
        self.sampling = sampling
        self.cursors, self.orders = {}, {}
        self.agent_windows = agent_windows
        self.starts = {}
        if doc_aligned or agent_windows:
            from tokenizers import Tokenizer
            import prepare as P
            tokenizer = tok if tok is not None else Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
            for g in groups:
                d = self.data[("train", g)]
                if doc_aligned:
                    pos = np.flatnonzero(np.asarray(d) == eot) + 1
                    self.starts[g] = pos[pos < len(d) - block_size - 1]
                elif g == "chat":
                    roles = P.role_ids(np.asarray(d), tokenizer)
                    pos = np.flatnonzero(np.isin(roles, (2, 3)))
                    self.starts[g] = np.maximum(0, pos - block_size // 2)
        self.mix = mix
        self.block_size, self.batch_size, self.device = block_size, batch_size, device
        self.weights = {}  # per-token loss weights by role (train only), see prepare.role_ids
        if role_weights:
            import prepare as P

            lut = np.array([role_weights.get(r, 1.0) for r in P.ROLE_NAMES], dtype=np.float32)
            for g in groups:
                self.weights[g] = lut[P.role_ids(np.asarray(self.data[("train", g)]), tok)]

    def get(self, split: str, group: str | None = None):
        if group:
            choice = [group] * self.batch_size
        else:
            choice = self.rng[split].choice(list(self.mix), size=self.batch_size, p=list(self.mix.values()))
        xs, ys, ws = [], [], []
        for g in choice:
            d = self.data[(split, g)]
            if split == "train" and self.sampling == "shuffle" and not self.agent_windows and not self.weights:
                nblocks = (len(d) - self.block_size - 1) // self.block_size
                if g not in self.orders or self.cursors[g] + 1 >= nblocks:
                    self.orders[g] = self.rng[split].permutation(nblocks)
                    self.cursors[g] = -1
                self.cursors[g] += 1
                i = int(self.orders[g][self.cursors[g]]) * self.block_size
            elif split == "train" and len(self.starts.get(g, ())):
                i = int(self.starts[g][self.rng[split].integers(len(self.starts[g]))])
            else:
                i = int(self.rng[split].integers(0, len(d) - self.block_size - 1))
            xs.append(d[i : i + self.block_size])
            ys.append(d[i + 1 : i + 1 + self.block_size])
            if split == "train" and self.weights:
                ws.append(self.weights[g][i + 1 : i + 1 + self.block_size])
        x = torch.from_numpy(np.stack(xs).astype(np.int64))
        y = torch.from_numpy(np.stack(ys).astype(np.int64))
        self.last_choice = list(choice)  # stream of each row (DoReMi groups the loss by it)
        self.last_w = torch.from_numpy(np.stack(ws)).to(self.device) if ws else None
        return x.to(self.device), y.to(self.device)


@torch.no_grad()
def estimate_loss(model, batches, iters: int):
    """Mixed train/val loss plus val loss per stream."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        out[split] = sum(model(*batches.get(split))[1].item() for _ in range(iters)) / iters
    if len(batches.mix) > 1:
        for g in batches.mix:
            out[f"val_{g}"] = sum(model(*batches.get("val", g))[1].item() for _ in range(iters)) / iters
    model.train()
    return out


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
            ids = np.fromfile(f, dtype=np.uint16)[:200_000]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS, default="small")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n-layer", type=int)
    ap.add_argument("--n-head", type=int)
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
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=1000, help="full evaluation/checkpoint interval")
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--mix", help='stream weights, e.g. "chat=0.7,code=0.3" (default) or "chat=1"')
    ap.add_argument("--resume", action="store_true")
    # --- ablation knobs (see optim.py, model.py, hypotheses.md); defaults = the original recipe
    ap.add_argument("--optimizer", choices=("adamw", "muon", "lion"), default="adamw")
    ap.add_argument("--muon-lr", type=float, default=0.02, help="peak LR for Muon's matrices (others use --lr)")
    ap.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine")
    ap.add_argument("--warmdown", type=float, default=0.65, help="wsd: fraction of steps spent decaying")
    ap.add_argument("--qk-norm", action="store_true")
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
    ap.add_argument("--embed-bottleneck", type=int, default=0, help="factored tied embedding width (0 = off)")
    ap.add_argument("--backout", action="store_true")
    ap.add_argument("--ln-scale", action="store_true")
    ap.add_argument("--embed-norm", action="store_true")
    ap.add_argument("--z-loss", type=float, default=0.0)
    ap.add_argument("--doremi-ref", help="DoReMi proxy run: reference checkpoint (same data/tokenizer, trained on "
                    "the base --mix). Learns stream weights online from excess loss; writes them to OUT/doremi.json")
    ap.add_argument("--doremi-eta", type=float, default=1.0, help="DoReMi weight step size")
    ap.add_argument("--doremi-smooth", type=float, default=1e-3, help="DoReMi mixing with uniform each step")
    ap.add_argument("--role-weights", default="",
                    help='per-role training loss weights, e.g. "tool_result=0" or "user=2,assistant=2,tool_result=0.3" '
                         "(roles: other, user, assistant, tool_call, tool_result; eval loss stays unweighted)")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    if args.recipe == "nanochat-muon":
        for name, value in MUON_RECIPE.items():
            setattr(args, name, value)

    L, H, E, T, B, iters = PRESETS[args.preset]
    args.n_layer = args.n_layer or L
    args.n_head = args.n_head or H
    args.n_embd = args.n_embd or E
    args.block_size = args.block_size or T
    args.batch_size = args.batch_size or B
    args.max_iters = args.max_iters or iters

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    ckpt_path = os.path.join(args.out, "ckpt.pt")

    start_iter, best_val = 0, float("inf")
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg = GPTConfig(**ckpt["config"])
        model = GPT(cfg)
        model.load_state_dict(ckpt["model"])
        start_iter, best_val = ckpt["iter"], ckpt["best_val"]
        args.sched_start = start_iter
        if args.max_iters <= start_iter:
            raise SystemExit(f"checkpoint is at iter {start_iter}; pass --max-iters larger than that to continue")
    else:
        cfg = GPTConfig(
            vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
            n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
            qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap, untie=args.untie,
            mtp=args.mtp, mtp_weight=args.mtp_weight, qat_bits=args.qat_bits,
            qk_gain=args.qk_gain, mlp_mult=args.mlp_mult, parallel=args.parallel_residual, recur=args.recur,
            embed_bottleneck=args.embed_bottleneck, backout=args.backout, ln_scale=args.ln_scale,
            embed_norm=args.embed_norm, z_loss=args.z_loss,
        )
        model = GPT(cfg)
    model.to(device)
    import optim

    opt = optim.build(model, args.optimizer, args.lr, args.weight_decay, args.muon_lr, args.emb_lr_mult)
    if args.resume and os.path.exists(ckpt_path):
        opt.load_state_dict(ckpt["optim"])

    groups = meta.get("groups") or {"chat": {"train_tokens": meta["train_tokens"], "val_tokens": meta["val_tokens"]}}
    mix = parse_mix(args.mix, groups)
    role_w = {k: float(v) for k, v in (kv.split("=") for kv in args.role_weights.split(","))} if args.role_weights else None
    from tokenizers import Tokenizer as _Tok

    batches = Batches(args.data, list(mix), mix, cfg.block_size, args.batch_size, device,
                      train_cap=args.train_cap, doc_aligned=args.doc_aligned, role_weights=role_w,
                      tok=_Tok.from_file(os.path.join(args.data, "tokenizer.json")) if role_w else None,
                      seed=args.seed, sampling=args.sampling, agent_windows=args.agent_windows)
    if args.train_cap:
        groups = {g: {**v, "train_tokens": min(v["train_tokens"], args.train_cap)} for g, v in groups.items()}
    cpt = chars_per_token(args.data, mix)
    print("chars/token per stream: " + ", ".join(f"{g} {c:.2f}" for g, c in cpt.items()))
    tokens_per_iter = args.batch_size * cfg.block_size * args.grad_accum
    total = args.max_iters * tokens_per_iter
    print(f"device={device} params={model.num_params() / 1e6:.2f}M config={asdict(cfg)}")
    print(f"tokens/iter={tokens_per_iter:,}  total={total / 1e6:.1f}M")
    for g, w in mix.items():
        n = groups[g]["train_tokens"]
        print(f"  {g:5s} weight {w:.2f}  train tokens {n:,}  epochs≈{total * w / n:.2f}")
    tokenizer_json = open(os.path.join(args.data, "tokenizer.json")).read()

    log = open(os.path.join(args.out, "log.csv"), "a", newline="")
    writer = csv.writer(log)
    if log.tell() == 0:
        writer.writerow(["iter", "train_loss", "val_loss", "lr", "elapsed_s"])

    ema = [p.detach().clone() for p in model.parameters()] if args.ema else None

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

    def save(it):
        torch.save({"model": model.state_dict(), "optim": opt.state_dict(), "config": config_dict(),
                    "iter": it, "best_val": best_val, "args": vars(args), "tokenizer": tokenizer_json}, ckpt_path)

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

    t0 = t_last = time.time()
    it_last = start_iter
    x, y = batches.get("train")
    train_w, train_choice = batches.last_w, batches.last_choice
    for it in range(start_iter, args.max_iters + 1):
        scale = lr_at(it, args) / args.lr  # every group follows the schedule relative to its own peak LR
        for g in opt.param_groups:
            g["lr"] = g.get("base_lr", args.lr) * scale
        if cfg.qat_bits and it == max(start_iter, round(args.qat_start * args.max_iters)):
            model.set_qat(cfg.qat_bits)
            print(f"QAT on: {cfg.qat_bits}-bit fake quantization of attention/MLP weights from iter {it}")

        if it % args.eval_every == 0 or it == args.max_iters:
            if ema is not None:
                swap_ema()  # evaluate (and possibly save) the averaged weights
            losses = estimate_loss(model, batches, args.eval_iters)
            per = "".join(f"  {k} {v:.3f}" for k, v in losses.items() if k.startswith("val_"))
            per += "".join(f"  bpc_{g} {losses.get(f'val_{g}', losses['val']) / math.log(2) / cpt[g]:.3f}"
                           for g in batches.mix if g in cpt)
            print(f"[eval] iter {it}: train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"(ppl {math.exp(losses['val']):.1f}){per}")
            writer.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", lr_at(it, args), int(time.time() - t0)])
            log.flush()
            if losses["val"] < best_val:
                best_val = losses["val"]
                if it > 0:
                    save(it)
                    print(f"  saved {ckpt_path}")
            if ema is not None:
                swap_ema()  # back to the live weights for training
        if it == args.max_iters:
            break

        for _ in range(args.grad_accum):
            w = train_w
            choice, x_cur = train_choice, x
            logits, loss = model(x, y)
            if doremi is not None:
                loss = doremi_loss(logits, y, loss, choice)
            elif w is not None:  # role-weighted loss (training only)
                ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
                # swap the plain next-token term for the weighted one; keep any auxiliary terms (MTP, z-loss)
                loss = loss - ce.mean() + (ce * w.view(-1)).sum() / w.sum().clamp_min(1.0)
            x, y = batches.get("train")  # prefetch next batch while GPU works
            train_w, train_choice = batches.last_w, batches.last_choice
            (loss / args.grad_accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p.detach() for p in model.parameters()], 1 - args.ema)

        if it % 50 == 0:
            loss_val = loss.item()  # forces an MPS sync, so only do it occasionally
            dt = time.time() - t_last
            t_last = time.time()
            tps = tokens_per_iter * max(1, it + 1 - it_last) / max(dt, 1e-9)  # steps actually run since last print
            it_last = it + 1
            print(f"iter {it:5d}  loss {loss_val:.3f}  lr {lr_at(it, args):.2e}  {tps / 1e3:.1f}k tok/s"
                  + ("  alpha " + ",".join(f"{n}={v:.3f}" for n, v in zip(doremi["names"], doremi["alpha"].tolist()))
                     if doremi is not None else ""))

    print(f"done in {(time.time() - t0) / 60:.1f} min, best val loss {best_val:.3f}")
    if doremi is not None:
        avg = (doremi["sum"] / max(1, doremi["steps"])).tolist()
        learned = dict(zip(doremi["names"], avg))
        json.dump({"weights": learned, "steps": doremi["steps"], "ref": args.doremi_ref},
                  open(os.path.join(args.out, "doremi.json"), "w"), indent=1)
        print("DoReMi learned mix: " + ",".join(f"{k}={v:.4f}" for k, v in learned.items()))


if __name__ == "__main__":
    main()
