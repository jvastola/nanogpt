"""Supervised fine-tuning: continue from a pretrained checkpoint on chat data, computing the loss on ONE
speaker's turns only. Everything else in the window is context the model reads but isn't graded on.

    --target assistant   the agent voice
    --target user        your voice
    --target ultra       the "superultravoice": a new <|ultra|> speaker trained on the thinking traces. Every
                         assistant turn that had thinking becomes <|ultra|> + the thinking (graded), followed by
                         the original reply as ungraded context. Prompt it with: chat.py --role ultra

    uv run python sft.py --init out/ckpt.pt --target ultra             # writes out-sft-ultra/ckpt.pt
    ./remote.sh sft --init out/ckpt.pt --target ultra                  # same, on the remote Mac

The log format matches train.py, so the dashboard works unchanged.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from prepare import ASSISTANT, END, END_THINK, EOT, THINK, ULTRA, USER
from run_state import atomic_save
from train import pick_device

TARGETS = ("assistant", "user", "ultra")


def build_sft_stream(ids: np.ndarray, sp: dict[str, int], target: str, newline_id: int):
    """Rewrite a chat token stream into (tokens, mask, spans). mask=1 marks tokens that are graded;
    spans are (start, end_inclusive) of each graded run, used to sample training windows."""
    role_pos = np.flatnonzero((ids == sp[USER]) | (ids == sp[ASSISTANT]))
    end_pos = np.flatnonzero(ids == sp[END])
    out_ids: list[np.ndarray] = []
    out_mask: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    n = 0

    def emit(arr, graded: bool):
        nonlocal n
        arr = np.asarray(arr, dtype=np.uint16)
        if not len(arr):
            return
        out_ids.append(arr)
        out_mask.append(np.full(len(arr), graded, dtype=np.uint8))
        if graded:
            spans.append((n, n + len(arr) - 1))
        n += len(arr)

    cursor = 0
    for r in role_pos:
        if r < cursor:
            continue  # role token inside a block (shouldn't happen, but never double-emit)
        k = np.searchsorted(end_pos, r)
        if k == len(end_pos):
            break
        e = int(end_pos[k])
        emit(ids[cursor:r], False)  # glue between blocks: newlines, <|endoftext|>, plain documents
        role, body = int(ids[r]), ids[r + 1 : e]
        if target == "ultra":
            t = np.flatnonzero(body == sp[THINK])
            u = np.flatnonzero(body == sp[END_THINK])
            if role == sp[ASSISTANT] and len(t) and len(u) and u[0] > t[0]:
                thinking, reply = body[t[0] + 1 : u[0]], body[u[0] + 1 :]
                emit([sp[ULTRA]], False)
                emit(np.append(thinking, sp[END]), True)
                emit([newline_id], False)
                if len(reply):
                    emit(np.concatenate([[sp[ASSISTANT]], reply, [sp[END]]]), False)
            else:
                emit(ids[r : e + 1], False)
        else:
            want = sp[ASSISTANT] if target == "assistant" else sp[USER]
            emit([role], False)
            emit(ids[r + 1 : e + 1], role == want)  # body + <|end|>, so it learns when to stop
        cursor = e + 1
    emit(ids[cursor:], False)
    return np.concatenate(out_ids), np.concatenate(out_mask), np.array(spans, dtype=np.int64)


class SFTBatches:
    """Windows that end on (or start inside) a graded span, with ungraded targets set to -1 (ignored)."""

    def __init__(self, ids, mask, spans, block_size, batch_size, device):
        self.ids, self.mask, self.spans = ids, mask, spans
        self.T, self.B, self.device = block_size, batch_size, device
        # Views only. Advanced indexing below copies just the selected rows.
        self.windows = np.lib.stride_tricks.sliding_window_view(ids, block_size + 1)
        self.target_masks = np.lib.stride_tricks.sliding_window_view(mask[1:], block_size)

    def get(self, rng=np.random):
        s, e = self.spans[rng.randint(0, len(self.spans), self.B)].T
        starts = np.maximum(0, e + 1 - self.T)  # align short windows to the span's end
        long = e - s + 1 >= self.T
        if long.any():
            # Draw only for long spans in row order, preserving seeded RandomState replay.
            starts[long] = rng.randint(np.maximum(0, s[long] - 16), e[long] - self.T + 2)
        np.minimum(starts, len(self.windows) - 1, out=starts)
        windows = self.windows[starts]
        xs = windows[:, :-1].astype(np.int64)
        ys = windows[:, 1:].astype(np.int64)
        ys[self.target_masks[starts] == 0] = -1
        return torch.from_numpy(xs).to(self.device), torch.from_numpy(ys).to(self.device)


def add_token(model: GPT, tok: Tokenizer, token: str, init_from: list[int]) -> int:
    """Add a special token to the tokenizer and grow the (tied) embedding to fit, padded to a multiple of 64.
    The new row starts as the mean of related tokens so it isn't random noise."""
    new_id = tok.token_to_id(token)
    if new_id is None:
        tok.add_special_tokens([token])
        new_id = tok.token_to_id(token)
    # else: tokenizer v2 already reserves it, but pretraining never saw it, so its row is untrained either way
    need = ((tok.get_vocab_size() + 63) // 64) * 64
    if need > model.cfg.vocab_size:
        old = model.wte.weight.data
        emb = torch.nn.Embedding(need, old.size(1))
        torch.nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        emb.weight.data[: old.size(0)] = old
        model.wte = emb
        model.lm_head.weight = model.wte.weight
        model.cfg.vocab_size = need
    with torch.no_grad():
        model.wte.weight[new_id] = model.wte.weight[init_from].mean(0)
    return new_id


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="out/ckpt.pt", help="pretrained checkpoint to start from")
    ap.add_argument("--target", choices=TARGETS, default="ultra")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="default: out-sft-<target>")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--masked-head", action="store_true", help="project only supervised positions")
    ap.add_argument("--head-chunk-size", type=int, default=0, help="bound vocabulary projection rows per chunk (0 disables)")
    ap.add_argument("--max-iters", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if args.head_chunk_size < 0:
        ap.error("--head-chunk-size must be nonnegative")
    args.out = args.out or f"out-sft-{args.target}"

    torch.manual_seed(args.seed)
    train_rng = np.random.RandomState(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**{**ckpt["config"], "dropout": args.dropout})
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    tok = Tokenizer.from_str(ckpt["tokenizer"]) if "tokenizer" in ckpt else \
        Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    sp = {t: tok.token_to_id(t) for t in (USER, ASSISTANT, END, EOT, THINK, END_THINK)}
    if args.target == "ultra":
        sp[ULTRA] = add_token(model, tok, ULTRA, [sp[ASSISTANT], sp[THINK]])
    newline_id = tok.encode("\n").ids[0]

    streams = {}
    for split in ("train", "val"):
        raw = np.fromfile(os.path.join(args.data, f"{split}_chat.bin"), dtype=np.uint16)
        ids, mask, spans = build_sft_stream(raw, sp, args.target, newline_id)
        if len(ids) <= cfg.block_size or not len(spans):
            ap.error(f"{split} needs more than {cfg.block_size} tokens and at least one {args.target} span")
        streams[split] = SFTBatches(ids, mask, spans, cfg.block_size, args.batch_size, device)
        print(f"{split}: {len(ids):,} tokens, {int(mask.sum()):,} graded ({mask.mean():.1%}) in {len(spans):,} turns")

    model.to(device)
    opt = model.configure_optimizer(args.lr, args.weight_decay)

    def loss_for(x, y):
        return model.loss_only(x, y, masked_head=args.masked_head, head_chunk_size=args.head_chunk_size)

    def lr_at(it):
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        p = min(1.0, (it - args.warmup) / max(1, args.max_iters - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * p))

    @torch.no_grad()
    def evaluate():
        model.eval()
        # Replay the same evaluation windows without advancing the training RNG.
        rng = np.random.RandomState(args.seed ^ 0xFFFFFFFF)
        r = {s: torch.stack([loss_for(*streams[s].get(rng)) for _ in range(args.eval_iters)]).mean()
             for s in ("train", "val")}
        model.train()
        return dict(zip(r, torch.stack(list(r.values())).tolist()))

    tokens_per_iter = args.batch_size * cfg.block_size
    print(f"device={device} params={model.num_params() / 1e6:.2f}M config={asdict(cfg)}")
    print(f"tokens/iter={tokens_per_iter:,}  target={args.target}  init={args.init} (iter {ckpt.get('iter')})")

    best = float("inf")
    t0 = t_last = time.time()
    it_last = 0
    for it in range(args.max_iters + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        if it % args.eval_every == 0 or it == args.max_iters:
            r = evaluate()
            print(f"[eval] iter {it}: train {r['train']:.3f}  val {r['val']:.3f}  (ppl {math.exp(r['val']):.1f})")
            if r["val"] < best and it > 0:
                best = r["val"]
                atomic_save(os.path.join(args.out, "ckpt.pt"), {
                    "model": model.state_dict(), "config": asdict(cfg), "iter": it, "best_val": best,
                    "args": vars(args), "tokenizer": tok.to_str(), "sft_target": args.target,
                    "base": {"init": args.init, "iter": ckpt.get("iter")},
                })
                print(f"  saved {args.out}/ckpt.pt")
        if it == args.max_iters:
            break
        x, y = streams["train"].get(train_rng)
        loss = loss_for(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if it % 50 == 0:
            dt, t_last = time.time() - t_last, time.time()
            tps = tokens_per_iter * max(1, it + 1 - it_last) / max(dt, 1e-9)
            it_last = it + 1
            print(f"iter {it:5d}  loss {loss.item():.3f}  lr {lr_at(it):.2e}  {tps / 1e3:.1f}k tok/s")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val loss {best:.3f}")


if __name__ == "__main__":
    main()
