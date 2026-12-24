"""Measure a checkpoint on any text: held-out streams, a Claude Code session, a folder of code.

    uv run python bpc_eval.py --out out-remote                       # val streams
    uv run python bpc_eval.py --out out-remote --session ~/.claude/projects/X/ID.jsonl \
        --code "~/.elan/toolchains/*/src/lean/**/*.lean" --samples 3

Reports nats/token and bits per character. Bits/char doesn't depend on the tokenizer, so models trained
with different tokenizers (v1 vs v2) can be compared on it; loss per token can't. Each window is scored on
its second half only, so every scored token has at least block_size/2 tokens of context.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random

import numpy as np
import torch

import prepare as P
import sampling as SP
import sources as S
from chat import load
from train import pick_device


@torch.no_grad()
def score(model, ids: list[int] | np.ndarray, device: str, max_windows: int, batch: int = 16) -> tuple[float, int]:
    """Total nats over the scored tokens, and how many were scored."""
    T = model.cfg.block_size
    ids = np.asarray(ids, dtype=np.int64)
    if len(ids) < T + 1:
        return 0.0, 0
    starts = list(range(0, len(ids) - T - 1, T // 2))
    if len(starts) > max_windows:
        starts = sorted(random.Random(0).sample(starts, max_windows))
    sums, n = [], 0
    for i in range(0, len(starts), batch):
        s = starts[i : i + batch]
        x = torch.from_numpy(np.stack([ids[a : a + T] for a in s])).to(device)
        y = torch.from_numpy(np.stack([ids[a + 1 + T // 2 : a + 1 + T] for a in s])).to(device)
        logits = model.head(model.hidden(x)[:, T // 2 :])
        logp = torch.log_softmax(logits.float(), -1)
        nll = -logp.gather(-1, y[..., None]).squeeze(-1)
        sums.append(nll.sum())
        n += nll.numel()
        del logits, logp
    return (sum(torch.stack(sums).tolist()) if sums else 0.0), n


def report(name: str, model, tok, ids, n_chars: int, device: str, max_windows: int) -> dict:
    total, n = score(model, ids, device, max_windows)
    if not n:
        print(f"{name:28s} too short")
        return {}
    chars = n_chars * n / max(1, len(ids))  # chars covered by the scored tokens, assuming uniform density
    r = {"name": name, "tokens": len(ids), "nats_per_token": total / n, "bits_per_char": total / math.log(2) / chars,
         "chars_per_token": n_chars / max(1, len(ids))}
    print(f"{name:28s} {r['nats_per_token']:6.3f} nats/tok  {r['bits_per_char']:5.3f} bits/char  "
          f"({len(ids):,} tokens, {r['chars_per_token']:.2f} chars/tok)")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out", help="checkpoint dir (ckpt.pt)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--session", action="append", default=[], help="Claude Code .jsonl to score as a chat")
    ap.add_argument("--code", action="append", default=[], help="glob of code files to score as <|file|> docs")
    ap.add_argument("--max-files", type=int, default=200)
    ap.add_argument("--max-windows", type=int, default=400)
    ap.add_argument("--samples", type=int, default=0, help="also print N sampled replies (DRY sampler)")
    ap.add_argument("--gen", type=int, default=0,
                    help="generation eval: N held-out user turns, every sampler, repetition vs the real replies")
    ap.add_argument("--samplers", default="topk,reppen,minp,dry")
    ap.add_argument("--gen-tokens", type=int, default=160)
    ap.add_argument("--kv-cache", action="store_true", help="reuse attention keys and values during generation")
    args = ap.parse_args()

    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    print(f"{args.out}: iter {ckpt.get('iter')}, best val {ckpt.get('best_val', float('nan')):.3f}\n")
    results = []
    for group in ("chat", "code"):
        path = os.path.join(args.data, f"val_{group}.bin")
        if os.path.exists(path):
            ids = np.fromfile(path, dtype=np.uint16)
            n_chars = len(tok.decode(ids[:200_000].tolist(), skip_special_tokens=False)) * len(ids) / min(len(ids), 200_000)
            results.append(report(f"val {group}", model, tok, ids, int(n_chars), device, args.max_windows))
    for path in args.session:
        turns = P.merge_turns([(r, P.clean(t, 4000)) for r, t in S.load_claude_code_file(os.path.expanduser(path))])
        text = P.format_conversation(turns)
        results.append(report(f"session {os.path.basename(path)[:8]}", model, tok, tok.encode(text).ids, len(text),
                              device, args.max_windows))
    for pattern in args.code:
        files = sorted(glob.glob(os.path.expanduser(pattern), recursive=True))
        files = random.Random(0).sample(files, min(len(files), args.max_files))
        text = "".join(P.format_code_file(os.path.basename(os.path.dirname(f)), os.path.basename(f),
                                          open(f, encoding="utf-8", errors="replace").read()) for f in files)
        results.append(report(f"code {pattern[-26:]}", model, tok, tok.encode(text).ids, len(text), device,
                              args.max_windows))

    stops = {tok.token_to_id(P.END), tok.token_to_id(P.EOT)}
    if args.gen:
        gen_eval(model, tok, args, stops)
    if args.samples:
        from chat import pretty

        prompts = ["can we add a tool call tokenizer for the vr data", "why is the training loss flat",
                   "fix the grab release bug in the hand controller"][: args.samples]
        cfg = SP.SamplerConfig.preset("dry", breakers=stops)
        for p in prompts:
            ids = tok.encode(f"{P.USER}\n{p}{P.END}\n{P.ASSISTANT}\n").ids
            out = [t for t in SP.generate(model, ids, 160, cfg, stops, use_cache=args.kv_cache) if t not in stops]
            print(f"\n> {p}\n{pretty(tok.decode(out, skip_special_tokens=False)).strip()}")


def held_out_turns(tok, data: str, n: int) -> list[tuple[str, str]]:
    """(user message, real assistant reply) pairs from the val chat stream."""
    import re

    ids = np.fromfile(os.path.join(data, "val_chat.bin"), dtype=np.uint16)
    text = tok.decode(ids[:2_000_000].tolist(), skip_special_tokens=False)
    pat = re.compile(re.escape(P.USER) + r"\n(.{20,600}?)" + re.escape(P.END) + r"\n" + re.escape(P.ASSISTANT)
                     + r"\n(.{200,}?)" + re.escape(P.END), re.S)
    pairs = pat.findall(text)
    return random.Random(0).sample(pairs, min(n, len(pairs)))


def gen_eval(model, tok, args, stops):
    pairs = held_out_turns(tok, args.data, args.gen)
    torch.manual_seed(0)
    real = [SP.repetition_stats(tok.decode(tok.encode(r).ids[: args.gen_tokens])) for _, r in pairs]
    rows = {"real replies": real}
    for name in args.samplers.split(","):
        cfg = SP.SamplerConfig.preset(name, breakers=stops)
        stats = []
        for user, _ in pairs:
            ids = tok.encode(f"{P.USER}\n{user}{P.END}\n{P.ASSISTANT}\n").ids[-(model.cfg.block_size // 2):]
            out = [t for t in SP.generate(model, ids, args.gen_tokens, cfg, stops, use_cache=args.kv_cache)
                   if t not in stops]
            stats.append({**SP.repetition_stats(tok.decode(out)), "len": len(out)})
        rows[name] = stats
    print(f"\ngeneration eval: {len(pairs)} held-out user turns, up to {args.gen_tokens} tokens each")
    print(f"{'sampler':14s} {'rep4':>6s} {'loops':>6s} {'distinct2':>9s} {'avg len':>8s}")
    for name, st in rows.items():
        mean = lambda k: sum(float(x[k]) for x in st) / len(st)
        length = f"{mean('len'):8.0f}" if "len" in st[0] else f"{'':8s}"
        print(f"{name:14s} {mean('rep4'):6.3f} {mean('loop'):6.0%} {mean('distinct2'):9.3f} {length}")


if __name__ == "__main__":
    main()
