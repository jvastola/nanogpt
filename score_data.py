"""Score every training document with a trained model: data cleaning with the model's own loss.

    uv run python score_data.py --out out-remote --data data          # -> data/doc_scores.jsonl + summary

Per document: mean loss (nats/token) over up to --max-tokens tokens, plus the share of its tokens the model
predicts almost perfectly (loss < 0.05). The extremes are what to look at:
  - highest loss: noise the model can't learn from (logs, hashes, base64, garbled exports), or genuinely
    new material. Read the examples before dropping anything.
  - near-zero loss with a high "memorized" share: boilerplate repeated across the corpus (license headers,
    generated files, the same pasted prompt). Downweighting these frees capacity.
prepare.py --drop-docs data/doc_scores.jsonl --drop-loss-above X --drop-memorized-above Y applies a cut
(not yet implemented: decide the thresholds from the examples this prints first).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import prepare as P
from chat import load
from train import pick_device


@torch.no_grad()
def score_docs(model, ids: np.ndarray, eot: int, max_tokens: int, device: str, batch: int = 32,
               *, head_chunk_size: int = 0):
    T = model.cfg.block_size
    cuts = np.flatnonzero(ids == eot) + 1
    starts = np.concatenate([[0], cuts[:-1]])
    jobs = []  # (doc index, window start, window end)
    for d, (a, b) in enumerate(zip(starts, cuts)):
        b = min(b, a + max_tokens)
        for w in range(a, b - 1, T):
            if w + 2 <= b:
                jobs.append((d, w, min(w + T + 1, b)))
    loss_sum = np.zeros(len(starts))
    n_tok = np.zeros(len(starts))
    memo = np.zeros(len(starts))
    for i in range(0, len(jobs), batch):
        part = jobs[i : i + batch]
        L = max(e - s for _, s, e in part) - 1
        x = torch.zeros(len(part), L, dtype=torch.long)
        y = torch.full((len(part), L), -1, dtype=torch.long)
        for j, (_, s, e) in enumerate(part):
            seg = torch.from_numpy(ids[s:e].astype(np.int64))
            x[j, : len(seg) - 1] = seg[:-1]
            y[j, : len(seg) - 1] = seg[1:]
        # Gather valid rows before projection. Padding never enters the head.
        valid = (y.flatten() != -1).nonzero().flatten()
        states = model.hidden(x.to(device)).flatten(0, 1).index_select(0, valid.to(device))
        labels = y.flatten().index_select(0, valid).to(device)
        chunk = head_chunk_size or labels.numel()
        loss = torch.cat([F.cross_entropy(model.head(h), t, reduction="none")
                          for h, t in zip(states.split(chunk), labels.split(chunk))]).cpu()
        lengths = [e - s - 1 for _, s, e in part]
        for (d, _, _), lj in zip(part, loss.split(lengths)):
            loss_sum[d] += lj.sum().item()
            n_tok[d] += lj.numel()
            memo[d] += (lj < 0.05).sum().item()
    return starts, cuts, loss_sum / np.maximum(n_tok, 1), memo / np.maximum(n_tok, 1), n_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--streams", default="chat,code")
    ap.add_argument("--max-tokens", type=int, default=1024, help="score at most this many tokens per document")
    ap.add_argument("--head-chunk-size", type=int, default=0, help="maximum rows per vocabulary projection (0 disables)")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()
    if args.head_chunk_size < 0:
        ap.error("--head-chunk-size must be nonnegative")

    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    eot = tok.token_to_id(P.EOT)
    path_out = os.path.join(args.data, "doc_scores.jsonl")
    with open(path_out, "w") as f:
        for stream in args.streams.split(","):
            ids = np.fromfile(os.path.join(args.data, f"train_{stream}.bin"), dtype=np.uint16)
            starts, cuts, loss, memo, n = score_docs(model, ids, eot, args.max_tokens, device,
                                                   head_chunk_size=args.head_chunk_size)
            ok = n > 16
            q = np.percentile(loss[ok], [1, 5, 25, 50, 75, 95, 99])
            print(f"\n{stream}: {ok.sum():,} docs scored. mean loss percentiles 1/5/25/50/75/95/99: "
                  + " ".join(f"{v:.2f}" for v in q))
            print(f"  docs with >50% memorized tokens: {(memo[ok] > 0.5).sum():,} "
                  f"({(n[ok][memo[ok] > 0.5]).sum() / n[ok].sum():.1%} of scored tokens)")
            order = np.argsort(loss)
            for label, idx in (("HIGHEST loss", order[::-1]), ("LOWEST loss", order)):
                print(f"  {label}:")
                shown = 0
                for d in idx:
                    if not ok[d] or shown >= args.examples:
                        continue
                    shown += 1
                    text = tok.decode(ids[starts[d] : min(cuts[d], starts[d] + 60)].tolist())
                    print(f"    loss {loss[d]:5.2f} memo {memo[d]:4.0%} {int(n[d]):5d} tok  "
                          f"{text[:110]!r}")
            for d in range(len(starts)):
                f.write(json.dumps({"stream": stream, "doc": d, "start": int(starts[d]), "end": int(cuts[d]),
                                    "loss": round(float(loss[d]), 4), "memorized": round(float(memo[d]), 4),
                                    "scored_tokens": int(n[d])}) + "\n")
    print(f"\nwrote {path_out}")


if __name__ == "__main__":
    main()
