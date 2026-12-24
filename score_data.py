"""Score every training document with a trained model: data cleaning with the model's own loss.

    uv run python score_data.py --out out-remote --data data --batch-size 32 --bucket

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


def _window_batches(starts, n_tok, width, batch, bucket):
    """Map a range of window IDs to (document, first token, targets) without a per-window job list."""
    counts = (n_tok + width - 1) // width
    ends = counts.cumsum()
    total = int(ends[-1]) if len(ends) else 0
    tile = batch * 32
    for first in range(0, total, tile):
        window = np.arange(first, min(first + tile, total))
        doc = ends.searchsorted(window, side="right")
        offset = (window - (ends[doc] - counts[doc])) * width
        lengths = np.minimum(n_tok[doc] - offset, width)
        positions = starts[doc] + offset
        if bucket:
            order = lengths.argsort(kind="stable")
            doc, positions, lengths = doc[order], positions[order], lengths[order]
        for i in range(0, len(window), batch):
            yield doc[i:i+batch], positions[i:i+batch], lengths[i:i+batch]


def _pack(ids, positions, lengths):
    """Right-pad inputs for causal attention. Only valid targets enter the vocabulary head."""
    col = np.arange(lengths.max())
    valid = col < lengths[:, None]
    rows = np.flatnonzero(valid)
    indices = (positions[:, None] + col).ravel()[rows]
    x = np.zeros(valid.shape, dtype=np.int64)
    x.ravel()[rows] = ids[indices]
    labels = ids[indices + 1].astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(rows), torch.from_numpy(labels)


@torch.no_grad()
def score_docs(model, ids: np.ndarray, eot: int, max_tokens: int, device: str, batch: int = 32,
               *, head_chunk_size: int = 0, bucket: bool = False):
    if batch < 1 or max_tokens < 1 or head_chunk_size < 0:
        raise ValueError("batch and max_tokens must be positive and head_chunk_size nonnegative")
    # Bound temporary equality masks even when the token file exceeds memory.
    stride = 8 * 1024**2
    cuts = np.concatenate([np.flatnonzero(ids[i:i+stride] == eot) + (i + 1)
                           for i in range(0, max(1, len(ids)), stride)])
    starts = np.empty_like(cuts)
    starts[:1], starts[1:] = 0, cuts[:-1]
    n_tok = np.minimum(cuts - starts, max_tokens) - 1
    loss_sum = np.zeros(len(starts))
    memo = np.zeros(len(starts))
    for docs, positions, lengths in _window_batches(starts, n_tok, model.cfg.block_size, batch, bucket):
        x, valid, labels = _pack(ids, positions, lengths)
        states = model.hidden(x.to(device)).flatten(0, 1).index_select(0, valid.to(device))
        labels = labels.to(device)
        chunk = head_chunk_size or labels.numel()
        loss = torch.cat([F.cross_entropy(model.head(h), t, reduction="none")
                          for h, t in zip(states.split(chunk), labels.split(chunk))]).float().cpu().numpy()
        # Segmented reductions. Several windows of the same document can share a batch.
        offsets = lengths.cumsum() - lengths
        np.add.at(loss_sum, docs, np.add.reduceat(loss, offsets, dtype=np.float64))
        np.add.at(memo, docs, np.add.reduceat(loss < 0.05, offsets))
    return starts, cuts, loss_sum / np.maximum(n_tok, 1), memo / np.maximum(n_tok, 1), n_tok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--streams", default="chat,code")
    ap.add_argument("--max-tokens", type=int, default=1024, help="score at most this many tokens per document")
    ap.add_argument("--batch-size", type=int, default=32, help="windows scored in parallel")
    ap.add_argument("--bucket", action="store_true", help="group similar window lengths to reduce padding")
    ap.add_argument("--head-chunk-size", type=int, default=0, help="maximum rows per vocabulary projection (0 disables)")
    ap.add_argument("--examples", type=int, default=6)
    args = ap.parse_args()
    if args.head_chunk_size < 0:
        ap.error("--head-chunk-size must be nonnegative")
    if args.batch_size < 1 or args.max_tokens < 1:
        ap.error("--batch-size and --max-tokens must be positive")

    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    eot = tok.token_to_id(P.EOT)
    path_out = os.path.join(args.data, "doc_scores.jsonl")
    with open(path_out, "w") as f:
        for stream in args.streams.split(","):
            path = os.path.join(args.data, f"train_{stream}.bin")
            if not os.path.getsize(path):
                print(f"{stream}: empty stream")
                continue
            ids = np.memmap(path, mode="r", dtype=np.uint16)
            starts, cuts, loss, memo, n = score_docs(model, ids, eot, args.max_tokens, device,
                                                   batch=args.batch_size, bucket=args.bucket,
                                                   head_chunk_size=args.head_chunk_size)
            ok = n > 16
            if ok.any():
                q = np.percentile(loss[ok], [1, 5, 25, 50, 75, 95, 99])
                print(f"\n{stream}: {ok.sum():,} docs scored. mean loss percentiles 1/5/25/50/75/95/99: "
                      + " ".join(f"{v:.2f}" for v in q))
                print(f"  docs with >50% memorized tokens: {(memo[ok] > 0.5).sum():,} "
                      f"({(n[ok][memo[ok] > 0.5]).sum() / n[ok].sum():.1%} of scored tokens)")
            else:
                print(f"{stream}: no documents with more than 16 scored tokens")
            order = np.flatnonzero(ok)[np.argsort(loss[ok])]
            for label, idx in (("HIGHEST loss", order[::-1]), ("LOWEST loss", order)):
                print(f"  {label}:")
                for d in idx[:args.examples]:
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
