"""Matched next-token vs latent prediction experiment on complete training tool calls or diffs.

    uv run python jepa.py --init out/ckpt.pt --data data-v3 --stream chat --mode true --out out-jepa-true

Repeat with token and shuffled, changing only --mode and --out. The in-sample
diagnostics check for collapse. Run agent_evals.py separately for held-out scores.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

import prepare as P
from compute_runtime import synchronize, validate_precision
from model import GPT, GPTConfig
from run_state import atomic_save
from train import pick_device


def pairs(data, stream, tok, block_size, limit):
    """Return unique, complete targets. Never search past the end of a training document."""
    chat = stream == "chat"
    tags = (P.TOOL_CALL, P.END_TOOL_CALL) if chat else (P.FILE, P.COMMIT)
    eot, marker, other = (tok.token_to_id(t) for t in (P.EOT, *tags))
    if None in (eot, marker, other):
        raise ValueError("JEPA needs a v2 tokenizer with tool or history markers")
    ids = np.memmap(Path(data) / f"train_{stream}.bin", mode="r", dtype=np.uint16)
    kept, seen = [], set()
    start = 0
    # Stop after the requested examples, without materializing the corpus on the host.
    chunk = 1 << 20
    for base in range(0, len(ids), chunk):
        for end in base + np.flatnonzero(ids[base:base + chunk] == eot):
            doc = ids[start:end]
            start = end + 1
            if not len(doc) or (not chat and (doc[0] != other or len(doc) > block_size + 1)):
                continue
            for i in np.flatnonzero(doc == marker):
                if i == 0:
                    continue
                body = doc[i + 1:i + block_size]  # leave space for the marker and prior context
                if chat:
                    stops = np.flatnonzero(body == other)
                    if not len(stops) or not stops[0]:
                        continue
                    body = body[:stops[0] + 1]
                    if marker in body or tok.token_to_id(P.END) in body:
                        continue
                if not len(body) or body.tobytes() in seen:
                    continue
                text = tok.decode(body.tolist(), skip_special_tokens=False)
                if P.CLIP_MARKER.search(text) or " chars of diff ...]" in text:
                    continue
                seen.add(body.tobytes())
                ctx = doc[max(0, i + len(body) - block_size):i + 1]
                kept.append((ctx.tolist(), body.tolist()))
                if len(kept) == limit:
                    return kept
                if not chat:
                    break
    return kept


def padded(rows, device):
    width = max(map(len, rows))
    return torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)


@torch.no_grad()
def frozen_targets(model, examples, args, device):
    """Encode each target alone with the initial GPT before the first student update."""
    with open(args.init, "rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    digest.update(b"jepa-mean-ln-v1")
    for _, target in examples:
        digest.update(np.asarray([len(target), *target], dtype="<u4").tobytes())
    path = Path(args.data) / ".jepa" / (digest.hexdigest() + ".pt")
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True), True
    model.eval()
    vectors = []
    for i in range(0, len(examples), args.batch_size):
        rows = [target for _, target in examples[i:i + args.batch_size]]
        x = padded(rows, device)
        valid = torch.arange(x.size(1), device=device)[None, :] < torch.tensor(list(map(len, rows)), device=device)[:, None]
        h = model.ln_f(model.hidden(x))
        vectors.append(F.normalize((h * valid[..., None]).sum(1), dim=-1).cpu())
    vectors = torch.cat(vectors)
    path.parent.mkdir(exist_ok=True)
    atomic_save(path, vectors)
    return vectors, False


def forward(model, examples, device):
    """One causal pass. Only positions predicting target tokens pay for the vocabulary head."""
    x = padded([prompt + target[:-1] for prompt, target in examples], device)
    h = model.hidden(x)
    ends = torch.tensor([len(p) - 1 for p, _ in examples], device=device)
    visible = h[torch.arange(len(examples), device=device), ends]
    states = torch.cat([row[len(p) - 1:len(p) - 1 + len(t)] for row, (p, t) in zip(h, examples)])
    labels = torch.tensor([token for _, target in examples for token in target], device=device)
    return F.cross_entropy(model.head(states), labels), visible


@torch.no_grad()
def diagnostics(model, predictor, examples, targets, device):
    """Use true targets for the retrieval check, even in the shuffled arm."""
    model.eval()
    rows = [p for p, _ in examples]
    h = model.hidden(padded(rows, device))
    labels = torch.arange(len(rows), device=device)
    ends = torch.tensor([len(p) - 1 for p in rows], device=device)
    pred = F.normalize(predictor(h[labels, ends]), dim=-1)
    truth = targets[:len(rows)].to(device)
    return dict(train_candidates=len(rows), train_retrieval_at_1=((pred @ truth.T).argmax(1) == labels).float().mean().item(),
                train_prediction_variance=pred.var(0).mean().item(), train_target_variance=truth.var(0).mean().item())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="out/ckpt.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data-v3")
    ap.add_argument("--device")
    ap.add_argument("--mode", required=True, choices=("token", "true", "shuffled"))
    ap.add_argument("--stream", default="chat", choices=("chat", "history"))
    ap.add_argument("--pairs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight", type=float, default=0.1)
    args = ap.parse_args(argv)
    if args.pairs < 2 or min(args.iters, args.batch_size) < 1 or args.weight < 0 or args.lr <= 0:
        ap.error("need at least two pairs, positive iters, batch size and learning rate, nonnegative weight")
    out = Path(args.out)
    if (out / "ckpt.pt").resolve() == Path(args.init).resolve():
        ap.error("use a separate output directory to preserve the starting checkpoint")
    started = time.perf_counter()
    device = pick_device(args.device)
    validate_precision(device, "fp32")
    torch.manual_seed(args.seed)
    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    tok = Tokenizer.from_file(str(Path(args.data) / "tokenizer.json"))
    if "tokenizer" in ckpt and Tokenizer.from_str(ckpt["tokenizer"]).to_str() != tok.to_str():
        ap.error("use the dataset encoded with the checkpoint tokenizer")
    cfg = GPTConfig(**ckpt["config"])
    cfg.dropout = 0.0
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    del ckpt
    model.to(device)
    examples = pairs(args.data, args.stream, tok, cfg.block_size, args.pairs)
    if len(examples) < 2:
        ap.error("need at least two distinct complete training targets fitting this context")
    count = len(examples)
    stats = dict(pairs=count, mode=args.mode, cache_hit=False, cache_seconds=0.0)
    predictor = None
    if args.mode != "token":
        start = time.perf_counter()
        targets, stats["cache_hit"] = frozen_targets(model, examples, args, device)
        stats["cache_seconds"] = time.perf_counter() - start
        d = cfg.n_embd
        predictor = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)).to(device)
    # A random cycle guarantees that no example keeps its own target vector.
    rng = random.Random(args.seed)
    order = rng.sample(range(count), count)
    shifted = dict(zip(order, order[1:] + order[:1]))
    params = list(model.parameters()) + (list(predictor.parameters()) if predictor else [])
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95))
    model.train()
    synchronize(device)
    start = time.perf_counter()
    for _ in range(args.iters):
        ids = rng.sample(range(count), min(count, args.batch_size))
        token_loss, visible = forward(model, [examples[i] for i in ids], device)
        loss = token_loss
        if predictor:
            labels = [shifted[i] for i in ids] if args.mode == "shuffled" else ids
            aux = (1 - F.cosine_similarity(predictor(visible), targets[labels].to(device))).mean()
            loss = token_loss + args.weight * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    synchronize(device)
    stats.update(train_seconds=time.perf_counter() - start, last_token_loss=token_loss.item())
    if not math.isfinite(loss.item()):
        raise RuntimeError("non-finite JEPA loss")
    record = dict(config=asdict(cfg), tokenizer=tok.to_str(), model=model.state_dict(),
                  args=vars(args), iter=args.iters, best_val=float("nan"))  # no validation in this experiment
    if predictor:
        stats["last_aux_loss"] = aux.item()
        stats.update(diagnostics(model, predictor, [examples[i] for i in range(min(count, 64))], targets, device))
        record["predictor"] = predictor.state_dict()
    out.mkdir(parents=True, exist_ok=True)
    atomic_save(out / "ckpt.pt", record)
    stats["total_seconds"] = time.perf_counter() - started
    atomic_save(out / "jepa.json", stats)
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
