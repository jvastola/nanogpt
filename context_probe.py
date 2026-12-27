"""Does the same checkpoint predict held-out answers better with longer history?

Score identical answer positions near each window's end with full and cropped
inputs. Positive gains mean fewer bits per target with more preceding text.
Only aggregate metrics are printed. This probes teacher-forced prediction,
not whether the model can retrieve arbitrary facts from its context.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import chat_roles
from fixed_windows import fixed_windows, training_matches
from model import GPT, GPTConfig
from prepare import EOT


@torch.inference_mode()
def _bits(model, x, y, mask, device, batch_size):
    losses = []
    for start in range(0, len(x), batch_size):
        sl = slice(start, start + batch_size)
        # The final input position predicts the final target in either arm.
        states = model.hidden(torch.from_numpy(x[sl]).to(device))[:, -mask.shape[1]:]
        selected = states[torch.from_numpy(mask[sl]).to(device)]
        labels = torch.from_numpy(y[sl][mask[sl]]).to(device)
        losses.append(F.cross_entropy(model.head(selected).float(), labels, reduction="none"))
    return torch.cat(losses).cpu().numpy().astype(np.float64) / np.log(2)


def probe(model, batch, eot, train_paths, short, *, batch_size=4, device="cpu", reference=None):
    width = model.cfg.block_size
    if not 2 <= short < width or batch_size < 1 or batch.x.shape[1] != width:
        raise ValueError("require 2 <= short < native context, matching windows and a positive batch size")
    if eot is None or batch.documents is None or batch.detailed_roles is None:
        raise ValueError("need EOT and chat role labels")
    tail = min(32, short // 2)
    y = batch.y[:, -tail:]
    answer = batch.detailed_roles[:, -tail:] == chat_roles.ANSWER
    # Document IDs cover only the suffix. Check the entire added history too.
    inside = ~(batch.x == eot).any(axis=1) & (y[:, -1] != eot)
    keep = inside & batch.clean & answer.any(axis=1)
    eligible = np.flatnonzero(keep)
    if len(eligible):
        # The standard audit checks a whole half-window. Also check the shorter
        # tail actually used here, including any unscored roles in that tail.
        keep[eligible] &= ~training_matches(y[eligible], train_paths)
    if not keep.any():
        raise ValueError("no eligible single-document answer windows, try increasing --windows")

    x, y, mask = batch.x[keep], y[keep], answer[keep]
    docs = batch.documents[keep, -tail:][mask]
    unique, index, sizes = np.unique(docs, return_inverse=True, return_counts=True)
    digest = hashlib.sha256()
    for item in (x, y, mask, docs):
        digest.update(item.tobytes())
    result = dict(native_context=width, short_context=short, tail_positions=tail,
                  windows=len(keep), single_document_windows=int(inside.sum()),
                  kept_windows=len(x), answer_tokens=len(docs), documents=len(unique),
                  matched_sha256=digest.hexdigest())
    arms = [("short", model, x[:, -short:]), ("native", model, x)]
    if reference is not None:
        # Original weights with only the RoPE buffers extended. Do not save or deploy them.
        arms.extend([("base_short", reference, x[:, -short:]), ("base_extended", reference, x)])
    for name, network, inputs in arms:
        bits = _bits(network.to(device).eval(), inputs, y, mask, device, batch_size)
        if not np.isfinite(bits).all():
            raise ValueError("non-finite answer loss")
        result[name + "_bpt"] = float(bits.mean())
        result[name + "_doc_bpt"] = float((np.bincount(index, weights=bits) / sizes).mean())
    for suffix in ("_bpt", "_doc_bpt"):
        result["gain" + suffix] = result["short" + suffix] - result["native" + suffix]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--short", required=True, type=int, help="shorter input length, e.g. 256 for a 512 checkpoint")
    p.add_argument("--baseline", type=Path, help="also compare original weights at both history lengths")
    p.add_argument("--windows", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save", type=Path, help="also write a new JSON file")
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    if Tokenizer.from_str(ckpt["tokenizer"]).to_str() != tok.to_str():
        p.error("checkpoint and data tokenizer differ")
    cfg = GPTConfig(**ckpt["config"])
    if not 2 <= args.short < cfg.block_size or min(args.windows, args.batch_size) < 1:
        p.error("require 2 <= short < native context and positive windows and batch size")
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    reference = None
    if args.baseline:
        base = torch.load(args.baseline, map_location="cpu", weights_only=True, mmap=True)
        base_cfg = GPTConfig(**base["config"])
        if (base_cfg.block_size != args.short or replace(base_cfg, block_size=cfg.block_size) != cfg
                or Tokenizer.from_str(base["tokenizer"]).to_str() != tok.to_str()):
            p.error("baseline needs matching architecture, short context and tokenizer")
        reference = GPT(cfg)
        reference.load_state_dict(base["model"])
    batch = fixed_windows(str(args.data), ["chat"], cfg.block_size, args.windows)["chat"]
    result = probe(model, batch, tok.token_to_id(EOT), sorted(args.data.glob("train_*.bin")),
                   args.short, batch_size=args.batch_size, device=args.device, reference=reference)
    if args.baseline:
        result["base_step"] = base.get("iter")
    result.update(step=ckpt.get("iter"), tokenizer_sha256=hashlib.sha256(tok.to_str().encode()).hexdigest())
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("x", encoding="utf-8") as f:
            f.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
