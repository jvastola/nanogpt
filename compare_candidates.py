"""Check generated episodes and answer retention against a common development baseline.

The first checkpoint is the reference. Uses the same tokenizer and exact scoring
positions for every model. Extra training roots are also screened for suffix overlap.
This command never loads the synthetic test split or promotes a model.
"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import ablate
import chat_roles
from fixed_windows import fixed_windows, training_matches
from model import GPT, GPTConfig
from run_state import atomic_save
import sequence_eval


def common_windows(data, others, width, count, tok):
    source = fixed_windows(str(data), ["chat"], width, count)["chat"]
    keep = source.clean.copy()
    for root in others:
        if Tokenizer.from_file(str(root / "tokenizer.json")).to_str() != tok.to_str():
            raise ValueError("different tokenizer in overlap audit")
        keep &= ~training_matches(source.y, sorted(root.glob("train_*.bin")))
    if not keep.any():
        raise ValueError("no common validation suffixes survived overlap screening")
    if source.documents is None:
        raise ValueError("document identifiers require a tokenizer with EOT")
    # fixed_windows is cached. Never mutate masks used by other evaluations.
    return replace(source, clean=keep)


@torch.no_grad()
def answer_metrics(model, batch, device, batch_size=8):
    """Keep full attention context, projecting only clean answer targets in the scored suffix."""
    model.eval()
    mask = batch.clean[:, None] & (batch.detailed_roles == chat_roles.ANSWER)
    rows = np.flatnonzero(mask.any(axis=1))
    out = {"clean_chat_answer_tokens": int(mask.sum())}
    if not len(rows):
        return out
    width = model.cfg.block_size
    losses = []
    for start in range(0, len(rows), batch_size):
        selected = rows[start:start + batch_size]
        r, col = np.nonzero(mask[selected])
        # y[:, 0] is predicted by the hidden state at width // 2, even for odd widths.
        positions = torch.from_numpy(r * width + width // 2 + col).to(device)
        x = torch.from_numpy(batch.x[selected]).to(device)
        y = torch.from_numpy(batch.y[selected[r], col]).to(device)
        h = model.hidden(x).flatten(0, 1).index_select(0, positions)
        losses.append(F.cross_entropy(model.head(h).float(), y, reduction="none"))

    # Preserve Windows.scores row-major ordering and give each document one vote,
    # including documents whose answers span several windows or minibatches.
    bits = torch.cat(losses).cpu().numpy().astype(np.float64) / np.log(2)
    _, doc, counts = np.unique(batch.documents[mask], return_inverse=True, return_counts=True)
    out["clean_chat_answer_bpt"] = float(bits.mean())
    out["clean_chat_answer_docs"] = len(counts)
    out["clean_chat_answer_doc_bpt"] = float(np.mean(np.bincount(doc, weights=bits) / counts))
    return out


def decision(base, candidate):
    if candidate["episodes"]["cases_sha256"] != base["episodes"]["cases_sha256"]:
        raise ValueError("different task cases")
    failures = []
    if candidate["episodes"]["passed"] <= base["episodes"]["passed"]:
        failures.append("no increase in passed episodes")
    for suite in ("transfer", "frontier"):
        if suite not in base and suite not in candidate:
            continue
        if (suite not in base or suite not in candidate or
                base[suite]["cases_sha256"] != candidate[suite]["cases_sha256"] or
                base[suite]["max_tokens_per_episode"] != candidate[suite]["max_tokens_per_episode"]):
            raise ValueError(f"different {suite} cases or generation budget")
        if candidate[suite]["passed"] <= base[suite]["passed"]:
            failures.append(f"no increase in passed {suite} episodes")
    for k in ("clean_chat_answer_bpt", "clean_chat_answer_doc_bpt"):
        if k not in candidate["metrics"] or k not in base["metrics"]:
            failures.append("insufficient data for " + k)
        elif not candidate["metrics"][k] <= base["metrics"][k]:
            failures.append("regression in " + k)
    return {"eligible_for_review": not failures, "reasons": failures}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--exclude-train", type=Path, action="append", default=[])
    p.add_argument("--windows", type=int, default=2048)
    p.add_argument("--context", type=int,
                   help="cap scoring and decoding to a shared length supported by every checkpoint")
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--transfer-count", type=int, default=0,
                   help="also require more transfer successes, in blocks of 24")
    p.add_argument("--transfer-seed", type=int, default=1337)
    p.add_argument("--frontier", action="store_true", help="also require gains on the frozen 48 skill-level cases")
    p.add_argument("--answers-only", action="store_true",
                   help="limit retention metrics to clean answer tokens, still scoring dev episodes and eligibility")
    p.add_argument("--device", default="cpu")
    p.add_argument("--save", type=Path, required=True)
    args = p.parse_args()
    if args.context is not None and args.context < 2:
        p.error("--context must be at least two tokens")
    if not 0 <= args.transfer_count <= 2400 or args.transfer_count % 24:
        p.error("use 0 or a multiple of 24 up to 2400 for --transfer-count")
    if args.windows < 1 or args.count < 12 or args.count % 12:
        p.error("use positive windows and a positive multiple of 12 episodes")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    rows = []
    report = dict(tokenizer_sha256=hashlib.sha256(tok.to_str().encode()).hexdigest(),
                  data=str(args.data), extra_train=list(map(str, args.exclude_train)), models=rows)
    if args.answers_only:
        report["answers_only"] = True
    args.save.parent.mkdir(parents=True, exist_ok=True)
    for path in args.checkpoints:
        ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if Tokenizer.from_str(ckpt["tokenizer"]).to_str() != tok.to_str():
            raise ValueError("different checkpoint tokenizer, compare on retokenized raw text instead")
        cfg = GPTConfig(**ckpt["config"])
        native_context = cfg.block_size
        if args.context is not None:
            if args.context > native_context:
                raise ValueError(f"requested context {args.context} exceeds {native_context} for {path}")
            # RoPE tables are non-persistent. Rebuilding their prefix also caps
            # the KV cache and assistant turns to the same length as the loss audit.
            cfg = replace(cfg, block_size=args.context)
        if not rows:
            width = cfg.block_size
            batch = common_windows(args.data, args.exclude_train, width, args.windows, tok)
            digest = hashlib.sha256(batch.x[batch.clean].tobytes())
            digest.update(batch.y[batch.clean].tobytes())
            report.update(context=width, windows=len(batch.y), kept=int(batch.clean.sum()),
                          matched_sha256=digest.hexdigest())
        elif cfg.block_size != width:
            raise ValueError("checkpoint context differs from reference")
        model = GPT(cfg)
        model.load_state_dict(ckpt["model"])
        model.to(args.device).eval()
        if args.answers_only:
            metrics = answer_metrics(model, batch, args.device)
        else:
            metrics = ablate.evaluate_model(model, args.data, ["chat"], args.windows, args.device,
                                            batch_size=8, prepared={"chat": batch})
        policy = sequence_eval.greedy_policy(model, tok)
        episodes = sequence_eval.evaluate(policy, "dev", args.count, 1337, 64)
        row = dict(path=str(path), step=ckpt["iter"], native_context=native_context,
                   params=model.num_params(), metrics=metrics, episodes=episodes)
        if args.transfer_count:
            import transfer_eval
            row["transfer"] = transfer_eval.evaluate(policy, args.transfer_count, args.transfer_seed, 64)
            print(path, "transfer", row["transfer"]["passed"], "/", args.transfer_count, flush=True)
        if args.frontier:
            import frontier_eval
            row["frontier"] = frontier_eval.evaluate(policy)
            print(path, "frontier", row["frontier"]["passed"], "/", row["frontier"]["total"], flush=True)
        if rows:
            row["comparison"] = decision(rows[0], row)
        rows.append(row)
        print(path, episodes["passed"], "/", episodes["total"], "answer bits/token",
              metrics.get("clean_chat_answer_bpt"), "document average", metrics.get("clean_chat_answer_doc_bpt"),
              row.get("comparison", "reference"), flush=True)
        del model, ckpt
    atomic_save(args.save, report)


if __name__ == "__main__":
    main()
