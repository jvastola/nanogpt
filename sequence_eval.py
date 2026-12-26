"""Greedy first-attempt sequence scores for scratch GPT. No commands are executed.

    python sequence_eval.py --checkpoint out-agent-pilot/ckpt.pt --split dev --count 48

A score of one requires the complete sequence of exact calls, evidence and
the final answer. The token cap is shared across the entire episode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, KVCache
from prepare import ASSISTANT, END, END_TOOL_CALL, EOT, TOOL, TOOL_CALL, USER
from train import pick_device
from verified_tasks import cases, turns

CALL = re.compile(re.escape(TOOL_CALL) + r"exec_command\ncmd: cat (f[0-9]{6}\.txt)" +
                  re.escape(END_TOOL_CALL + END))


@dataclass(frozen=True)
class Reply:
    text: str
    tokens: int
    status: str  # end, invalid_stop, invalid_marker, limit or context


def greedy_policy(model, tok):
    """Decode real tokens until an assistant stop, preserving the entire visible transcript."""
    device = next(model.parameters()).device
    capacity = model.cfg.block_size
    markers = {m: tok.token_to_id(m) for m in (USER, ASSISTANT, END, EOT, TOOL, TOOL_CALL, END_TOOL_CALL)}
    if any(t is None or tok.encode(m).ids != [t] for m, t in markers.items()):
        raise ValueError("Expected atomic chat and tool markers")
    if tok.get_vocab_size() != model.cfg.vocab_size:
        raise ValueError("Tokenizer and model vocabulary sizes differ")

    @torch.inference_mode()
    def reply(prompt, budget):
        ids = tok.encode(prompt).ids
        space = capacity - len(ids) + 1
        if space < 1:
            return Reply("", 0, "context")
        x = torch.tensor([ids], device=device)
        cache = KVCache(capacity)
        tokens = []
        for _ in range(min(budget, space)):
            logits = model.decode_logits(x, cache)[:, -1]
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite generation logits")
            x = logits.argmax(-1, keepdim=True)
            tokens.append(x.item())
            if tokens[-1] == markers[EOT]:
                return Reply("", len(tokens), "invalid_stop")
            if tokens[-1] == markers[END]:
                text = tok.decode(tokens, skip_special_tokens=False)
                # Reject lookalike control markers assembled from ordinary byte tokens.
                if any(text.count(m) != tokens.count(t) for m, t in markers.items()):
                    return Reply("", len(tokens), "invalid_marker")
                return Reply(text, len(tokens), "end")
        return Reply("", len(tokens), "limit" if budget <= space else "context")

    return reply


def episode(case, reply, max_tokens):
    """Only provide the next observation after an exact match to the expected call."""
    counts = Counter()
    for row in turns(case):
        remaining = max_tokens - counts["tokens"]
        if not remaining:
            return "limit", counts
        got = reply(row["prompt"], remaining)
        if got.status not in ("end", "invalid_stop", "invalid_marker", "limit", "context"):
            raise ValueError("Unrecognized generation stop reason")
        if not 0 <= got.tokens <= remaining or (got.tokens == 0 and got.status != "context"):
            raise ValueError("Invalid generated-token count")
        counts["turns"] += 1
        counts["tokens"] += got.tokens
        if got.status != "end":
            return got.status, counts
        if not got.text.endswith(END) or got.text.count(END) != 1:
            return "invalid_stop", counts
        counts["stops"] += 1
        if got.text != row["completion"]:
            if CALL.fullmatch(got.text):
                return ("wrong_file" if row["kind"] == "action" else "extra_call"), counts
            if TOOL_CALL in got.text or END_TOOL_CALL in got.text:
                return "invalid_call", counts
            return ("missing_evidence" if row["kind"] == "action" else "wrong_answer"), counts
        if row["kind"] == "action":
            counts["correct_calls"] += 1
    return "pass", counts


def evaluate(reply, split="dev", count=48, seed=1337, max_tokens=64):
    if split not in ("dev", "test") or max_tokens < 1:
        raise ValueError("Use dev or test with a positive episode budget")
    digest = hashlib.sha256()
    by_kind, by_family = {}, {}
    totals, outcomes = Counter(), Counter()
    for case in cases(split, count, seed):
        digest.update(json.dumps(asdict(case), sort_keys=True).encode() + b"\n")
        outcome, stats = episode(case, reply, max_tokens)
        totals.update(stats)
        totals["required_calls"] += len(case.reads)
        outcomes[outcome] += 1
        by_family.setdefault(case.family, Counter())[outcome] += 1
        by_kind.setdefault(case.kind, Counter())[outcome] += 1
    return dict(split=split, seed=seed, cases_sha256=digest.hexdigest(), max_tokens_per_episode=max_tokens,
                total=count, passed=outcomes["pass"], success=outcomes["pass"] / count,
                generated_tokens=totals["tokens"], turns=totals["turns"], stopped_turns=totals["stops"],
                correct_calls=totals["correct_calls"], required_calls=totals["required_calls"],
                outcomes=outcomes, by_kind=by_kind, by_family=by_family)


def load_policy(checkpoint, device):
    """Load the same single-attempt decoder for development and interactive simulation."""
    ckpt = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if not ckpt.get("tokenizer"):
        raise ValueError("Use a checkpoint with its own embedded tokenizer")
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    info = dict(device=device, checkpoint=str(checkpoint), iteration=ckpt.get("iter"),
                tokenizer_sha256=hashlib.sha256(tok.to_str().encode()).hexdigest())
    return greedy_policy(model.to(device).eval(), tok), info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--count", type=int, default=48, help="total episodes, use multiples of 12 for balance")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-tokens", type=int, default=64, help="per episode, including all assistant stops")
    args = parser.parse_args()
    device = pick_device(args.device)
    reply, info = load_policy(args.checkpoint, device)
    start = time.perf_counter()
    result = evaluate(reply, args.split, args.count, args.seed, args.max_tokens)
    result.update(elapsed_seconds=time.perf_counter() - start, **info)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
