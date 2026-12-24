"""Score complete tool-use episodes on synthetic, in-memory tasks. No shell or live repository.

    python agent_tasks.py --out out-v3 --split dev --per-kind 8
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import dataclass

import torch

import prepare as P
from chat import load
from model import KVCache
from train import pick_device


MAX_TOKENS = 48  # per assistant turn, including the stop marker
TOOL = "Tool: exec_command with cmd: cat FILE."
CALL = re.compile(re.escape(P.TOOL_CALL) + r"exec_command\ncmd: cat ([a-z0-9]+\.txt)" +
                  re.escape(P.END_TOOL_CALL))


@dataclass(frozen=True)
class Task:
    kind: str
    prompt: str
    files: dict[str, str]
    reads: tuple[str, ...]
    answer: str


def fixtures(split, per_kind):
    """Stable cases across checkpoint comparisons. Increasing the count preserves the prefix."""
    for i in range(per_kind):
        rng = random.Random(f"agent-v1-{split}-{i}")
        copy, direct, follow = rng.sample(range(100000, 1000000), 3)
        src, index, target = [f"f{n}.txt" for n in rng.sample(range(1000, 10000), 3)]
        yield Task("no_tool", f"Reply with {copy} only. Use no tools.", {}, (), str(copy))
        yield Task("lookup", f"Read {src}. Reply with its code only. {TOOL}",
                   {src: str(direct)}, (src,), str(direct))
        yield Task("follow", f"Read {index}, then the file it names. Reply with its code only. {TOOL}",
                   {index: target, target: str(follow)}, (index, target), str(follow))


def episode(task, reply):
    """Only an exact tool message can access a fixture. Require ordered evidence before credit."""
    text = f"{P.USER}\n{task.prompt}{P.END}\n{P.ASSISTANT}\n"
    for step in range(len(task.reads) + 1):
        piece = reply(text)
        if piece is None:
            return "limit"
        if piece.endswith(P.END):
            if step != len(task.reads):
                return "missing_evidence"
            return "pass" if piece.removesuffix(P.END).strip() == task.answer else "wrong_answer"
        call = CALL.fullmatch(piece)
        if not call:
            return "invalid_call"
        if step == len(task.reads):
            return "extra_call"
        if call[1] != task.reads[step]:
            return "wrong_file"
        result = task.files[call[1]]
        text += f"{piece}{P.END}\n{P.TOOL}\n{result}{P.END}\n{P.ASSISTANT}\n"


def greedy_policy(model, tok):
    markers = (P.USER, P.ASSISTANT, P.END, P.EOT, P.TOOL, P.TOOL_CALL, P.END_TOOL_CALL)
    if any(tok.token_to_id(m) is None for m in markers):
        raise ValueError("Checkpoint needs a Nanochat tokenizer with tool markers")
    stop = {tok.token_to_id(m) for m in (P.END, P.EOT, P.END_TOOL_CALL)}
    device = next(model.parameters()).device

    @torch.inference_mode()
    def reply(text):
        ids = tok.encode(text).ids
        capacity = model.cfg.block_size
        if len(ids) > capacity:
            return None
        x = torch.tensor([ids], device=device)
        cache = KVCache(capacity)
        tokens = []
        for _ in range(min(MAX_TOKENS, capacity - len(ids) + 1)):
            x = model.decode_logits(x, cache)[:, -1].argmax(-1, keepdim=True)
            tokens.append(x.item())
            if tokens[-1] in stop:
                return tok.decode(tokens, skip_special_tokens=False)
        return None

    return reply


def evaluate(reply, split, per_kind):
    counts = {}
    for task in fixtures(split, per_kind):
        outcome = episode(task, reply)
        counts.setdefault(task.kind, Counter())[outcome] += 1
    passed = sum(c["pass"] for c in counts.values())
    total = sum(c.total() for c in counts.values())
    return dict(split=split, passed=passed, total=total, success=passed / total, outcomes=counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Nanochat checkpoint directory")
    ap.add_argument("--data", default="data-v3", help="fallback tokenizer directory for older checkpoints")
    ap.add_argument("--device", choices=("cpu", "mps", "cuda"))
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--per-kind", type=int, default=8)
    args = ap.parse_args()
    if not 1 <= args.per_kind <= 100:
        ap.error("--per-kind must be in 1..100")
    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    scores = evaluate(greedy_policy(model, tok), args.split, args.per_kind)
    print(json.dumps(dict(scores, checkpoint=args.out, iteration=ckpt.get("iter"), device=device,
                          max_tokens_per_turn=MAX_TOKENS), indent=2))


if __name__ == "__main__":
    main()
