"""Measure binary reward variation on training episodes, without updating weights.

    python rollout_probe.py --checkpoint out-next/air-mixed-16k/last.pt --count 48 --k 4

Pass@1 estimates single-draw success using all attempts. Pass@k is the fraction
of groups with at least one verified success. A nonconstant group contains both
success and failure, a prerequisite for within-group binary reward comparisons.
These are training diagnostics. No held-out cases or real tools are used.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
import sequence_eval
import verified_tasks


class SampledLogits(torch.nn.Module):
    """Gumbel-max gives categorical draws via the existing strict argmax decoder."""

    def __init__(self, model, temperature, seed):
        super().__init__()
        if not 0 < temperature < math.inf:
            raise ValueError("Temperature must be positive and finite")
        if model.training or next(model.parameters()).device.type != "cpu":
            raise ValueError("Use a CPU model in evaluation mode")
        self.model, self.cfg = model, model.cfg
        self.temperature = temperature
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def decode_logits(self, x, cache):
        logits = self.model.decode_logits(x, cache).float()
        # If E ~ Exp(1), then -log(E) is standard Gumbel noise. Subtracting
        # temperature * log(E) avoids division by small temperatures.
        noise = torch.empty_like(logits).exponential_(generator=self.rng)
        return logits - self.temperature * noise.log()


def _summary(histogram, outcomes, stats, k):
    groups = sum(histogram.values())
    attempts = groups * k
    return {
        "groups": groups, "attempts": attempts, "passed": outcomes["pass"],
        "pass_at_1": outcomes["pass"] / attempts,
        "pass_at_k": (groups - histogram[0]) / groups,
        "nonconstant_groups": groups - histogram[0] - histogram[k],
        "groups_by_success_count": [histogram[n] for n in range(k + 1)],
        "generated_tokens": stats["tokens"], "turns": stats["turns"],
        "stopped_turns": stats["stops"], "correct_calls": stats["correct_calls"],
        "required_calls": stats["required_calls"], "outcomes": dict(sorted(outcomes.items())),
    }


def probe(policy_factory, count=48, k=4, seed=1337, data_seed=1401, max_tokens=64):
    """Use fresh RNG state for each attempt, continuous across that episode's turns."""
    if count < 1 or count % len(verified_tasks.ALL):
        raise ValueError(f"Use a positive multiple of {len(verified_tasks.ALL)} training cases")
    if k < 2 or max_tokens < 1:
        raise ValueError("Need k >= 2 and a positive per-episode budget")
    digest = hashlib.sha256()
    totals = Counter(), Counter(), Counter()
    families = {}
    for case in verified_tasks.cases("train", count, data_seed):
        digest.update(json.dumps(asdict(case), sort_keys=True).encode() + b"\n")
        family = families.setdefault(case.family, (Counter(), Counter(), Counter()))
        outcomes, stats = Counter(), Counter()
        for draw in range(k):
            key = f"{seed}:{case.id}:{draw}".encode()
            draw_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
            policy = policy_factory(draw_seed)
            outcome, counters = sequence_eval.episode(case, policy, max_tokens)
            outcomes[outcome] += 1
            stats.update(counters)
            stats["required_calls"] += len(case.reads)
        for hist, reasons, counts in (family, totals):
            hist[outcomes["pass"]] += 1
            reasons.update(outcomes)
            counts.update(stats)
    return dict(split="train", seed=seed, data_seed=data_seed, cases_sha256=digest.hexdigest(),
                k=k, max_tokens_per_episode=max_tokens, token_budget=count * k * max_tokens,
                **_summary(*totals, k),
                by_family={name: _summary(*v, k) for name, v in families.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--count", type=int, default=48, help="Number of training cases, a multiple of 12")
    p.add_argument("--k", type=int, default=4, help="Independent attempts per case")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=64, help="Shared across turns of each attempt")
    p.add_argument("--seed", type=int, default=1337, help="Sampling seed")
    p.add_argument("--data-seed", type=int, default=1401, help="Training case seed, distinct from default SFT")
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)

    def policy_factory(seed):
        return sequence_eval.greedy_policy(SampledLogits(model, args.temperature, seed), tok)

    result = probe(policy_factory, args.count, args.k, args.seed, args.data_seed, args.max_tokens)
    result.update(temperature=args.temperature, device="cpu", iteration=ckpt.get("iter"),
                  tokenizer_sha256=hashlib.sha256(tok.to_str().encode()).hexdigest())
    with args.checkpoint.open("rb") as f:
        result["checkpoint_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
