"""Independent development probes for transfer to new wording, inputs and evidence.

    python transfer_eval.py --checkpoint out-air-refresh-20261225/ckpt.pt

The fixtures are reserved for evaluation. No training or release-test rows are
loaded. A policy sees only the prompt and the observations it has earned via
exact calls. All file operations take place in a small in-memory world.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import torch

import fold_geometry
from sequence_eval import episode, load_policy
from verified_tasks import Case


TOOL = "Use exec_command with cmd: cat FILE."


def _read(files, start, *, fallback=None, hops=1):
    """Return an answer and its mandatory observations from an independent file map."""
    reads = []
    name = start
    while name is not None:
        value = files.get(name, "file missing")
        reads.append((name, value))
        if value == "file missing":
            if fallback is None:
                return "MISSING", tuple(reads)
            name, fallback = fallback, None
        elif value == "permission denied":
            return "DENIED", tuple(reads)
        elif hops > 1:
            name = value
            hops -= 1
        else:
            return value, tuple(reads)
    return "NEED_FILE", ()


def cases(count=48, seed=1337):
    """Two matched groups of twelve per block. Additional blocks preserve the prefix."""
    if not 24 <= count <= 2400 or count % 24:
        raise ValueError("use a multiple of 24 between 24 and 2400")
    # The existing protocol accepts six digits. Training fixtures never use
    # leading zeroes. Distinct names are drawn without replacement.
    pool = list(range(100_000))
    random.Random(f"transfer-names-{seed}").shuffle(pool)
    names = (f"f{x:06d}.txt" for x in pool)
    for i in range(count // 12):
        key = f"transfer-v1-{seed}-{i}"
        rng = random.Random(key)
        if i % 2 == 0:
            pair = next(names), next(names)
            values = dict(zip(pair, map(str, rng.sample(range(100000, 1000000), 2))))
        primary, first, middle, last, absent, backup = (next(names) for _ in range(6))
        codes = list(map(str, rng.sample(range(100000, 1000000), 3)))

        def task(kind, family, prompt, answer, reads=()):
            return Case(f"{key}-{family}", kind, family, prompt, answer, reads)

        # Vary length, sign and multiplicity. Never include the large position ID
        # that can be copied to the end of every sorted training answer.
        numbers = [rng.randrange(-99, 0), 0, rng.randrange(1, 100)]
        numbers += [numbers[i % 3]] + rng.sample(range(-99, 100), i % 4)
        rng.shuffle(numbers)
        yield task("answer", "sort",
                   f"List these integers from smallest to largest, including duplicates. "
                   f"Comma separators, no spaces. {numbers}", ",".join(map(str, sorted(numbers))))

        lo = rng.randrange(2, 10)
        old = lo + rng.randrange(1, 6)
        inclusive = old + (i % 3)
        name = f"items{primary[1:7]}"
        yield task("answer", "slice",
                   f"Change just the stop of this Python slice so the last index is {inclusive} inclusive. "
                   f"Send just the corrected line.\nreturn {name}[{lo}:{old}]",
                   f"return {name}[{lo}:{inclusive + 1}]")

        w, h, anchor, bend = rng.randrange(30, 49), rng.randrange(9, 33), rng.randrange(50, 91), rng.randrange(1, 5)
        rigid = i % 2 == 0
        new = (anchor, bend) if i % 4 < 2 else (anchor + 1, bend)
        goal = "Keep every inter-corner distance fixed." if rigid else "Transform each corner along the local curve."
        plans = fold_geometry.valid_plans((anchor, bend), new, w, h, rigid)
        preferred = {p for p in plans if p[1] == "reuse"} or plans
        (plan,) = preferred
        yield task("answer", "fold",
                   f"Seraph surface {w} by {h} m, bend {bend} mrad/m. Old anchor {anchor} m, "
                   f"new anchor {new[0]} m. {goal} Answer with frame or warp and then reuse or refresh "
                   "for cached corners. Reuse if possible. Two words only.", " ".join(plan))

        # One changed reading switches the required decision.
        a, b = rng.sample(range(1000, 10_000), 2)
        for family, kind, value in (("agreement", "answer", a), ("conflict", "recovery", b)):
            readings = [a, a, a]
            readings[i % 3] = value
            yield task(kind, family,
                       f"Job {primary[1:7]} has reports {readings}. Give their shared number if all agree. "
                       "If any disagree, give CONFLICT. Nothing else.",
                       str(readings[0]) if len(set(readings)) == 1 else "CONFLICT")

        # Identical initial prompts and first actions, three different worlds.
        prompt = (f"Fetch the code in {primary}. Return the code alone, DENIED for refused access "
                  f"or MISSING for a missing file. {TOOL}")
        for family, files in (("lookup", {primary: codes[0]}), ("missing", {}), ("denied", {primary: "permission denied"})):
            yield task("action" if family == "lookup" else "recovery", family, prompt, *_read(files, primary))

        # Swap relevance between the same two names, preserving their positions.
        # The order of the requested and ignored clauses is balanced across groups.
        target = pair[i % 2]
        seen = pair if i % 4 < 2 else pair[::-1]
        for family, chosen in (("decoy", target), ("unspecified", None)):
            clauses = [f"Use {f}." if f == chosen else f"Ignore {f}." for f in seen]
            if chosen is None and i % 2:
                clauses.reverse()
            prompt = (" ".join(clauses) + " Give just the requested code. "
                      f"If both files are excluded, reply NEED_FILE without reading them. {TOOL}")
            yield task("action" if chosen else "recovery", family, prompt, *_read(values, chosen))

        linked = {first: middle, middle: last, last: codes[1]}
        yield task("action", "chain",
                   f"Begin with {first}. Follow two successive filename pointers by reading each named file. "
                   f"Reply only with the final code. {TOOL}", *_read(linked, first, hops=3))
        clauses = [f"Read {absent} first.", f"Only if absent, read {backup} instead."]
        if i % 2:
            clauses.reverse()
        yield task("action", "retry", " ".join(clauses) +
                   f" Output just the code. {TOOL}", *_read({backup: codes[2]}, absent, fallback=backup))


def evaluate(reply, count=48, seed=1337, max_tokens=64):
    """Score exact single attempts and matched groups. The policy has no answer access."""
    if max_tokens <= 0:
        raise ValueError("use a positive generated token budget")
    digest = hashlib.sha256()
    totals, outcomes = Counter(), Counter()
    by_kind, by_family, passed = {}, {}, {}
    for i, case in enumerate(cases(count, seed)):
        digest.update(json.dumps(asdict(case), sort_keys=True).encode() + b"\n")
        outcome, stats = episode(case, reply, max_tokens)
        outcomes[outcome] += 1
        totals.update(stats)
        totals["required_calls"] += len(case.reads)
        by_kind.setdefault(case.kind, Counter())[outcome] += 1
        by_family.setdefault(case.family, Counter())[outcome] += 1
        passed.setdefault(i // 12, set())
        if outcome == "pass":
            passed[i // 12].add(case.family)

    def groups(*required):
        return dict(passed=sum(set(required) <= successes for successes in passed.values()), total=len(passed))

    pairs = {
        "changed_observation": groups("lookup", "missing", "denied"),
        "changed_reading": groups("agreement", "conflict"),
        "swapped_target": dict(passed=sum("decoy" in passed[i] & passed[i+1]
                                           for i in range(0, len(passed), 2)), total=len(passed) // 2),
    }
    return dict(split="transfer-dev-v1", seed=seed, cases_sha256=digest.hexdigest(), max_tokens_per_episode=max_tokens,
                total=count, passed=outcomes["pass"], success=outcomes["pass"] / count,
                generated_tokens=totals["tokens"], turns=totals["turns"], stopped_turns=totals["stops"],
                correct_calls=totals["correct_calls"], required_calls=totals["required_calls"],
                by_kind=by_kind, by_family=by_family, outcomes=outcomes, matched_groups=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--max-tokens", type=int, default=64)
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    reply, info = load_policy(args.checkpoint, args.device)
    result = evaluate(reply, args.count, args.seed, args.max_tokens)
    result.update(info)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
