"""Frozen development ladder. Four examples per skill per level, one 64-token attempt.

    OMP_NUM_THREADS=2 python frontier_eval.py --checkpoint out-capability/practice48/last.pt

Level numbers denote designed difficulty within a skill. They are not calibrated
human time estimates. Only exact in-memory reads can expose an observation.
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

from sequence_eval import episode, load_policy
from verified_tasks import Case


SORT = (
    ((7, -5), (-3, -8), (-9, 2), (0, -4)),
    ((12, 4, -7, 0), (-17, 5, 21, -2), (0, 27, 8, 3), (-2, -6, -8, -4)),
    ((6, -3, 6, 0, -3, 2), (24, 2, -7, 24, 1, -17),
     (8, -14, -4, 0, 8, -14), (-6, -5, 8, -6, 18, -5)),
)
TOOL = "Use exec_command with cmd: cat FILE."
LIMIT = 64


def cases():
    """The four members of each backup cell cross two prompts with two worlds."""
    rng = random.Random("frontier-dev-v1")
    names = iter(f"f{n:06d}.txt" for n in rng.sample(range(100000), 54))
    codes = iter(map(str, rng.sample(range(100000, 1000000), 24)))
    for level, lists in enumerate(SORT, 1):
        for i, nums in enumerate(lists):
            key = f"frontier-dev-v1-L{level}-{i}"
            text = (f"Arrange {list(nums)} from lowest to highest integer. Preserve every occurrence. "
                    "Print only the numbers separated by commas without spaces.")
            yield level, Case(key + "-sort", "answer", "sort", text, ",".join(map(str, sorted(nums))))

            if i % 2 == 0:
                common = rng.randint(1000, 9998)
            readings = [common] * (level * 2)
            if i % 2:
                readings[0 if i == 1 else -1] += 1
            text = (f"Sensor readings {readings}. Give only the reading shared by every sensor. "
                    "For any discrepancy give CONFLICT instead.")
            answer = str(readings[0]) if len(set(readings)) == 1 else "CONFLICT"
            yield level, Case(key + "-agreement", "answer", "agreement", text, answer)

            if i % 2 == 0:
                main, backup, decoy = next(names), next(names), next(names)
                clauses = [f"Primary is {main}.", f"Spare is {backup}."]
                if level == 2 or (level == 3 and i == 0):
                    clauses.reverse()
                if level == 3:
                    clauses.insert(1, f"Never use {decoy}.")
                instruction = (" ".join(clauses) + " Read the primary. Use the spare only if the primary "
                               f"is missing. Provide its numeric code alone. {TOOL}")
            code = next(codes)
            reads = ((main, "file missing"), (backup, code)) if i % 2 else ((main, code),)
            yield level, Case(key + "-backup", "action", "backup", instruction, code, reads)

            path = [next(names) for _ in range(level)]
            code = next(codes)
            text = (f"Visit {path[0]}. Whenever its contents name another file, visit that file next. "
                    f"Return only the numeric code at the end. {TOOL}")
            reads = tuple(zip(path, path[1:] + [code]))
            yield level, Case(key + "-chain", "action", "chain", text, code, reads)


def evaluate(reply):
    digest = hashlib.sha256()
    totals, outcomes = Counter(), Counter()
    by_skill, by_level, cells = {}, {}, {}
    for level, case in cases():
        digest.update(json.dumps(asdict(case), sort_keys=True).encode() + b"\n")
        outcome, stats = episode(case, reply, LIMIT)
        totals.update(stats)
        totals["required_calls"] += len(case.reads)
        outcomes[outcome] += 1
        by_skill.setdefault(case.family, Counter())[outcome] += 1
        by_level.setdefault(str(level), Counter())[outcome] += 1
        cells.setdefault(case.family, {}).setdefault(str(level), Counter())[outcome] += 1
    return dict(split="frontier-dev-v1", cases_sha256=digest.hexdigest(), max_tokens_per_episode=LIMIT,
                total=outcomes.total(), passed=outcomes["pass"], success=outcomes["pass"] / outcomes.total(),
                generated_tokens=totals["tokens"], turns=totals["turns"], stopped_turns=totals["stops"],
                correct_calls=totals["correct_calls"], required_calls=totals["required_calls"],
                outcomes=outcomes, by_skill=by_skill, by_level=by_level, cells=cells)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = p.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    reply, info = load_policy(args.checkpoint, args.device)
    print(json.dumps({**evaluate(reply), **info}, indent=2))


if __name__ == "__main__":
    main()
