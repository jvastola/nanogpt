"""Compare batched training probes with actual greedy generation, episode by episode."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from tokenizers import Tokenizer

import curriculum
from model import GPT, GPTConfig
from sequence_eval import episode, greedy_policy
import skill_worlds


def audit(model, tok, seed=7331, repeats=1):
    if repeats < 1:
        raise ValueError("use a positive repeat count")
    _, checks, _ = curriculum.build_worlds(tok, model.cfg.block_size, {}, seed, per_cell=1)
    cases = {}
    for key, i in checks:
        skill, level = key.split("/")
        cases[key, i] = skill_worlds.case(skill, int(level), i, seed)
    reply = greedy_policy(model.eval(), tok)
    # Warm both paths. Include decoding/verification and batching in their respective timers.
    first = next(iter(cases))
    episode(cases[first], reply, 64)
    curriculum.score_probes(model, checks)
    batch_times, greedy_times = [], []
    disagreements = set()
    for iteration in range(repeats):
        for batched in ([True, False] if iteration % 2 == 0 else [False, True]):
            start = time.perf_counter()
            if batched:
                passed, positions, labels, failed = curriculum.score_probes(model, checks)
                batch_times.append(time.perf_counter() - start)
            else:
                missed, generated = set(), 0
                for key, case in cases.items():
                    outcome, stats = episode(case, reply, 64)
                    generated += stats["tokens"]
                    if outcome != "pass":
                        missed.add(key)
                greedy_times.append(time.perf_counter() - start)
        disagreements.update(failed ^ missed)
    return dict(seed=seed, cases=len(checks), disagreements=sorted(disagreements),
                batched_passed=sum(passed.values()), greedy_passed=len(checks) - len(missed),
                batch_positions=positions, projected_tokens=labels, generated_tokens=generated,
                batch_seconds=batch_times, greedy_seconds=greedy_times,
                median_time_ratio=median(greedy_times) / median(batch_times))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-seed", type=int, default=7331)
    p.add_argument("--repeats", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    model = GPT(GPTConfig(**state["config"]))
    model.load_state_dict(state["model"])
    result = audit(model, Tokenizer.from_str(state["tokenizer"]), args.data_seed, args.repeats)
    print(json.dumps(dict(result, checkpoint=str(args.checkpoint), threads=torch.get_num_threads()), indent=2))
    if result["disagreements"]:
        raise SystemExit("probe and greedy pass flags differ")
