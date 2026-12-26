"""Replay the real CPU sampler and report supervision by role without logging any examples."""

import argparse
import json
from pathlib import Path
import tomllib

import numpy as np
from tokenizers import Tokenizer

import chat_roles
import run_state
import train


def replay(data, mix, steps, batch, width, seed, aligned, observation_weight):
    sampler = train.Batches(str(data), list(mix), mix, width, batch, "cpu", seed=seed, sampling="shuffle",
                            chat_aligned=aligned, observation_weight=observation_weight)
    ids = sampler.data["train", "chat"]
    labels = sampler.chat_labels
    if labels is None:
        labels = chat_roles.classify(ids, Tokenizer.from_file(str(data / "tokenizer.json")))
    offsets = []
    for _ in range(steps):
        sampler.get("train")
        offsets.extend(i for g, i in zip(sampler.last_choice, sampler.last_starts) if g == "chat")
    starts = np.array(offsets, dtype=np.int64)
    counts = np.zeros(len(chat_roles.NAMES), dtype=np.int64)
    for i in range(0, len(starts), 4096):
        chunk = labels[starts[i:i+4096, None] + np.arange(1, width + 1)]
        counts += np.bincount(chunk.ravel(), minlength=len(counts))
    assert int(counts.sum()) == sampler.draws["chat"]
    total = sum(sampler.draws.values())
    weights = counts.astype(np.float64)
    weights[chat_roles.RESULT] *= observation_weight
    mass = total - sampler.draws["chat"] + weights.sum()
    if mass == 0:
        raise ValueError("no supervised targets")
    repeated = {}
    for stream, n in sampler.draws.items():
        available = (len(sampler.data["train", stream]) - 1) // width
        if stream == "chat" and sampler.chat_plan is not None:
            available = len(sampler.chat_plan.starts)
        repeated[stream] = max(0, n - available * width)
    return dict(tokens=total, stream_draws=sampler.draws, repeated_positions=repeated,
                chat_targets=dict(zip(chat_roles.NAMES, counts.tolist())),
                weighted_chat_targets=dict(zip(chat_roles.NAMES, weights.tolist())),
                answer_share=float(counts[chat_roles.ANSWER] / total),
                answer_weight_share=float(weights[chat_roles.ANSWER] / mass),
                total_weight=float(mass), observation_weight=observation_weight,
                aligned=sampler.chat_plan.report(len(starts)) if aligned else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--mix", default=tomllib.loads(Path(__file__).with_name("mixes.toml").read_text())["base"]["target"])
    p.add_argument("--observation-weight", type=float, default=0.25)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if min(args.steps, args.batch_size, args.block_size) <= 0:
        p.error("use positive steps, batch size and context")
    mix = train.parse_mix(args.mix, json.loads((args.data / "meta.json").read_text())["groups"], strict=True)
    if "chat" not in mix:
        p.error("chat required in --mix")
    report = dict(mix=mix, steps=args.steps, batch_size=args.batch_size, block_size=args.block_size, seed=args.seed)
    for name, aligned, weight in (("control", False, 1.), ("aligned", True, 1.),
                                  ("weighted", True, args.observation_weight)):
        result = replay(args.data, mix, args.steps, args.batch_size, args.block_size, args.seed, aligned, weight)
        if name != "control" and result["stream_draws"] != report["control"]["stream_draws"]:
            raise RuntimeError("comparison changed stream draws")
        report[name] = result
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        run_state.atomic_save(args.save, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
