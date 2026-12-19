"""Preflight for an SFT dataset, measured the way mlx_lm_lora trains (ChatDataset + --mask-prompt).

    uv run python posttrain/check_sft.py posttrain/data/personal [--max-tokens 2048] [--min-target 8]

Checks every example in train.jsonl and valid.jsonl:
  over budget     longer than --max-tokens: the trainer would cut it (possibly the whole reply)
  short target    fewer than --min-target trained tokens (0 -> loss 0/0 = NaN, which poisons the adapter)
  orphan tool     a `tool` result that doesn't follow an assistant tool call
  bad start       first message isn't user/system
  bad target      last message isn't an assistant turn
  clipped tool target   a supervised tool call contains a legacy truncation marker
Exit status 1 if anything fails. `build_sft.py` already cleans; this catches data from anywhere else.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_sft import Cleaner, clipped_tool_target  # noqa: E402


def check(cleaner: Cleaner, rows: list[list[dict]]) -> tuple[dict, list[int], list[int]]:
    problems = {"over budget": 0, "short target": 0, "orphan tool": 0, "bad start": 0,
                "bad target": 0, "clipped tool target": 0, "empty split": int(not rows)}
    fulls, targets = [], []
    for msgs in rows:
        if not msgs or msgs[-1].get("role") != "assistant":
            problems["bad target"] += 1
            continue
        if clipped_tool_target(msgs):
            problems["clipped tool target"] += 1
            continue
        full, prompt = cleaner.lengths(msgs)
        fulls.append(full)
        targets.append(full - prompt)
        problems["over budget"] += full > cleaner.max_tokens
        problems["short target"] += full - prompt < cleaner.min_target
        problems["bad start"] += msgs[0]["role"] not in ("user", "system")
        problems["orphan tool"] += sum(b["role"] == "tool" and not (a.get("tool_calls") or a["role"] == "tool")
                                       for a, b in zip(msgs, msgs[1:]))
    return problems, sorted(fulls), sorted(targets)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", help="dir with train.jsonl and valid.jsonl")
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-bf16")
    ap.add_argument("--max-tokens", type=int, default=2048, help="the trainer's --max-seq-length")
    ap.add_argument("--min-target", type=int, default=8)
    args = ap.parse_args()
    cleaner = Cleaner(args.model, args.max_tokens, args.min_target)
    failed = False
    for split in ("train", "valid"):
        rows = [json.loads(line)["messages"] for line in open(os.path.join(args.data, f"{split}.jsonl"))]
        problems, fulls, targets = check(cleaner, rows)
        pct = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
        bad = {k: v for k, v in problems.items() if v}
        failed |= bool(bad)
        stats = (f"tokens p50 {pct(fulls, .5)} p95 {pct(fulls, .95)} max {fulls[-1]}"
                 f" | target min {targets[0]} p50 {pct(targets, .5)} total {sum(targets)}/{sum(fulls)}"
                 if fulls else "no scorable rows")
        print(f"{split:5s} {len(rows):5d} examples | {stats} | {'FAIL ' + str(bad) if bad else 'OK'}")
    if failed:
        sys.exit(f"preflight failed for {args.data}. Rebuild from the original sources to recover incomplete calls "
                 "or run build_sft.py --clean-existing to discard affected targets.")


if __name__ == "__main__":
    main()
