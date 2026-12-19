"""Collect mlx_lm.evaluate result files into one table: evals/summarize.py evals/results
(also imported by dashboard.py)."""

import glob
import json
import os
import sys

PREFERRED = ["acc_norm,none", "acc,none", "exact_match,custom-extract", "exact_match,strict-match",
             "exact_match,flexible-extract", "prompt_level_strict_acc,none", "pass@1,create_test",
             "pass_at_1,extract_code", "pass@1,extract_code", "pass_at_1,none", "pass@1,none"]


def collect(root: str) -> tuple[list[str], dict[str, dict[str, float]]]:
    """(task names in first-seen order, {model: {task: score in %}})"""
    rows: dict[str, dict[str, float]] = {}
    tasks: list[str] = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "eval_*"))):
        model, task = f.split(os.sep)[-3:-1]
        try:
            res = json.load(open(f))
        except (json.JSONDecodeError, OSError):
            continue
        res = res.get("results", res)
        top = res.get(task) or next(iter(res.values()), {})
        if not isinstance(top, dict):
            continue
        metric = next((m for m in PREFERRED if m in top), None) or next(
            (k for k, v in top.items()
             if isinstance(v, (int, float)) and "stderr" not in k and k not in ("alias", "sample_len")), None)
        if metric is None:
            continue
        rows.setdefault(model, {})[task] = 100 * float(top[metric])
        if task not in tasks:
            tasks.append(task)
    return tasks, rows


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "evals/results"
    tasks, rows = collect(root)
    if not rows:
        print(f"no results under {root}")
        return
    print("| model | " + " | ".join(tasks) + " |")
    print("|---|" + "---:|" * len(tasks))
    for model, r in rows.items():
        print(f"| {model} | " + " | ".join(f"{r[t]:.1f}" if t in r else "" for t in tasks) + " |")


if __name__ == "__main__":
    main()
