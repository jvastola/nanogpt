"""Compare dense, tied GPT presets at a fixed approximate pretraining cost.

    python scaling_plan.py --data data-v3
    python scaling_plan.py --tokens 81920000 --attention --json

This is a budget calculation. It never loads token contents or starts training.
Coverage counts positions under ideal sampling at the specified weights, ignoring
block tails, random draw variation and duplicates in the underlying text.
"""

import argparse
import json
import tomllib
from pathlib import Path

import studio
import train


def corpus(data):
    """Use the prepared vocabulary and uint16 file lengths, including no validation tokens."""
    if data is None:
        return 16384, {}
    meta = data / "meta.json"
    vocab = json.loads(meta.read_text())["vocab_size"] if meta.is_file() else 16384
    if type(vocab) is not int or not 1 <= vocab <= 65536:
        raise ValueError("expected a positive uint16-compatible vocabulary size")
    sizes = {}
    for path in sorted(data.glob("train_*.bin")):
        n = path.stat().st_size
        if not path.is_file() or n == 0 or n % 2:
            raise ValueError(f"{path} must contain a nonempty array of uint16 tokens")
        sizes[path.stem.removeprefix("train_")] = n // 2
    if not sizes:
        raise ValueError(f"no train_*.bin files in {data}")
    return vocab, sizes


def coverage(tokens, sizes, weights):
    draws = {k: tokens * weights.get(k, 0.0) for k in sizes}
    distinct = round(sum(min(n, draws[k]) for k, n in sizes.items()))
    return dict(max_distinct=distinct, min_repeats=tokens - distinct, unused=sum(sizes.values()) - distinct,
                passes={k: draws[k] / n for k, n in sizes.items()})


def plan(tokens, data=None, mix=None, attention=False):
    if tokens < 1:
        raise ValueError("--tokens must be positive")
    if mix is not None and data is None:
        raise ValueError("--mix requires --data")
    vocab, sizes = corpus(data)
    mixtures = {}
    if sizes:
        if mix is None:
            mix = tomllib.loads(Path(__file__).with_name("multipliers.toml").read_text())["base"]["target"]
        mixtures["target"] = train.parse_mix(mix, sizes, strict=True)
        total = sum(sizes.values())
        mixtures["proportional"] = {k: n / total for k, n in sizes.items()}

    models = {}
    for name, (layers, _, width, context, batch, _) in train.PRESETS.items():
        params = studio.estimate(name, vocab, batch, 0)["params"]
        # QK and AV each use 2*width FLOPs per causal pair, times 3 for forward
        # and backward, averaging (context + 1)/2 pairs per token per layer.
        extra = 6 * layers * width * (context + 1) if attention else 0
        models[name] = dict(params=params, block_params=params - (vocab + 1) * width,
                            context=context, flops_per_token=6 * params + extra)
    budget = models["studio"]["flops_per_token"] * tokens
    for row in models.values():
        count = budget // row["flops_per_token"]
        row.update(tokens=count, tokens_per_param=count / row["params"],
                   tokens_per_block_param=count / row["block_params"])
        for key, weights in mixtures.items():
            row[key] = coverage(count, sizes, weights)
    return dict(vocab_size=vocab, studio_tokens=tokens, attention=attention, flops=budget,
                stream_sizes=sizes, mixtures=mixtures, models=models)


def display(report):
    formula = "6ND + causal attention" if report["attention"] else "6ND"
    print(f"{formula} · {report['flops'] / 1e15:.3f} PFLOP per model · vocab {report['vocab_size']:,}")
    print("D = training tokens. N counts all parameters with tied embeddings counted once.")
    print("Block parameters exclude the shared embedding/output matrix and final norm.")
    print(f"{'preset':8} {'N':>12} {'D':>15} {'D/N':>8} {'D/block':>9}")
    for name, row in report["models"].items():
        print(f"{name:8} {row['params']:12,} {row['tokens']:15,} "
              f"{row['tokens_per_param']:8.2f} {row['tokens_per_block_param']:9.2f}")
    sizes = report["stream_sizes"]
    if sizes:
        print(f"\n{sum(sizes.values()):,} positions. Ideal coverage at target weights, ignoring block tails.")
        print("Proportional sampling weights each stream by its token count.")
        for name, row in report["models"].items():
            target, prop = row["target"], row["proportional"]
            print(f"{name}: at most {target['max_distinct']:,} distinct, at least {target['min_repeats']:,} "
                  f"repeats, {target['unused']:,} unused. Proportional: {prop['max_distinct']:,} distinct.")
            print("  target passes: " + " ".join(f"{k}={v:.2f}" for k, v in target["passes"].items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, default=163_840_000, help="reference Studio tokens (default 163840000)")
    ap.add_argument("--attention", action="store_true", help="add causal QK and AV work to each preset's cost")
    ap.add_argument("--data", type=Path, help="use train_*.bin sizes and optional meta.json vocabulary")
    ap.add_argument("--mix", help="override multipliers.toml target, e.g. chat=.7,code=.3")
    ap.add_argument("--json", action="store_true", help="print JSON to stdout")
    args = ap.parse_args(argv)
    try:
        result = plan(args.tokens, args.data, args.mix, args.attention)
    except (ValueError, OSError, KeyError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)


if __name__ == "__main__":
    main()
