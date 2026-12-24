"""Generate matched, resumable ablate.py plans. No training is started here.

    python optimizer_sweep.py adamw
    python ablate.py run --plan ablations-tune/adamw.toml
    python optimizer_sweep.py muon
    python ablate.py run --plan ablations-tune/muon.toml
    python optimizer_sweep.py confirm

Keep the same arguments for every stage. See recipebook/TRAINING_CYCLE.md.
"""

import argparse
import json
import math
import shlex
import statistics
import tomllib
from pathlib import Path

import ablate
import train

ADAM = (0.0005, 0.001, 0.002, 0.004, 0.008)
MUON = (0.005, 0.01, 0.02, 0.04, 0.08)
MIX = tomllib.loads(Path(__file__).with_name("multipliers.toml").read_text())["base"]["target"]


def shared(preset, data, batch, accum, tokens, warmup_tokens):
    context, default_batch = train.PRESETS[preset][3:5]
    batch = default_batch if batch is None else batch
    update = context * batch * accum
    if min(batch, accum, tokens) < 1 or not 0 <= warmup_tokens < tokens:
        raise ValueError("need a positive batch, accumulation and budget with 0 <= warmup < budget")
    if tokens % update or warmup_tokens % update:
        raise ValueError(f"tokens and warmup-tokens must be multiples of {update} tokens per update")
    n = tokens // update
    if warmup_tokens // update > n - round(0.65 * n):
        raise ValueError("warmup overlaps the reference decay phase")
    return (f"--recipe nanochat-muon --data {shlex.quote(str(data.resolve()))} --preset {preset} "
            f"--batch-size {batch} --grad-accum {accum} --max-iters {n} --warmup {warmup_tokens // update} "
            f"--eval-every {n} --eval-iters 10 --sampling shuffle --strict-mix --mix {MIX} "
            "--emb-weight-decay 0.1")


def flags(lr, muon=None):
    optimizer = "--optimizer adamw" if muon is None else f"--optimizer muon --muon-lr {muon:g}"
    return f"{optimizer} --lr {lr:g} --min-lr {lr / 10:g}"


def grid(stage, adam=None):
    rates = ADAM if stage == "adamw" else MUON
    return {f"{stage}_{i}": (lr, flags(lr) if adam is None else flags(adam, lr))
            for i, lr in enumerate(rates)}


def winner(directory, base, candidates, machines):
    """Require the exact development runs. Never promote a partial mean or reuse a stale winner."""
    ids = {k: ablate.run_id(f"{base} {f}", 120, False) for k, (_, f) in candidates.items()}
    scores = {k: {} for k in candidates}
    for path in sorted(directory.glob("results*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            name, seed, score = r["name"], r["seed"], r["score_clean"]
            if name not in ids or r.get("run_id") != ids[name] or r["resolved"]["seed"] != 1337 + seed:
                raise ValueError(f"{directory}: incompatible run {name}, check data, code and flags")
            if seed not in (0, 1) or seed in scores[name] or score is None or not math.isfinite(score):
                raise ValueError(f"{directory}: invalid or duplicate score for {name} seed {seed}")
            machines.add((r["host"], r["device"]))
            if len(machines) != 1:
                raise ValueError("use one host and device across both LR sweeps")
            scores[name][seed] = score
    if any(len(pair) != 2 for pair in scores.values()):
        raise ValueError(f"finish all 10 runs in {directory} before advancing")
    best = min(scores, key=lambda k: statistics.mean(scores[k].values()))
    if best in (next(iter(scores)), next(reversed(scores))):
        print("Boundary winner. Consider a wider grid before drawing conclusions.")
    print(f"{best} mean clean BPC {statistics.mean(scores[best].values()):.6f} on seeds 0 and 1")
    return candidates[best][0]


def experiments(stage, root, base):
    machines = set()
    adam_grid = grid("adamw")
    if stage == "adamw":
        return {name: f for name, (_, f) in adam_grid.items()}
    adam = winner(root / "adamw", base, adam_grid, machines)
    muon_grid = grid("muon", adam)
    if stage == "muon":
        return {name: f for name, (_, f) in muon_grid.items()}
    muon = winner(root / "muon", base, muon_grid, machines)
    arms = {"adamw": flags(adam), "muon": flags(adam, muon)}
    if stage == "confirm":
        return arms
    if stage == "ablate":
        changes = {"no_qk": "--no-qk-norm", "gelu": "--mlp gelu", "no_cap": "--softcap 0",
                   "cosine": "--schedule cosine", "dropout": "--dropout 0.1"}
        return {"muon": arms["muon"], **{k: arms["muon"] + " " + v for k, v in changes.items()}}
    changes = {"wd0": "--weight-decay 0", "wd2": "--weight-decay 0.2", "emb_half": "--emb-lr-mult 0.5",
               "emb_double": "--emb-lr-mult 2", "short_decay": "--warmdown 0.35", "long_decay": "--warmdown 0.8"}
    return {**arms, **{f"{k}_{tag}": f"{f} {change}" for k, f in arms.items() for tag, change in changes.items()}}


def write_plan(stage, root, base):
    arms = experiments(stage, root, base)
    prediction = {"adamw": "An interior LR minimizes two-seed clean BPC",
                  "muon": "An interior matrix LR minimizes two-seed clean BPC",
                  "confirm": "Tuned Muon improves clean BPC at equal tokens",
                  "settings": "At least one single adjustment improves its optimizer baseline",
                  "ablate": "Removing a component increases clean BPC"}[stage]
    path = root / f"{stage}.toml"
    lines = ["[base]", f"flags = {json.dumps(base)}", f"results_dir = {json.dumps(str(root.resolve() / stage))}",
             f'target = "{MIX}"', 'metric = "score_clean"', "quantize = false"]
    for name, f in arms.items():
        first, count = (2, 3) if stage == "confirm" else (0, 2)
        lines += ["", "[[experiment]]", f'name = "{name}"', f"flags = {json.dumps(f)}",
                  f"seed_start = {first}", f"seeds = {count}", f'prediction = "{prediction}"']
        if stage == "confirm" and name == "muon":
            lines += ['compare = "adamw"']
        elif stage == "ablate" and name != "muon":
            lines += ['compare = "muon"']
        elif stage == "settings" and "_" in name:
            lines += [f'compare = "{name.split("_")[0]}"']
    body = "\n".join(lines) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != body:
            raise ValueError(f"{path} differs, use a new --root")
    else:
        with path.open("x") as file:
            file.write(body)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["adamw", "muon", "confirm", "ablate", "settings"])
    parser.add_argument("--root", type=Path, default=Path("ablations-tune"))
    parser.add_argument("--data", type=Path, default=Path("data-v3"))
    parser.add_argument("--preset", choices=train.PRESETS, default="tiny")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=4_915_200)
    parser.add_argument("--warmup-tokens", type=int, default=409_600)
    args = parser.parse_args()
    try:
        base = shared(args.preset, args.data, args.batch_size, args.grad_accum, args.tokens, args.warmup_tokens)
        path = write_plan(args.stage, args.root, base)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(base)
    print(f"python ablate.py run --plan {shlex.quote(str(path))}")


if __name__ == "__main__":
    main()
