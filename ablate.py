"""Autoresearch-style ablation loop: hypotheses in experiments.toml -> small training runs -> one report.

    uv run python ablate.py run                    # every experiment not done yet (resumable)
    uv run python ablate.py run --shard 0/2        # half the queue (the other Mac runs --shard 1/2)
    uv run python ablate.py run --only muon,qk_norm
    uv run python ablate.py report                 # ablations/REPORT.md from every ablations/results*.jsonl
    uv run python ablate.py confirm                # re-run apparent winners on seeds 1-2 (paired vs baseline)
    ./remote.sh ablate [--shard 1/2]               # on the remote Mac, detached (ablate.log)

Each experiment = [base] flags + its own flags, trained for the same token budget, then evaluated on FIXED
held-out windows (same for every run, unlike train.py's random eval batches), per stream, in bits/char. Also
measured unless disabled with --no-quantize: bits/char after rounding the weights to int8 and int4 (post-training quantization),
so QAT experiments have a baseline to beat. The baseline runs with several seeds; the spread of those runs is
the noise band each result is judged against.

Inspired by karpathy/autoresearch (fixed budget, one metric, keep/discard) - here the hypotheses are written
down with a prediction *before* the run, and the report scores the prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from fixed_windows import fixed_windows
import shlex
import socket
import subprocess
import sys
import time
import tomllib

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ablations")


def load_plan(path: str) -> tuple[dict, list[dict]]:
    plan = tomllib.load(open(path, "rb"))
    return plan["base"], plan["experiment"]


@torch.no_grad()
def evaluate_model(model, data: str, streams: list[str], windows: int, device: str, label: str = "fp32") -> dict:
    """One forward pass and one CE per batch, shared by every metric."""
    model.eval()
    out = {}
    T = model.cfg.block_size
    for g, batch in fixed_windows(data, streams, T, windows).items():
        losses = []
        for i in range(0, len(batch.x), 16):
            x = torch.from_numpy(batch.x[i:i+16]).to(device)
            y = torch.from_numpy(batch.y[i:i+16]).to(device)
            logits, _ = model(x, return_all_logits=True)
            lp = F.cross_entropy(logits[:, T // 2:].reshape(-1, logits.size(-1)).float(),
                                 y.reshape(-1), reduction="none")
            losses.append(lp.reshape_as(y).cpu().numpy())
            del logits
        out.update(batch.scores(g, np.concatenate(losses), label))
    return out


@torch.no_grad()
def fixed_eval(ckpt_dir: str, data: str, streams: list[str], windows: int, device: str, quantize=True) -> dict:
    from model import GPT, GPTConfig

    ckpt = torch.load(os.path.join(ckpt_dir, "ckpt.pt"), map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    out = {"params": sum(p.numel() for n, p in model.named_parameters() if not n.startswith("mtp."))}
    for label, bits in (("fp32", 0), ("int8", 8), ("int4", 4)):
        if bits and not quantize:
            continue
        model.load_state_dict(ckpt["model"])
        if bits:
            model.quantize_weights_(bits)
        out.update(evaluate_model(model.to(device), data, streams, windows, device, label))
    return out


def weighted(metrics: dict, weights: dict, prefix: str = "fp32") -> float:
    tot = sum(weights.values())
    return sum(metrics[f"{prefix}_{g}"] * w for g, w in weights.items()) / tot


def parse_weights(spec: str) -> dict:
    """"chat=0.4,code=0.1" -> {"chat": 0.4, "code": 0.1}"""
    return {k: float(v) for k, v in (kv.split("=") for kv in spec.split(",") if kv)}


def apply_target(base: dict, recs: list[dict]) -> str | None:
    """With `target = "chat=0.4,..."` in [base], score every run on that one fixed weighting instead of its own
    --mix. Mixture searches need this: scoring each run by its own mix would let a run win by moving weight
    onto easy streams. Runs missing a target stream keep their own score (and are flagged)."""
    if not base.get("target"):
        return None
    t = parse_weights(base["target"])
    for r in recs:
        if all(f"fp32_{g}" in r["metrics"] for g in t):
            r["score"] = weighted(r["metrics"], t)
            for key, prefix in (("score_int4", "int4"), ("score_clean", "clean")):
                if all(f"{prefix}_{g}" in r["metrics"] for g in t):
                    r[key] = weighted(r["metrics"], t, prefix)
        else:
            r["name"] += " (own mix: missing target streams)"
    return base["target"]


def parse_mix(flags: str) -> dict:
    a = shlex.split(flags)
    spec = a[a.index("--mix") + 1] if "--mix" in a else "chat=0.7,code=0.3"
    return {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}


def run(args):
    base, exps = load_plan(args.plan)
    os.makedirs(OUT, exist_ok=True)
    results_path = os.path.join(OUT, f"results-{socket.gethostname().split('.')[0]}.jsonl")
    done = set()
    for f in os.listdir(OUT):
        if f.startswith("results") and f.endswith(".jsonl"):
            for line in open(os.path.join(OUT, f)):
                r = json.loads(line)
                done.add((r["name"], r["seed"]))
    jobs = []
    extra = getattr(args, "extra_seeds", {})
    for e in exps:
        if e.get("optional") and not args.only:
            continue
        for seed in range(max(e.get("seeds", 1), extra.get(e["name"], 0))):
            jobs.append((e, seed))
    if args.only:
        keep = set(args.only.split(","))
        jobs = [j for j in jobs if j[0]["name"] in keep]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        jobs = [j for k, j in enumerate(jobs) if k % n == i]
    jobs = [j for j in jobs if (j[0]["name"], j[1]) not in done]
    print(f"{len(jobs)} runs to do -> {results_path}", flush=True)
    from train import pick_device

    device = pick_device(None)
    quantize = base.get("quantize", True) if args.quantize is None else args.quantize
    for e, seed in jobs:
        flags = f"{base['flags']} {e.get('flags', '')}"
        ckpt_dir = os.path.join(OUT, "runs", f"{e['name']}-s{seed}")
        cmd = [sys.executable, "-u", os.path.join(HERE, "train.py"), *shlex.split(flags), "--out", ckpt_dir,
               "--seed", str(1337 + seed)]
        print(f"\n== {e['name']} seed {seed}: {flags.strip()}  ({time.strftime('%H:%M')})", flush=True)
        t0 = time.time()
        os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
        log = open(os.path.join(OUT, "runs", f"{e['name']}-s{seed}.log"), "w")
        rc =subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE).returncode
        log.close()
        minutes = (time.time() - t0) / 60
        if rc != 0 or not os.path.exists(os.path.join(ckpt_dir, "ckpt.pt")):
            print(f"   !! failed (exit {rc}), see {log.name}", flush=True)
            continue
        a = shlex.split(flags)
        data = a[a.index("--data") + 1] if "--data" in a else "data"
        mix = parse_mix(flags)
        try:
            m = fixed_eval(ckpt_dir, data, list(mix), args.windows, device, quantize)
        except (SystemExit, Exception) as err:  # one bad evaluation must not kill the rest of the queue
            print(f"   !! evaluation failed: {err}", flush=True)
            continue
        params = m.pop("params")
        rec = {"name": e["name"], "seed": seed, "flags": e.get("flags", ""), "base": base["flags"],
               "hypothesis": e.get("hypothesis", ""), "prediction": e.get("prediction", ""),
               "metrics": m, "score": weighted(m, mix), "score_int4": weighted(m, mix, "int4") if quantize else None,
               "score_clean": weighted(m, mix, "clean") if all(f"clean_{g}" in m for g in mix) else None,
               "score_reply": m.get("fp32_chat_reply"), "score_clean_reply": m.get("clean_chat_reply"),
               "score_agent": m.get("fp32_chat_agent"),
               "score_int8": weighted(m, mix, "int8") if quantize else None, "params": params, "minutes": round(minutes, 1),
               "host": socket.gethostname(), "time": time.time()}
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"   score {rec['score']:.4f} bits/char, {minutes:.1f} min", flush=True)
        if not args.keep_checkpoints:
            os.remove(os.path.join(ckpt_dir, "ckpt.pt"))
    report(args)


def report(args):
    base, exps = load_plan(args.plan)
    recs = []
    for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        if f.startswith("results") and f.endswith(".jsonl"):
            recs += [json.loads(l) for l in open(os.path.join(OUT, f))]
    if not recs:
        print("no results yet")
        return
    target = apply_target(base, recs)
    by: dict[str, list] = {}
    for r in recs:
        by.setdefault(r["name"], []).append(r)
    order = {e["name"]: i for i, e in enumerate(exps)}
    def cell(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return f"{np.mean(vals):.4f}" if vals else "—"

    lines = ["# Ablation report", "", f"Base: `{base['flags']}`", "",
             f"Objective weighting: {target or 'training mix'}. Lower bits/char is better.",
             "Clean excludes complete scored suffixes found verbatim in any training stream. "
             "Reply includes only assistant and tool-call tokens. A dash means no measurement.", "",
             "| experiment | runs | score | clean | reply | clean reply | int4 | params | min | prediction |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name in sorted(by, key=lambda n: order.get(n, 999)):
        rs = by[name]
        cells = [cell(rs, k) for k in ("score", "score_clean", "score_reply", "score_clean_reply", "score_int4")]
        lines.append(f"| {name} | {len(rs)} | " + " | ".join(cells) +
                     f" | {rs[0]['params']/1e6:.2f}M | {np.mean([r['minutes'] for r in rs]):.1f} | "
                     f"{rs[0].get('prediction', '')} |")
    lines += ["", "## Paired vs reference", "", "| experiment | vs | metric | pairs | mean Δ | t | status |",
              "|---|---|---|---:|---:|---:|---|"]
    for e in exps:
        name, ref, key, ds, noise = paired(base, e, by)
        if not ds:
            continue
        n = len(ds)
        mean = np.mean(ds)
        sd = np.std(ds, ddof=1) if n > 1 else 0
        t = mean / (sd / math.sqrt(n)) if sd else None
        status = "unconfirmed"
        if n >= 3 and t is not None and abs(t) > 2.92 and abs(mean) > noise:
            status = "confirmed better" if mean < 0 else "confirmed worse"
        ts = f"{t:+.1f}" if t is not None else "—"
        lines.append(f"| {name} | {ref} | {key} | {n} | {mean:+.4f} | {ts} | {status} |")
    lines += ["", "Per-stream bits/char (mean over runs):", ""]
    streams = sorted({k[5:] for r in recs for k in r["metrics"] if k.startswith("fp32_")})
    lines += ["| experiment | " + " | ".join(streams) + " |", "|---|" + "---:|" * len(streams)]
    for name in sorted(by, key=lambda n: order.get(n, 999)):
        rs = by[name]
        def cell(g):  # older results lack newer metrics (e.g. chat_agent)
            vals = [r["metrics"][f"fp32_{g}"] for r in rs if f"fp32_{g}" in r["metrics"]]
            return f"{sum(vals) / len(vals):.3f}" if vals else "—"

        lines.append(f"| {name} | " + " | ".join(cell(g) for g in streams) + " |")
    text = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "REPORT.md"), "w").write(text)
    print(text)


def paired(base, e, by):
    name, ref = e["name"], e.get("compare", "baseline")
    key = e.get("metric", base.get("metric", "score"))

    def scores(group):
        return {r["seed"]: r[key] for r in by.get(group, []) if r.get(key) is not None}

    a, b = scores(name), scores(ref)
    ds = [a[k] - b[k] for k in a.keys() & b.keys()] if name != ref else []
    noise = max(0.002, (max(b.values()) - min(b.values())) / 2) if b else 0.002
    return name, ref, key, ds, noise


def confirm(args):
    """Confirm only selected winners, scheduling missing reference seeds too."""
    base, exps = load_plan(args.plan)
    recs = []
    for f in os.listdir(OUT) if os.path.isdir(OUT) else []:
        if f.startswith("results") and f.endswith(".jsonl"):
            recs += [json.loads(l) for l in open(os.path.join(OUT, f))]
    apply_target(base, recs)
    by = {}
    for r in recs:
        by.setdefault(r["name"], []).append(r)
    only = set(args.only.split(",")) if args.only else None
    jobs = set()
    for e in exps:
        name, ref, key, ds, noise = paired(base, e, by)
        if (only is not None and name not in only) or (not only and e.get("optional")):
            continue
        if ds and np.mean(ds) < -args.margin * noise:
            jobs.update((name, ref))
    print(f"selected winners and references: {sorted(jobs)}")
    if jobs:
        args.extra_seeds = {name: args.seeds for name in jobs}
        args.only = ",".join(sorted(jobs))
        run(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "report", "confirm"))
    ap.add_argument("--plan", default=os.path.join(HERE, "experiments.toml"))
    ap.add_argument("--results-dir", help="results, run logs and REPORT.md (default ablations/; e.g. ablations-mix)")
    ap.add_argument("--only")
    ap.add_argument("--quantize", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--shard", help="i/n: run every n-th job starting at i (split the queue across machines)")
    ap.add_argument("--windows", type=int, default=120, help="fixed eval windows per stream")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--seeds", type=int, default=3, help="confirm: total seeds per winner")
    ap.add_argument("--margin", type=float, default=0.5, help="confirm: re-run if Δ < -margin x noise band")
    args = ap.parse_args()
    global OUT
    base, _ = load_plan(args.plan)
    OUT = os.path.abspath(args.results_dir or base.get("results_dir", OUT))
    {"run": run, "report": report, "confirm": confirm}[args.cmd](args)


if __name__ == "__main__":
    main()
