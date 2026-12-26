"""Build verified Seraph examples for sft.py and evaluate greedy replies in isolation.

See recipebook/PARALLEL_DATA.md for the experiment and the two held-out tests.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from agent_evals import _score_rows
from fold_geometry import valid_plans
from model import GPT, GPTConfig
from prepare import ASSISTANT, END, EOT, USER
from run_state import atomic_save, revision
from train import pick_device


# Split on geometry before varying the requirement, update or phrasing.
WIDTHS = {"train": range(4, 14), "valid": (14,), "test": (15, 16), "challenge": (17, 18)}
GOALS = [
    ("Preserve every distance between corners.", "Fit every corner to the local curve."),
    ("Keep the panel rigid.", "Bend the panel at each vertex."),
    ("Keep the roof as wide as the base.", "Each point must follow the surface."),
]
TRANSFER = ("Keep the shape intact as it tilts.", "Let the panel deform with the ground.")
# A fresh comparison after the first run exposed sensitivity to wording.
CHALLENGE = [
    ("A tilt is fine, but the edges must keep their original lengths.",
     "Each corner has to lie on its own curved path."),
    ("The panel must move like a solid door.", "Make the panel flexible so that it hugs the bend."),
    ("The roof and foot must remain equally wide during the fold.",
     "The roof may narrow as the ground curls. Follow that curl."),
    ("Rotate all four corners about a common origin.", "Compute a separate angle for each of the four corners."),
]
VARIED = GOALS + [
    ("One rotation for all vertices.", "Different rotations for different vertices."),
    ("Move it as one solid object.", "Let each corner move independently along the curve."),
    ("Tilt the whole thing together.", "Wrap it around the curved ground."),
    ("Preserve the original shape.", "Allow the shape to deform along the surface."),
    ("Use the same angle everywhere.", "Use the angle at each point."),
    ("The top and bottom must stay the same width.", "Narrow the top with the bend."),
    ("Maintain the lengths of all edges.", "The edges can stretch with the surface."),
    ("Rotate it about one shared pivot.", "Bend it around the surface point by point."),
    ("It is a stiff plate.", "It is a flexible sheet that follows the curve."),
]
CHANGES = ("anchor", "bend", "paint", "lighting")
PLANS = ("frame reuse", "frame refresh", "warp reuse", "warp refresh")
NOTICE = "The {} changed and everything else stayed fixed."


def best_plan(old, new, w, h, rigid):
    passing = valid_plans(old, new, w, h, rigid)
    # A cache hit avoids recalculating corners. Leave ambiguous cases out of SFT.
    cheapest = {p for p in passing if p[1] == "reuse"} or passing
    if len(cheapest) != 1:
        raise ValueError(f"Expected a unique plan, got {cheapest}")
    return " ".join(next(iter(cheapest)))


def examples(split, count, seed, diverse=False):
    if not 1 <= count <= len(WIDTHS[split]) * 24 * 79 * 8:
        raise ValueError("Invalid number of distinct scenes")
    rng = random.Random(f"fold-{seed}-{split}")
    phrasing = random.Random(f"phrasing-{seed}")
    scenes = set()
    rows = []
    while len(scenes) < count:
        scene = (rng.choice(WIDTHS[split]), rng.randint(5, 28), rng.randint(20, 98), rng.randint(1, 8))
        if scene in scenes:
            continue
        scenes.add(scene)
        w, h, anchor, bend = scene
        scene_id = "-".join(map(str, scene))
        goal = rng.choice(GOALS)
        if split == "challenge":
            goal = CHALLENGE[(len(scenes) - 1) % len(CHALLENGE)]
        elif split == "train" and diverse:
            goal = phrasing.choice(VARIED)
        header = f"City panel {w} by {h} m. Anchor {anchor} m. Bend {bend} mrad/m."
        question = "Choose frame or warp, then reuse or refresh cached corners. Prefer reuse when valid."
        for change in CHANGES:
            old = (anchor, bend)
            new = (anchor + (change == "anchor"), bend + (change == "bend"))
            statement = f"Only {change} changed."
            first = False
            if split == "challenge":
                statement = NOTICE.format(change)
                first = True
            elif split == "train" and diverse:
                statement = phrasing.choice((statement, f"Change just the {change}.", f"Update: {change}."))
                first = phrasing.choice((True, False))
            for rigid in (True, False):
                answer = best_plan(old, new, w, h, rigid)
                index = 0 if rigid else 1
                parts = (statement, goal[index]) if first else (goal[index], statement)
                prompt = f"{header}\n{' '.join(parts)}\n{question}"
                row = dict(scene=scene_id, change=change, old=old, new=new, width=w, height=h,
                           rigid=rigid, prompt=prompt, answer=answer)
                if split == "test":
                    row["transfer"] = (f"{header}\nUpdate the {change} alone. "
                                       f"{TRANSFER[index]}\n{question}")
                rows.append(row)
    rng.shuffle(rows)
    return rows


def prefix(prompt):
    return f"{USER}\n{prompt}{END}\n{ASSISTANT}\n"


def values_prompt(row):
    """Replay a challenge scene with before/after readings in place of the named edit."""
    rng = random.Random(row["scene"])
    paint, light = rng.randint(1, 8), rng.randint(1, 8)
    old = [*row["old"], paint, light]
    new = [*row["new"], paint + (row["change"] == "paint"), light + (row["change"] == "lighting")]
    readings = " ".join(f"{name} {a} -> {b}." for name, a, b in zip(CHANGES, old, new))
    notice = NOTICE.format(row["change"])
    if notice not in row["prompt"]:
        raise ValueError("Expected a challenge prompt with a single named edit")
    return row["prompt"].replace(notice, readings)


def build(init, data, seed, diverse=False):
    base = torch.load(init, weights_only=True, map_location="cpu", mmap=True)
    tok = Tokenizer.from_str(base["tokenizer"])
    if any(tok.token_to_id(t) is None for t in (USER, ASSISTANT, END, EOT)) or tok.get_vocab_size() > 65536:
        raise ValueError("Need a uint16 Nanochat tokenizer with chat markers")
    data.mkdir(parents=True, exist_ok=False)
    tok.save(str(data / "tokenizer.json"))
    manifest = dict(init=str(init), iteration=base.get("iter"), seed=seed, diverse=diverse,
                    revision=revision(), splits={})
    for split, count in (("train", 128), ("valid", 16), ("test", 24), ("challenge", 32)):
        rows = examples(split, count, seed, diverse)
        with (data / f"{split}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        stats = {"scenes": count, "examples": len(rows)}
        if split in ("train", "valid"):
            encoded = [tok.encode(prefix(r["prompt"]) + r["answer"] + END + "\n" + EOT).ids for r in rows]
            if max(map(len, encoded)) > base["config"]["block_size"]:
                raise ValueError("Checkpoint context too short for a complete example")
            ids = np.concatenate(encoded).astype(np.uint16)
            ids.tofile(data / ("train_chat.bin" if split == "train" else "val_chat.bin"))
            stats["tokens"] = len(ids)
        print(split, stats)
        manifest["splits"][split] = stats
    atomic_save(data / "manifest.json", manifest)


@torch.inference_mode()
def predict(model, tok, prompts, device):
    """Compare unconstrained greedy generation to scoring the four complete replies."""
    choices = [tok.encode(plan + END).ids for plan in PLANS]
    steps = max(map(len, choices))
    stop = tok.token_to_id(END)
    greedy, ranked = [], []
    for start in range(0, len(prompts), 16):
        inputs = [tok.encode(prefix(p)).ids for p in prompts[start:start + 16]]
        width = max(map(len, inputs))
        if width + steps > model.cfg.block_size or steps > model.cfg.block_size // 2:
            raise ValueError("Evaluation would truncate a prompt or answer")
        pairs = [(p, choice) for p in inputs for choice in choices]
        scores = _score_rows(model, pairs, device)
        winners = np.array([s for s, _ in scores]).reshape(len(inputs), len(PLANS)).argmax(1)
        ranked.extend(PLANS[i] for i in winners)

        # Decode from the prompt alone. Right padding comes after each causal query.
        x = torch.tensor([p + [0] * (width + steps - len(p)) for p in inputs], device=device)
        rows = torch.arange(len(inputs), device=device)
        ends = torch.tensor(list(map(len, inputs)), device=device)
        for i in range(steps):
            states = model.hidden(x[:, :width + i])
            x[rows, ends + i] = model.head(states[rows, ends + i - 1]).argmax(-1)
        generated = x[rows[:, None], ends[:, None] + torch.arange(steps, device=device)]
        for reply in generated.tolist():
            text = tok.decode(reply[:reply.index(stop)], skip_special_tokens=False) if stop in reply else ""
            greedy.append(text if text in PLANS else None)
    return {"greedy": greedy, "ranked": ranked}


def metrics(rows, predictions):
    """Count a malformed or unterminated answer as a failure on both decisions."""
    complete = {}
    totals = dict(examples=len(rows), exact=0, method=0, cache=0, invalid=0,
                  stale_reuse=0, refresh_required=0, unnecessary_refresh=0)
    for row, prediction in zip(rows, predictions, strict=True):
        target = row["answer"]
        method, action = target.split()
        op, cache = prediction.split() if prediction else ("", "")
        totals["exact"] += prediction == target
        totals["method"] += op == method
        totals["cache"] += cache == action
        totals["invalid"] += not prediction
        totals["refresh_required"] += action == "refresh"
        totals["stale_reuse"] += action == "refresh" and cache == "reuse"
        totals["unnecessary_refresh"] += action == "reuse" and cache == "refresh"
        complete.setdefault(row["scene"], []).append(prediction == target)
    return dict(totals, scenes=len(complete), perfect_scenes=sum(map(all, complete.values())))


def evaluate(init, data, split, device, report):
    ckpt = torch.load(init, weights_only=True, map_location="cpu", mmap=True)
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    source = "challenge" if split == "values" else split
    rows = [json.loads(line) for line in (data / f"{source}.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError("Empty evaluation set")
    if split == "values":
        for row in rows:
            row["prompt"] = values_prompt(row)
    results = dict(checkpoint=str(init), iteration=ckpt["iter"], split=split, device=device,
                   data=str(data), version=torch.__version__, revision=revision(), metrics={})
    for key in (("prompt", "transfer") if split == "test" else ("prompt",)):
        answers = predict(model, tok, [r[key] for r in rows], device)
        scores = {name: metrics(rows, guesses) for name, guesses in answers.items()}
        results["metrics"][key] = scores
        print(key, json.dumps(scores, indent=2), flush=True)
    if report:
        atomic_save(report, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "eval"))
    parser.add_argument("--init", type=Path, required=True, help="checkpoint containing the tokenizer")
    parser.add_argument("--data", type=Path, default=Path("data-fold"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--diverse", action="store_true", help="vary training language and clause order")
    parser.add_argument("--split", choices=("valid", "test", "challenge", "values"), default="valid")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--report", type=Path, help="write metrics to a fresh .json file")
    args = parser.parse_args()
    if args.command == "build":
        build(args.init, args.data, args.seed, args.diverse)
    else:
        if args.report and (args.report.exists() or args.report.suffix != ".json"):
            parser.error("--report requires a new .json path")
        evaluate(args.init, args.data, args.split, pick_device(args.device), args.report)


if __name__ == "__main__":
    main()
