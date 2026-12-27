"""Small, fictional worlds for supervised training. Each group changes a decision.

No files are read by the simulated tools. The review split uses separate inputs
and wording but shares rules with training. It is for inspection, not scoring.
"""
from __future__ import annotations

import random

from fold_geometry import valid_plans
from verified_tasks import Case, TOOL_HINT


GROUPS = {"evidence": 150, "tools": 120, "code": 90, "seraph": 80, "planning": 60}
SEED = 20261226


def check(ok):
    if not ok:
        raise ValueError("Scenario disagrees with its reference")


def _evidence(i, rng, review):
    n = i // 3 + 60 * review
    if i % 3 == 0:
        # Three decision boundaries and the empty feasible set.
        names = rng.sample(["Maple", "Cedar", "Ash", "Oak", "Pine", "Elm"], 3)
        fast, mid, slow = names
        floor = 61 + rng.randrange(20)
        lat = 10 + n
        scores = [floor, floor + 2, floor + 5]
        times = [lat, lat + rng.randint(1, 7), lat + rng.randint(8, 16)]
        rows = list(zip(names, scores, times))
        rng.shuffle(rows)
        table = "\n".join(f"{k} | {s} | {t}" for k, s, t in rows)
        ask = ("Find the lowest p95 among builds passing at least" if review else
               rng.choice(["Pick the fastest build passing at least", "Minimize p95 subject to passing at least"]))
        for limit, winner in zip([floor, floor + 1, floor + 5, floor + 6], [fast, mid, slow, None]):
            prompt = (f"{ask} {limit} checks. Cite the numbers. If none qualify, explain why.\n"
                      f"Build | checks passed | p95 (ms)\n{table}")
            eligible = [(t, k) for k, s, t in rows if s >= limit]
            check(winner == (min(eligible)[1] if eligible else None))
            if winner is None:
                yield "recovery", prompt, f"None qualify. The highest score is {scores[-1]}, below {limit}."
            else:
                j = names.index(winner)
                answer = f"{winner} passes {scores[j]} checks and has the lowest qualifying p95 at {times[j]} ms."
                yield "answer", prompt, answer
    elif i % 3 == 1 and n % 2:
        # Switch the requested run or metric without changing the supplied evidence.
        target, other = rng.sample(["Slate", "Lime", "Coral", "Opal", "Brick", "Pearl"], 2)
        tags = rng.sample(["A", "B", "C", "D", "E"], 3)
        data = [(target, "training", 1200 + 7 * n), (target, "decoding", 22 + n),
                (other, "training", 950 + 7 * n)]
        notes = [f"[{tag}] {name} {mode} averaged {rate} tokens/s."
                 for tag, (name, mode, rate) in zip(tags, data)]
        rng.shuffle(notes)
        rule = ("Answer only from the excerpts. Cite the matching note." if review else
                rng.choice(["Use only these notes and cite the source.", "Quote the rate with its note ID."]))
        for name in (target, other):
            for mode in ("training", "decoding"):
                prompt = (f"What was {name}'s {mode} throughput? {rule} If absent, say what is missing.\n"
                          + "\n".join(notes))
                matches = [(tag, v) for tag, (k, m, v) in zip(tags, data) if (k, m) == (name, mode)]
                if matches:
                    (tag, rate), = matches
                    check(f"[{tag}] {name} {mode} averaged {rate} tokens/s." in notes)
                    yield "answer", prompt, f"{name} averaged {rate} tokens/s during {mode} [{tag}]."
                else:
                    check(name == other and mode == "decoding")
                    yield "recovery", prompt, f"Unknown. [{tags[2]}] reports {other}'s training rate only. Its decoding rate is missing."
    elif i % 3 == 1:
        key, units = rng.choice([("queue limit", "jobs"), ("timeout", "ms"), ("cache budget", "MiB")])
        rev = rng.randint(2, 15)
        a, b = 100 + n, 260 + n
        rule = ("Use the newest approved revision only." if review else
                rng.choice(["Ignore drafts. Use the latest approved revision.",
                            "Only the highest revision marked approved counts."]))
        records = [
            [("approved", rev, a), ("draft", rev + 1, b)],
            [("approved", rev, a), ("approved", rev + 1, b)],
            [("approved", rev, a), ("approved", rev, b)],
            [("draft", rev, a), ("draft", rev + 1, b)],
        ]
        rng.shuffle(records)
        for rows in records:
            rng.shuffle(rows)
            text = "\n".join(f"r{v} {status} — {value} {units}" for status, v, value in rows)
            prompt = (f"What is the {key}? {rule} Cite the revision. Flag disagreement within it or "
                      f"missing approval instead of guessing.\n{text}")
            highest = max((v for status, v, _ in rows if status == "approved"), default=None)
            values = {z for status, v, z in rows if status == "approved" and v == highest}
            if not values:
                check(all(s == "draft" for s, _, _ in rows))
                yield "recovery", prompt, f"Unknown. Both entries are drafts, so there is no approved {key}."
            elif len(values) > 1:
                check(rows[0][1] == rows[1][1] and rows[0][2] != rows[1][2])
                yield "recovery", prompt, f"Conflict at r{highest}. Approved entries list both {a} and {b} {units}."
            else:
                value, = values
                check(value == (b if ("approved", rev + 1, b) in rows else a))
                yield "answer", prompt, f"The approved {key} is {value} {units} at r{highest}."
    else:
        # Same numerical gain. Does the design isolate the named change?
        before = 30 + n
        after = before + rng.randint(2, 9)
        target = rng.choice(["QK normalization", "a logit cap", "gradient clipping", "a warmup", "a decay schedule"])
        ask = ("Does the comparison isolate the effect of" if review else
               rng.choice(["Did we isolate the effect of", "Does this pair of runs isolate"]))
        base = [8, 256, 7]
        for j in range(4):
            trial = base.copy()
            if j:
                trial[j-1] = [16, 512, 19][j-1]
            prompt = (f"{ask} {target}? Same evaluation items and unlisted settings. Give the change "
                      "in passes and one reason. One run per row.\n"
                      "Feature | batch | context | seed | passes\n"
                      f"off | 8 | 256 | 7 | {before}\n"
                      f"on | {trial[0]} | {trial[1]} | {trial[2]} | {after}")
            diff = [k for k, x, y in zip(["batch size", "context", "seed"], base, trial) if x != y]
            check(len(diff) == bool(j))
            if diff:
                answer = (f"No. Passes rose by {after - before}, but the {diff[0]} also changed "
                          f"from {base[j-1]} to {trial[j-1]}. Hold it fixed and rerun.")
            else:
                answer = (f"Yes, for this pair. Only the feature changed and passes rose by {after - before}. "
                          "Repeat with paired seeds to estimate variability.")
            yield "answer", prompt, answer


def _tools(i, rng, review):
    # Three policies see the same observation. Replay one with a different outcome.
    # Filename residues are distinct from verified_tasks' dev and test shards.
    offset = 100000 + (159999 if review else 0) + 900 * ((i * 163 + 17) % 173)
    primary, backup = (f"f{offset + 3 * n}.txt" for n in rng.sample(range(300), 2))
    code, alt = map(str, rng.sample(range(1000, 100000), 2))
    field = rng.choice(["build ID", "shard number", "job ID", "revision", "item count"])
    ask = (f"Fetch the {field} from {primary} first." if review else
           rng.choice([f"Read {primary} for the {field}.", f"Look up the {field} in {primary}.",
                       f"Start with {primary}. I need the {field}."]))
    missing, denied = "file missing", "permission denied"
    first = [missing, code, denied, missing, code][i % 5]
    fallback = rng.choice([alt, alt, alt, missing, denied]) if first != denied else alt
    errors = {"file missing": "MISSING", "permission denied": "DENIED"}
    policies = ["There is no backup." if review else rng.choice(["No backup exists.", "This is the only source."]),
                f"Never consult {backup}." if review else
                rng.choice([f"Do not read {backup}.", f"Ignore the backup {backup}."]),
                f"Only if absent, try {backup}." if review else
                rng.choice([f"If it is missing, try {backup} once.", f"Use {backup} only if the first file is missing."])]
    for policy, observed in [(0, first), (1, first), (2, first), (2, code if first == missing else missing)]:
        prompt = (f"{ask} {policies[policy]} Stop on any denial. Reply with the number only, "
                  f"DENIED on denial or MISSING if still absent. {TOOL_HINT}")
        reads = [(primary, observed)]
        if policy == 2 and observed == missing:
            reads.append((backup, fallback))
        last = reads[-1][1]
        answer = errors.get(last, last)
        check((len(reads) == 1) == (policy != 2 or observed == code or observed == denied))
        check(answer in ("MISSING", "DENIED") or answer.isdigit())
        yield ("recovery" if last in errors else "action"), prompt, answer, tuple(reads)


def _code(i, rng, review):
    # Render a small fixed Python grammar. Check bounds on concrete sequences.
    n = 2 + i // 3 + 35 * review
    ask = ("Replace the faulty return statement. Output just the Python line." if review else
           rng.choice(["Fix the bug. Return just the corrected line.", "Reply with one corrected Python line.",
                       "Patch only this line of Python. No explanation."]))
    name = rng.choice(["ids", "items", "tokens", "rows", "samples"])
    if i % 3 == 0:
        xs = list(range(3 * n + 30))
        for lo, hi in [(n, n), (n, n + 1), (n, 2 * n), (n, 2 * n + 1)]:
            prompt = (f"Keep indices {lo} through {hi}, both inclusive, in order. {ask}\n"
                      f"return {name}[{lo}:{hi}]")
            end = hi + 1
            check(xs[lo:end] == [x for j, x in enumerate(xs) if lo <= j <= hi])
            yield "answer", prompt, f"return {name}[{lo}:{end}]"
    elif i % 3 == 1:
        for sign, stride in [(1, 1), (1, 3), (-1, 1), (-1, 3)]:
            low, high = n, n + 12
            start, last = (low, high) if sign == 1 else (high, low)
            step, stop = sign * stride, last + sign
            prompt = (f"Produce a range from {start} through {last} inclusive with step {step}. {ask}\n"
                      f"return range({start}, {last}, {step})")
            check(list(range(start, stop, step)) == [start + k * step for k in range(12 // stride + 1)])
            yield "answer", prompt, f"return range({start}, {stop}, {step})"
    else:
        for width in range(4 * n, 4 * n + 4):
            prompt = (f"Count batches of size {width} for a nonnegative integer total. Count a short final "
                      f"batch too. Use integer arithmetic. {ask}\nreturn total // {width}")
            bump = width - 1
            for total in (0, 1, width - 1, width, width + 1, 3 * width, 10**18 + 1):
                batches = (total + bump) // width
                check((batches - 1) * width < total <= batches * width)
            yield "answer", prompt, f"return (total + {bump}) // {width}"


def _seraph(i, rng, review):
    w, h = rng.randint(12, 80), rng.randint(8, 55)
    x, b = 103 + i + 100 * review, rng.randint(1, 5)
    old = (x, b)
    delta = rng.randint(2, 9)
    stable = rng.choice(["paint color", "lighting", "surface finish", "texture"])
    moved = (x + delta, b) if i % 2 else (x, b + 1)
    change = f"anchor moves to {moved[0]} m" if i % 2 else f"bend increases to {moved[1]} mrad/m"
    if review:
        goals = ["Conform to the bend vertex by vertex.", "Move the entire shape as one solid."]
    else:
        goals = [rng.choice(["Follow the local curve at each corner.", "Let the panel deform with the bend.",
                             "Sample the local tangent at each vertex."]),
                 rng.choice(["Preserve all distances on the panel.", "Keep the panel rigid.",
                             "Apply one orientation to the entire panel."])]
    for rigid in (True, False):
        for new, event in [(old, stable + " changes"), (moved, change)]:
            prompt = (f"Seraph panel {w} by {h} m, anchor {x} m, bend {b} mrad/m. {goals[rigid]} "
                      f"Only the {event}. Each method has its own cached corners. Choose frame or warp "
                      "and reuse or refresh. Avoid extra work. Explain both choices briefly.")
            reason = ("One tangent keeps the panel rigid." if rigid else
                      "Each corner needs its own local tangent.")
            if old == new:
                why = f"The {stable} change leaves the corners unchanged."
            elif i % 2:
                why = f"Moving the anchor from {x} to {new[0]} m changes the corners."
            else:
                why = f"Changing the bend from {b} to {new[1]} mrad/m changes the corners."
            method = "frame" if rigid else "warp"
            action = "reuse" if new == old else "refresh"
            valid = valid_plans(old, new, w, h, rigid)
            best = {p for p in valid if p[1] == "reuse"} or valid
            check(best == {(method, action)})
            yield "answer", prompt, f"{method} {action}. {reason} {why}"


def _planning(i, rng, review):
    n = i // 3 + 25 * review
    ask = ("Include the arithmetic and units." if review else
           rng.choice(["Show the calculation.", "Give a short calculation.", "Show your arithmetic."]))
    if i % 3 == 0:
        size, length = rng.choice([2, 4, 8, 16]), rng.choice([128, 256, 512])
        updates = 21 + n
        for accum in (1, 2, 4, 8):
            prompt = (f"One device, {size} sequences per microbatch, {length} tokens each, no padding. "
                      f"Accumulate {accum} microbatches per update. How many training tokens "
                      f"in {updates} updates? {ask}")
            total = size * length * accum * updates
            check(divmod(total, size * length) == (updates * accum, 0))
            yield "answer", prompt, f"{size} × {length} × {accum} × {updates} = {total} tokens."
    elif i % 3 == 1:
        seconds = 300 + 10 * n
        speed = 100 * rng.randint(12, 64)
        for pause in (0, 15, 30, 60):
            prompt = (f"Suppose a run lasts {seconds} seconds including {pause} seconds of pauses. "
                      f"It processes {speed} tokens/s while active. How many tokens get processed? {ask}")
            active = seconds - pause
            total = active * speed
            check(total + speed * pause == speed * seconds)
            answer = f"{seconds} − {pause} = {active} active seconds. {active} × {speed} = {total} tokens."
            yield "answer", prompt, answer
    else:
        block = rng.choice([256, 512, 1024])
        full = 11 + 3 * n
        for extra in (-1, 0, 1, block - 1):
            cap = full * block + extra
            prompt = (f"I can spend at most {cap} supervised tokens. Each update uses exactly {block}. "
                      f"How many whole updates fit and how many tokens are left? {ask}")
            steps, rest = divmod(cap, block)
            check(steps * block + rest == cap and 0 <= rest < block)
            answer = f"{steps} updates, {rest} " + ("token" if rest == 1 else "tokens")
            yield "answer", prompt, f"{answer} left. {steps} × {block} + {rest} = {cap}."


BUILDERS = {"evidence": _evidence, "tools": _tools, "code": _code, "seraph": _seraph, "planning": _planning}


def scenarios(split, seed=SEED):
    if split not in ("train", "review"):
        raise ValueError("Expected train or review")
    review = split == "review"
    cases = []
    for family, count in GROUPS.items():
        for i in range(count // 10 if review else count):
            group = f"{split}-{family}-{i:03d}"
            variants = list(BUILDERS[family](i, random.Random(f"{seed}/{group}"), review))
            check(len(variants) == 4 and len({v[2] for v in variants}) > 1)
            for j, (kind, instruction, answer, *reads) in enumerate(variants):
                cases.append((group, Case(f"{group}-{j}", kind, family, instruction, answer, *reads)))
    random.Random(f"order/{split}/{seed}").shuffle(cases)
    return cases
