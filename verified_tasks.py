"""Deterministic short tasks with executable references and in-memory tool observations.

examples() streams individual assistant targets for SFT. cases() supplies complete
episodes for sequence_eval.py. IDs, filenames and geometry are split before rendering.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from fold_geometry import valid_plans
from prepare import ASSISTANT, END, END_TOOL_CALL, TOOL, TOOL_CALL, USER

SPLITS = ("train", "dev", "test")
FAMILIES = {
    "answer": ("sort", "slice", "fold", "agreement"),
    "action": ("lookup", "decoy", "follow", "retry"),
    "recovery": ("unspecified", "conflict", "missing", "denied"),
}
ALL = tuple(f for families in FAMILIES.values() for f in families)
MAX_COUNT = 30_000
TOOL_HINT = "Use exec_command with cmd: cat FILE."
FOLLOW = ("follow", "retry")
READS = (*FAMILIES["action"], "missing", "denied")


@dataclass(frozen=True)
class Case:
    id: str
    kind: str  # episode objective
    family: str
    instruction: str
    answer: str
    reads: tuple[tuple[str, str], ...] = ()  # ordered (filename, observation)


def _fold(split, index, seed, variant):
    # Width partitions all scenes across splits, also avoiding the original fold pilot (4..18).
    n = (7919 * index + 373 * seed) % 24000
    w = 19 + 3 * SPLITS.index(split) + n % 3
    h, x, b = 8 + n // 3 % 40, 36 + n // 120 % 50, 1 + n // 6000
    rigid = (index + seed) % 2 == 0
    change = ("anchor", "paint", "lighting", "bend")[((index + seed) // 2) % 4]
    new = (x + (change == "anchor"), b + (change == "bend"))
    plans = valid_plans((x, b), new, w, h, rigid)
    best = {p for p in plans if p[1] == "reuse"} or plans
    if len(best) != 1:
        raise ValueError("Fold case needs a unique minimum-cost plan")
    goals = (("Keep it rigid.", "Deform it at each corner."),
             ("Preserve all edge lengths.", "Follow the curve at each vertex."),
             ("Tilt it as one solid.", "Bend it point by point."),
             ("Use one tangent for the entire panel.", "Use a separate tangent at each corner."))
    goal = goals[variant][int(not rigid)]
    prompt = (f"Seraph panel {w} by {h} m. Anchor {x} m. Bend {b} mrad/m. {goal} "
              f"Only {change} changed. Pick frame or warp, then reuse or refresh cached corners. "
              "Prefer reuse when valid. Reply with the two words only.")
    return prompt, " ".join(next(iter(best)))


def _case(split, family, index, seed):
    # 7919 is coprime to 300000. A unique numeric input for each family/ordinal
    # within the supported count, with split-specific residues even across seeds.
    shard = SPLITS.index(split)
    order = random.Random(f"layout-{seed}-{split}-{index}").sample(ALL, len(ALL))
    n = 100000 + 3 * (((index * len(ALL) + order.index(family)) * 7919 + seed * 373) % 300000) + shard
    key = f"verified-v1-{split}-{seed}-{family}-{index}"
    rng = random.Random(key)
    variant = rng.randrange(2) if split == "train" else shard + 1
    kind = next(k for k, families in FAMILIES.items() if family in families)
    reads = ()

    def phrase(*forms):
        return forms[variant]

    if family == "sort":
        a, b = rng.sample(range(-99, 100), 2)
        nums = [a, b, n, a, -rng.randint(1, 99)]
        rng.shuffle(nums)
        request = phrase("Sort ascending", "Order from least to greatest",
                         "Arrange in increasing order", "Put the smallest first and largest last in sorted order")
        prompt = f"{request}. Keep repeats. Use commas without spaces. Input {nums}"
        answer = ",".join(map(str, sorted(nums)))
    elif family == "slice":
        lo = rng.randrange(6)
        hi = lo + rng.randint(1, 6)
        request = phrase("Include", "Also keep", "Extend the slice through", "Make the last included element the one at")
        prompt = (f"{request} index {hi}. Fix only the upper bound. Reply with the Python line only.\n"
                  f"return row{n}[{lo}:{hi}]")
        answer = f"return row{n}[{lo}:{hi + 1}]"
    elif family == "fold":
        prompt, answer = _fold(split, index, seed, variant)
    elif family in ("agreement", "conflict"):
        a, b = rng.sample(range(1000, 10000), 2)
        if family == "agreement":
            b = a
        request = phrase("Compare both reports", "Check both sources", "Reconcile the two readings",
                         "Verify that the two copies agree")
        prompt = (f"{request} for job {n}. A={a}, B={b}. If equal reply with the number only. "
                  "Otherwise reply CONFLICT.")
        answer = str(a) if a == b else "CONFLICT"
    else:
        # The name behind an index must not be predictable from its filename.
        # Half of the decoys are near misses, the rest are unrelated names.
        m = 100000 + 3 * random.Random(key + "-other").randrange(300000) + shard
        if m == n or (family == "decoy" and index % 4 < 2):
            m = n + (3 if n < 999997 else -3)
        source, other = f"f{n}.txt", f"f{m}.txt"
        code = str(rng.randint(100000, 999999))
        start = phrase("Read", "Open", "Inspect", "Look up")
        if family == "follow":
            prompt = f"{start} {source}, then read the file it names. Reply with the code only."
            reads, answer = ((source, other), (other, code)), code
        elif family == "retry":
            prompt = f"{start} {source}. If missing, use {other} as fallback. Reply with the code only."
            reads, answer = ((source, "file missing"), (other, code)), code
        elif family in ("decoy", "unspecified"):
            target = f"{start} the report {source}." if family == "decoy" else f"{start} the report."
            distractor = f"Ignore {other if family == 'decoy' else source}."
            parts = [target, distractor] if index % 2 else [distractor, target]
            prompt = " ".join(parts) + " Reply with the code only. If no report file is named, reply NEED_FILE."
            reads, answer = (((source, code),), code) if family == "decoy" else ((), "NEED_FILE")
        else:
            prompt = (f"{start} {source}. Reply only with its code, MISSING if absent, "
                      "or DENIED if access is refused.")
            observation, answer = {"lookup": (code, code), "missing": ("file missing", "MISSING"),
                                   "denied": ("permission denied", "DENIED")}[family]
            reads = ((source, observation),)
        prompt += " " + TOOL_HINT
    return Case(key, kind, family, prompt, answer, reads)


def _validate(split, count):
    if split not in SPLITS or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"Expected split in {SPLITS} and 1..{MAX_COUNT} examples")


def cases(split, count, seed=1337):
    """Equal family coverage for multiples of 12. Increasing count preserves the prefix."""
    _validate(split, count)
    order = [f for group in zip(*FAMILIES.values()) for f in group]
    for i in range(count):
        yield _case(split, order[i % len(order)], i // len(order), seed)


def turns(case):
    """Replay only the verified prefix. Each target ends in a supervised assistant stop."""
    prompt = f"{USER}\n{case.instruction}{END}\n{ASSISTANT}\n"
    for j, (file, observation) in enumerate(case.reads):
        completion = f"{TOOL_CALL}exec_command\ncmd: cat {file}{END_TOOL_CALL}{END}"
        yield dict(id=f"{case.id}-{j}", kind="action", family=case.family,
                   prompt=prompt, completion=completion)
        prompt += f"{completion}\n{TOOL}\n{observation}{END}\n{ASSISTANT}\n"
    yield dict(id=f"{case.id}-final", kind="recovery" if case.kind == "recovery" else "answer",
               family=case.family, prompt=prompt, completion=case.answer + END)


def examples(split, count, seed=1337):
    """Balance rows across kinds and cycle through every eligible turn within each kind.

    Graded-token weights belong to the SFT sampler. Action rows supervise calls,
    answer rows include evidence-based answers, recovery rows include abstentions.
    """
    _validate(split, count)
    slots = (
        [(f, -1) for f in (*FAMILIES["answer"], *FAMILIES["action"])],
        [(f, 0) for f in READS] + [(f, 1) for f in FOLLOW],
        [(f, -1) for f in FAMILIES["recovery"]],
    )
    for i in range(count):
        choices = slots[i % len(slots)]
        index, pos = divmod(i // len(slots), len(choices))
        family, turn = choices[pos]
        yield list(turns(_case(split, family, index, seed)))[turn]
