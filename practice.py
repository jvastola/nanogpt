"""Training-only variations on verified tasks. No development fixtures or model outputs."""
from __future__ import annotations

import random

from fold_geometry import valid_plans
from verified_tasks import Case, TOOL_HINT, examples as standard_examples, turns


def group(index, seed):
    """Return related worlds. Only the visible instruction or observed result changes."""
    key = f"practice-v1-train-{seed}-{index}"
    rng = random.Random(key)

    # Disjoint within a run, using the same residue as the original training shard.
    def number(offset):
        return 100000 + 3 * (((index * 10 + offset) * 7919 + seed * 373) % 300000)

    left, right, first, middle, last, main, backup = [f"f{number(j)}.txt" for j in range(7)]
    codes = list(map(str, rng.sample(range(100000, 1000000), 5)))
    result = {}

    def add(name, kind, text, answer, reads=()):
        if kind == "action" or name == "excluded":
            text += " " + TOOL_HINT
        result[name] = Case(f"{key}-{name}", kind, name, text, answer, reads)

    # Preserve filename position when changing relevance. Also drop both targets.
    take, skip = rng.choice([("Read", "Ignore"), ("Open", "Skip"), ("Select", "Disregard")])
    for j, name in enumerate(("left", "right", "excluded")):
        names = (left, right)
        text = " ".join(f"{take if i == j else skip} {f}." for i, f in enumerate(names))
        text += " Return the selected code alone or NEED_FILE if neither is allowed."
        if j == 2:
            add(name, "recovery", text, "NEED_FILE")
        else:
            add(name, "action", text, codes[j], ((names[j], codes[j]),))

    # Each link is disclosed only after the preceding call. Include short paths too.
    path = (first, middle, last) if index % 3 else (first, last)
    text = rng.choice([f"Start at {first}. Read every linked file until you find a number.",
                       f"Open {first}. While it gives a filename, open that file too."])
    add("links", "action", text + " Answer with the number only.", codes[2],
        tuple(zip(path, (*path[1:], codes[2]))))

    # A backup is conditional. Both worlds have the same first target, so train it once.
    clauses = [f"Check {main} first.", f"If it is missing, try {backup}."]
    if index % 2:
        clauses.reverse()
    text = " ".join(clauses) + " Give only the code."
    add("present", "action", text, codes[3], ((main, codes[3]),))
    add("absent", "action", text, codes[4], ((main, "file missing"), (backup, codes[4])))

    a, b = rng.sample(range(1000, 10000), 2)
    values = [a] * rng.randint(2, 5)
    for name in ("same", "different"):
        if name == "different":
            values[rng.randrange(len(values))] = b
        agree = len(set(values)) == 1
        text = (f"Compare measurements for batch {number(7)}. Values {values}. "
                "Respond with their common value or CONFLICT for a mismatch.")
        add(name, "answer" if agree else "recovery", text, str(a) if agree else "CONFLICT")

    stop = rng.randint(2, 16)
    lo = rng.randrange(stop)
    old = max(lo + 1, stop + rng.choice([-1, 0, 0, 1, 2]))
    var = rng.choice(["seq", "array", "data"]) + str(number(8))
    text = (f"Edit the end index to include everything through position {stop} (zero based). "
            f"Only return the fixed statement.\nreturn {var}[{lo}:{old}]")
    add("bound", "answer", text, f"return {var}[{lo}:{stop + 1}]")

    # No always-largest row ID in the list. Include negatives, zeros and multiplicities.
    nums = rng.sample(range(-90, 91), rng.randint(2, 6))
    nums.append(rng.choice(nums + [0]))
    rng.shuffle(nums)
    text = (f"Batch {number(9)}. Sort these numbers low to high. Retain duplicates. "
            f"Return comma-delimited numbers only, no spaces. {nums}")
    add("order", "answer", text, ",".join(map(str, sorted(nums))))

    width, height = 60 + index % 20, 10 + index // 20
    x, b = rng.randint(70, 110), rng.randint(1, 4)
    rigid = index % 2 == 0
    changed = ("paint", "anchor", "lighting", "bend")[(index // 2) % 4]
    new = (x + (changed == "anchor"), b + (changed == "bend"))
    plans = valid_plans((x, b), new, width, height, rigid)
    best = {p for p in plans if p[1] == "reuse"} or plans
    if len(best) != 1:
        raise ValueError("ambiguous geometry")
    goal = "Keep the panel rigid as one piece." if rigid else "Bend at every vertex independently."
    text = (f"Panel size {width} x {height} m, anchor {x} m, bend {b} mrad/m. "
            f"{goal} Change only {changed}. Output frame or warp and reuse or refresh. "
            "Keep cached corners if valid.")
    add("panel", "answer", text, " ".join(next(iter(best))))
    return result


def examples(count, seed=1337):
    """Alternate standard triples with variations, keeping the same kind quotas."""
    standard = standard_examples("train", count, seed)
    # Advance the original streams independently so replacing an answer never
    # changes the corresponding action or recovery. Shuffle the substitution
    # positions to avoid aliasing with the eight-family cycle of the originals.
    slots = {}
    for i, row in enumerate(standard):
        index, pos = divmod(i, 54)
        if pos == 0:
            rows = {k: list(turns(v)) for k, v in group(index, seed).items()}
            answers = [rows[k][-1] for k in ("same", "bound", "order", "panel", "left", "right",
                                              "links", "present", "absent")]
            actions = [rows[k][0] for k in ("left", "right", "present")]
            actions += [rows["absent"][1], *rows["links"][:-1]]
            recoveries = [rows[k][-1] for k in ("excluded", "different")]
            rng = random.Random(f"slots-{seed}-{index}")
            slots = {}
            for j, items in enumerate((answers, actions, recoveries)):
                slots.update(zip(rng.sample(range(j, 54, 3), len(items)), items))
        yield slots.get(pos, row)
