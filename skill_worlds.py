"""Train-only practice worlds for progressively harder, executable skills.

Each (skill, level, index) owns its own prompt and file slots. Reserve indices
0..7 for placement probes and start training at 100. No external calls are run.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import random
import re

from verified_tasks import Case, TOOL_HINT

SKILLS = ("sort", "agreement", "retry", "follow")
LEVELS = (1, 2, 3)
COUNT = 3000

_SORT = ("Sort ascending", "Order from least to greatest", "Put the numbers in ascending order")
_COMPARE = ("Compare the readings", "Check all reports", "Compare all the values")
_RETRY = ("Read the primary. Use the backup only if missing.",
          "Check the primary first. Read the backup only if the primary is missing.",
          "Try the primary. If it is missing, read the backup. Otherwise stop reading.")
_LINKS = ("", "Then read the file it names. ", "Then follow two file links to the code. ")
_END = "Reply with the code only. " + TOOL_HINT
_FILE = r"f[1-9][0-9]{5}\.txt"


@lru_cache(maxsize=2)
def _numbers(seed):
    # Sample without replacement so one file cannot be reused in a second
    # world, and a pointer cannot be inferred by adding a constant offset.
    count = len(SKILLS) * len(LEVELS) * COUNT * 3
    return random.Random(f"world-slots-{seed}").sample(range(300_000), count)


def _batch(n):
    # Alphabetic IDs keep unrelated digits out of short sorting exercises.
    return "".join(chr(97 + n // 26**i % 26) for i in range(4))


def case(skill, level, index, seed=7331) -> Case:
    """Build and verify one deterministic trajectory, independent of sample order."""
    if skill not in SKILLS or type(level) is not int or level not in LEVELS:
        raise ValueError("invalid skill or level")
    if type(index) is not int or not 0 <= index < COUNT or type(seed) is not int:
        raise ValueError("expected an integer seed and index in 0..2999")

    key = f"practice-train-{seed}-{skill}-{level}-{index}"
    rng = random.Random(key)
    # Cross two binary factors within each four consecutive examples. This
    # keeps tiny probes balanced without encoding the outcome in the wording.
    block = random.Random(f"layout-{seed}-{skill}-{level}-{index // 4}")
    slot = block.sample(range(4), 4)[index % 4]
    offset = ((SKILLS.index(skill) * 3 + level - 1) * COUNT + index) * 3
    numbers = _numbers(seed)[offset:offset + 3]
    batch = _batch(numbers[0])
    reads = ()
    kind = "answer"

    if skill == "sort":
        if level == 1:
            values = sorted(rng.sample(range(-9, 10), 2), reverse=bool(slot % 2))
        else:
            limit = 19 if level == 2 else 99
            values = [-rng.randint(1, limit), rng.randint(1, limit)]
            values.append(values[slot % 2])
            if level == 3:
                values.extend(rng.randint(-limit, limit) for _ in range(rng.randint(3, 5)))
            rng.shuffle(values)
        prompt = (f"Batch {batch}. {rng.choice(_SORT)}. Keep repeats. "
                  f"Use commas without spaces. Input {values}")
        answer = ",".join(map(str, sorted(values)))
    elif skill == "agreement":
        digits = 2 * level - 1 + slot // 2
        left = str(rng.randrange(10**(digits - 1), 10**digits))
        right = left
        if slot % 2:
            i = rng.randrange(digits)
            choices = "123456789" if not i else "0123456789"
            right = left[:i] + rng.choice(choices.replace(left[i], "")) + left[i+1:]
        values = [int(left)] * (2 if level == 1 else rng.randint(level + 1, 2 * level + 1))
        values[rng.randrange(len(values))] = int(right)
        prompt = (f"{rng.choice(_COMPARE)} for batch {batch}. Values {values}. "
                  "If equal reply with the number only. Otherwise reply CONFLICT.")
        answer = "CONFLICT" if slot % 2 else left
    else:
        kind = "action"
        names = [f"f{100000 + 3*n}.txt" for n in numbers]
        answer = str(rng.randint(100000, 999999))
        while f"f{answer}.txt" in names:
            answer = str(rng.randint(100000, 999999))
        if skill == "retry":
            roles = [f"Primary: {names[0]}.", f"Backup: {names[1]}."]
            if level > 1 and slot // 2:
                roles.reverse()
            prompt = " ".join([*roles, _RETRY[level - 1], _END])
            reads = (((names[0], "file missing"), (names[1], answer))
                     if slot % 2 else ((names[0], answer),))
        else:
            start = rng.choice(("Read", "Open", "Start with"))
            prompt = f"{start} {names[0]}. {_LINKS[level - 1]}{_END}"
            chain = names[:level] + [answer]
            reads = tuple(zip(chain, chain[1:]))
    world = Case(key, kind, skill, prompt, answer, reads)
    verify(world)
    return world


def verify(world: Case):
    """Check the transcript from its visible inputs, independently of generation.

    A valid action path visits only the instructed files and observed links.
    No filesystem or command execution is needed, even for malformed records.
    """
    def require(ok):
        if not ok:
            raise ValueError(f"invalid {world.family} trajectory")

    text = world.instruction
    if world.family == "sort":
        require(world.kind == "answer" and not world.reads)
        match = re.fullmatch(r"Batch [a-z]{4}\. (.+)\. Keep repeats\. Use commas without spaces\. "
                             r"Input \[(-?\d+(?:, -?\d+)+)\]", text)
        require(match and match[1] in _SORT)
        require(re.fullmatch(r"(?:0|-?[1-9][0-9]*)(?:,(?:0|-?[1-9][0-9]*))+", world.answer))
        original = list(map(int, match[2].split(", ")))
        result = list(map(int, world.answer.split(",")))
        require(Counter(original) == Counter(result))
        require(all(a <= b for a, b in zip(result, result[1:])))
    elif world.family == "agreement":
        require(world.kind == "answer" and not world.reads)
        match = re.fullmatch(r"(.+) for batch [a-z]{4}\. Values \[([0-9]+(?:, [0-9]+)+)\]\. "
                             r"If equal reply with the number only\. Otherwise reply CONFLICT\.", text)
        require(match and match[1] in _COMPARE)
        readings = match[2].split(", ")
        require(world.answer == (readings[0] if len(set(readings)) == 1 else "CONFLICT"))
    else:
        require(world.kind == "action" and text.endswith(_END))
        require(re.fullmatch(r"[1-9][0-9]{5}", world.answer))
        prefix = text.removesuffix(_END)
        if world.family == "retry":
            roles = re.fullmatch(rf"(Primary|Backup): ({_FILE})\. (Primary|Backup): ({_FILE})\. (.+) ", prefix)
            require(roles and roles[1] != roles[3] and roles[2] != roles[4] and roles[5] in _RETRY)
            files = {roles[1]: roles[2], roles[3]: roles[4]}
            primary, backup = files["Primary"], files["Backup"]
            require(world.reads in (((primary, world.answer),),
                                    ((primary, "file missing"), (backup, world.answer))))
            names = (primary, backup)
        else:
            require(world.family == "follow")
            match = re.fullmatch(rf"(?:Read|Open|Start with) ({_FILE})\. (.*)", prefix)
            require(match and match[2] in _LINKS)
            require(len(world.reads) == 1 + _LINKS.index(match[2]))
            expected = match[1]
            names = []
            for name, observation in world.reads:
                require(name == expected and name not in names and re.fullmatch(_FILE, name))
                names.append(name)
                expected = observation
            require(expected == world.answer)
        require(all(int(name[1:7]) % 3 == 1 and name[1:7] != world.answer for name in names))
