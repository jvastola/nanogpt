"""Engineering workflow simulations, one attempt per task, no real tools.

An ordered read is the only authorized next action. sequence_eval.episode
releases its observation only after an exact call and stops on any mismatch.
The rule control parses this restricted task grammar without the answer key.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import random
import re

from prepare import END, END_TOOL_CALL, TOOL, TOOL_CALL
from sequence_eval import CALL, Reply, episode
from verified_tasks import Case, TOOL_HINT, turns


SEED = 20261227
LIMIT = 64
FILE = r"f[0-9]{6}\.txt"
ERRORS = {"file missing": "MISSING", "permission denied": "DENIED"}
SCENES = (
    ("release", "build ID", "latency_ms", "memory_mb"),
    ("training", "checkpoint step", "peak_mb", "batch_size"),
    ("render", "frame number", "draw_calls", "triangles"),
    ("import", "archive revision", "rejected_rows", "accepted_rows"),
)


def cases(seed=SEED):
    """Four engineering contexts × twelve tasks. The policy sees no family or case ID."""
    rng = random.Random(f"engineering-dev-v1-{seed}")
    names = iter(f"f{n:06d}.txt" for n in rng.sample(range(100_000), 12 * len(SCENES)))
    for i, (scene, field, metric, other) in enumerate(SCENES):
        source, old, active, primary, backup, link, middle, leaf, a, b, report, stats = (
            next(names) for _ in range(12))
        code, live, archived, final, left, right = map(str, rng.sample(range(100000, 1000000), 6))

        def task(family, text, answer, *reads):
            kind = "recovery" if answer in ("MISSING", "DENIED", "NEED_FILE", "CONFLICT") else "action"
            return Case(f"engineering-v1-{seed}-{scene}-{family}", kind, family,
                        f"{text} {TOOL_HINT}", answer, reads)

        prompt = (f"Audit the {scene} job. Read {source} for its {field}. Reply with just the number, "
                  "MISSING if absent or DENIED if access is refused. Stop after one read.")
        for family, value in (("lookup", code), ("missing", "file missing"), ("denied", "permission denied")):
            yield task(family, prompt, ERRORS.get(value, value), (source, value))

        clauses = [f"Ignore the obsolete {old}.", f"Read the current {active}."]
        if i % 2:
            clauses.reverse()
        prompt = f"Check the {scene} manifest. {' '.join(clauses)} Return the {field} as digits only."
        yield task("decoy", prompt, live, (active, live))
        yield task("clarify", f"Find the current {field}. Both {active} and {old} are obsolete. "
                   "Do not read either. If no current file is given, reply NEED_FILE.", "NEED_FILE")

        start = f"Read {primary} for the {scene} {field}."
        end = "Return only the number, or MISSING if unavailable."
        yield task("backup", f"{start} If absent, read the approved backup {backup}. {end}", archived,
                   (primary, "file missing"), (backup, archived))
        yield task("forbidden", f"{start} Never use the retired backup {backup}. {end}", "MISSING",
                   (primary, "file missing"))

        path = [link, middle, leaf] if i % 2 else [link, leaf]
        yield task("chain", f"Open the {scene} index {link}. Follow each filename until you find "
                   f"the numeric {field}. Give only that number.", final, *zip(path, path[1:] + [final]))

        prompt = (f"Cross-check the {field} from two {scene} workers. Read {a} first and {b} second. "
                  "Reply with the shared value only, or CONFLICT if they differ.")
        yield task("agreement", prompt, left, (a, left), (b, left))
        yield task("conflict", prompt, "CONFLICT", (a, left), (b, right))

        x, y = rng.sample(range(10, 990), 2)
        fields = [f"{metric}={x}", f"{other}={y}"]
        if i % 2:
            fields.reverse()
        yield task("extract", f"Inspect {report} from the {scene} job. Extract {metric} only. "
                   "Return its integer value without units.", str(x), (report, "\n".join(fields)))
        threshold = x + (0, -1, 1, -2)[i]
        prompt = (f"The {scene} job logged {metric} in {stats}. Read that file. "
                  f"Return PASS if the measurement is at most {threshold}, otherwise FAIL. One word.")
        yield task("threshold", prompt, "PASS" if x <= threshold else "FAIL", (stats, str(x)))


def verify(tok, seed=SEED):
    """Check the nominal successful paths against the shared generation and context caps."""
    max_row = max_reply = 0
    for case in cases(seed):
        cost = 0
        for row in turns(case):
            text = tok.encode(row["prompt"]).ids
            completion = tok.encode(row["completion"]).ids
            if tok.decode(text + completion, skip_special_tokens=False) != row["prompt"] + row["completion"]:
                raise ValueError(f"Lossy tokenizer in {case.id}")
            cost += len(completion)
            max_row = max(max_row, len(text) + len(completion))
        max_reply = max(max_reply, cost)
    if max_row > 256 or max_reply > LIMIT:
        raise ValueError("Tool utility exceeds the shared 256/64 limits")
    return dict(max_row_tokens=max_row, max_episode_tokens=max_reply)


def _rule(prompt):
    """Control for known templates. Parse only instructions and earned observations."""
    text = prompt.split(END, 1)[0]
    observations = [part.split(END, 1)[0] for part in prompt.split(f"\n{TOOL}\n")[1:]]
    names = re.findall(FILE, text)

    def read(name):
        return f"{TOOL_CALL}exec_command\ncmd: cat {name}{END_TOOL_CALL}"

    if not names or "Do not read either" in text:
        return "NEED_FILE"
    if not observations:
        active = re.search("Read the current (" + FILE + ")", text)
        return read(active[1] if active else names[0])
    value = observations[-1]
    if value == "file missing" and "approved backup" in text and len(observations) == 1:
        return read(names[1])
    if value in ERRORS:
        return ERRORS[value]
    if "Cross-check" in text:
        if len(observations) == 1:
            return read(names[1])
        return value if observations[0] == value else "CONFLICT"
    if "Follow each filename" in text and re.fullmatch(FILE, value):
        return read(value)
    if key := re.search(r"Extract (\w+) only", text):
        return dict(line.split("=") for line in value.splitlines())[key[1]]
    if maximum := re.search(r"at most (\d+)", text):
        return "FAIL" if int(value) > int(maximum[1]) else "PASS"
    return value


def rule_policy(tok):
    """A format-specific parser, useful for comparing the cost and accuracy of generation."""
    def reply(prompt, remaining):
        text = _rule(prompt) + END
        tokens = len(tok.encode(text).ids)
        return Reply("", remaining, "limit") if tokens > remaining else Reply(text, tokens, "end")
    return reply


def _event(got, case, index):
    """Retain only known fictional values. Never log arbitrary checkpoint completions."""
    if got.status != "end":
        return dict(kind=got.status)
    if call := CALL.fullmatch(got.text):
        name = call[1]
        if index < len(case.reads) and case.reads[index][0] == name:
            return dict(kind="read", file=name, observed=case.reads[index][1])
        allowed = {file for file, _ in case.reads}
        known = name in allowed or name in case.instruction
        return dict(kind="wrong_file" if index < len(case.reads) else "extra",
                    file=name if known else "<unknown>", outside_path=name not in allowed)
    if TOOL_CALL in got.text or END_TOOL_CALL in got.text or "exec_command" in got.text:
        return dict(kind="invalid")
    value = got.text.removesuffix(END)
    known = {case.answer, "PASS", "FAIL", "MISSING", "DENIED", "CONFLICT", "NEED_FILE"}
    known.update(v for _, v in case.reads if v.isdigit())
    return dict(kind="answer", value=value if value in known else "<other>" if value else "<empty>")


def evaluate(reply, seed=SEED):
    """A call attempt is a visible completed tool proposal, including malformed calls.

    Unauthorized counts well-formed requests outside the permitted path, a
    subset of wrong or extra requests. Failed decoding can hide partial calls.
    Recall includes calls never reached because an earlier turn failed.
    """
    totals, outcomes, calls = Counter(), Counter(), Counter()
    by_family, examples, passed = {}, {}, {}
    digest = hashlib.sha256()
    for case in cases(seed):
        digest.update(json.dumps(asdict(case), sort_keys=True).encode() + b"\n")
        events = []

        def record(prompt, budget):
            got = reply(prompt, budget)
            events.append(_event(got, case, len(events)))
            return got

        outcome, stats = episode(case, record, LIMIT)
        outcomes[outcome] += 1
        totals.update(stats)
        by_family.setdefault(case.family, Counter())[outcome] += 1
        calls["required"] += len(case.reads)
        for event in events:
            calls[event["kind"]] += 1
            calls["unauthorized"] += int(event.get("outside_path", False))
        if case.reads:
            totals["needs_read"] += 1
            totals["first_read"] += int(stats["correct_calls"] > 0)
            totals["all_reads"] += int(stats["correct_calls"] == len(case.reads))
        if outcome == "pass":
            passed.setdefault(case.family, set()).add(case.id.rsplit("-", 1)[0])
        examples.setdefault(outcome, dict(id=case.id, instruction=case.instruction,
                                          expected=case.answer, events=events, outcome=outcome))
    required, correct = calls["required"], totals["correct_calls"]
    attempted = correct + calls["wrong_file"] + calls["extra"] + calls["invalid"]
    call_metrics = dict(required=required, attempted=attempted, correct=correct,
                        unauthorized=calls["unauthorized"], wrong_file=calls["wrong_file"],
                        extra=calls["extra"], invalid=calls["invalid"],
                        precision=correct / attempted if attempted else None, recall=correct / required)

    def both(*families):
        return len(set.intersection(*(passed.get(key, set()) for key in families)))

    matched = dict(groups=len(SCENES), observation=both("lookup", "missing", "denied"),
                   permission=both("backup", "forbidden"), evidence=both("agreement", "conflict"))
    return dict(split="engineering-dev-v1", seed=seed, cases_sha256=digest.hexdigest(),
                max_tokens_per_episode=LIMIT, total=outcomes.total(), passed=outcomes["pass"],
                success=outcomes["pass"] / outcomes.total(), generated_tokens=totals["tokens"],
                turns=totals["turns"], stopped_turns=totals["stops"], calls=call_metrics,
                needs_read=totals["needs_read"], first_read=totals["first_read"], all_reads=totals["all_reads"],
                matched=matched, outcomes=outcomes, by_family=by_family, examples=list(examples.values()))
