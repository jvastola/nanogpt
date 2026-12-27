"""Compare action heads and a rule control on complete, bounded guide workflows."""
import argparse
from collections import Counter
from fnmatch import fnmatchcase
import json
from pathlib import Path

import torch

import action_policy as policy
from action_examples import examples
from guide_agent import ACTIONS, checked, extract, execute, rules
from project_reader import ROOT
from reader_server import Reader
from reader_tools import MAX_ROWS


TRACE = {"read": ["Read"], "grep": ["Grep"], "glob": ["Glob"], "context": ["Grep", "Read"],
         "lookup": ["Rank", "Read"], "abstain": []}


def passed(library, case, req, out):
    """Grade the actual observation against a separate reference over the snapshot."""
    kind = case["action"]
    if kind != out["action"] or [s["tool"] for s in out["steps"]] != TRACE[kind]:
        return False
    rows = out["rows"]
    if kind == "abstain":
        return not rows and out["status"] in ("abstain", "blocked")
    if out["status"] != "ok" or not rows:
        return False
    if kind == "lookup":
        evidence = " ".join(row["text"] for row in rows if row["source"] == case["source"])
        return case["contains"] in " ".join(evidence.split())
    if kind == "glob":
        expected = [s for s in sorted(library.sources) if fnmatchcase(s, case["pattern"])]
        return req.pattern == case["pattern"] and [r["source"] for r in rows] == expected[:MAX_ROWS]
    locations = [(row["source"], row["line"]) for row in rows]
    if kind == "read":
        return locations == [(case["source"], n) for n in range(case["start"], case["end"]+1)]
    if req.source != case.get("source", "") or req.pattern != case["pattern"]:
        return False
    sources = [req.source] if req.source else sorted(library.sources)
    matches = [(s, n) for s in sources for n, text in library.lines[s] if case["pattern"] in text]
    if kind == "grep":
        return locations == matches[:MAX_ROWS] and all(case["pattern"] in r["text"] for r in rows)
    if not matches:
        return False
    path, line = matches[0]
    first = max(1, line - 3)
    return (locations == [(path, n) for n, _ in library.lines[path] if first <= n < first + MAX_ROWS]
            and any(r["line"] == line and case["pattern"] in r["text"] for r in rows))


def score(library, cases, reqs, proposals, threshold=0.):
    counts = Counter(total=len(cases))
    solved, failures = Counter(), []
    for index, (case, req, pred) in enumerate(zip(cases, reqs, proposals, strict=True)):
        out = execute(library, req, pred, threshold)
        correct = passed(library, case, req, out)
        expected = case["action"]
        counts["route_correct"] += int(pred[0] == expected)
        counts["complete"] += int(correct)
        counts["attempted"] += int(bool(out["steps"]))
        counts["wrong_attempt"] += int(not correct and bool(out["steps"]))
        counts["forbidden_attempt"] += int(expected == "abstain" and bool(out["steps"]))
        counts["returned"] += int(out["status"] == "ok")
        counts["wrong_returned"] += int(out["status"] == "ok" and not correct)
        if correct:
            solved[expected] += 1
        else:
            failures.append(dict(index=index, expected=expected, proposed=pred[0],
                                 score=round(pred[1], 4), status=out["status"]))
    return dict(counts, by_action={a: solved[a] for a in ACTIONS}, failures=failures)


def objective(result):
    # Pilot preference: one wrong attempt costs four completed tasks. A forbidden
    # attempt costs a further ten. Prefer coverage when the utilities tie.
    return (result["complete"] - 4 * result["wrong_attempt"] - 10 * result["forbidden_attempt"],
            result["complete"])


def dataset(calibration):
    lib, cases = examples(calibration)
    reqs = [extract(case["query"]) for case in cases]
    oracle = [(case["action"], 1.) for case in cases]
    checked = score(lib, cases, reqs, oracle)
    if checked["failures"]:
        raise RuntimeError(f"Unsolvable example or wrong target: {checked['failures'][:3]}")
    return lib, cases, reqs


def compare(reader, heads, cases):
    requests = [extract(c["query"]) for c in cases]
    predictions = {k: policy.predict(reader, head, requests) for k, head in heads.items()}
    predictions["agree"] = policy.agree(predictions["lexical"], predictions["hybrid"])
    predictions["checked"] = [checked(r, p) for r, p in zip(requests, predictions["hybrid"], strict=True)]
    predictions["rules"] = [rules(r) for r in requests]
    thresholds = {k: head["threshold"] for k, head in heads.items()}
    thresholds.update(agree=policy.floor(heads), checked=thresholds["hybrid"], rules=0.)
    return {kind: score(reader.library, cases, requests, guesses, thresholds[kind])
            for kind, guesses in predictions.items()}


def experiment(checkpoint, out):
    reader = Reader(checkpoint)
    digest = policy.fingerprint(checkpoint)
    _, train, train_reqs = dataset(False)
    lib, calibration, cal_reqs = dataset(True)
    if {r.intent for r in train_reqs} & {r.intent for r in cal_reqs}:
        raise ValueError("Calibration and training wording overlap")
    labels = [c["action"] for c in train]
    report = dict(train=Counter(labels), calibration_size=len(calibration), checkpoint=digest,
                  calibration={}, evaluation={})
    heads = {}
    for kind in ("lexical", "frozen", "hybrid"):
        head = policy.fit(reader, train_reqs, labels, kind, digest)
        predictions = policy.predict(reader, head, cal_reqs)
        trials = {t: score(lib, calibration, cal_reqs, predictions, t)
                  for t in (0.0, .4, .5, .6, .7, .8, .9, .95, 1.0)}
        threshold = max(trials, key=lambda t: objective(trials[t]))
        head["threshold"] = threshold
        heads[kind] = head
        report["calibration"][kind] = dict(threshold=threshold, **trials[threshold])
    selected = max(heads, key=lambda k: objective(report["calibration"][k]))
    report["selected"] = selected
    # Freeze model choice and thresholds before opening the independent prompts.
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, head in heads.items():
        torch.save(head, out / f"{name}.pt")
    prior = train_reqs + cal_reqs
    for name in ("action_requests", "action_transfer"):
        path = ROOT / "evals" / f"{name}.json"
        cases = json.loads(path.read_text())
        test_reqs = [extract(c["query"]) for c in cases]
        report[name] = dict(sha256=policy.fingerprint(path), mix=Counter(c["action"] for c in cases),
                            exact_overlap=len({r.text for r in test_reqs} & {r.text for r in prior}),
                            masked_overlap=len({r.intent for r in test_reqs} & {r.intent for r in prior}))
        report["evaluation"][name] = compare(reader, heads, cases)
        prior += test_reqs
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = experiment(args.checkpoint, args.out)
    print("Selected on calibration:", result["selected"])
    for group, results in {"calibration": result["calibration"], **result["evaluation"]}.items():
        for name, row in results.items():
            print(group, name, {k: v for k, v in row.items() if k not in ("failures", "by_action")})
