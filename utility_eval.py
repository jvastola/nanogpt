"""End-to-end local development evaluation. No model output ever goes to a shell.

    OMP_NUM_THREADS=2 python utility_eval.py --out out-utility --model air=out/ckpt.pt

Local reports can contain text emitted by personal checkpoints. Keep them private.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time

import torch

import prepare as P
import project_reader
import sampling
from project_reader import ROOT
from reader_server import Reader
import sequence_eval
import transfer_eval
import tool_utility


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def tasks(name):
    items = json.loads((ROOT / "evals" / f"{name}_tasks.json").read_text())
    if not items or len({t["id"] for t in items}) != len(items):
        raise ValueError("Need unique task IDs")
    return items


def visible_answer(text):
    """Assess assistant prose only. Never save hidden spans or tool payloads."""
    for opening, closing in ((P.THINK, P.END_THINK), (P.TOOL_CALL, P.END_TOOL_CALL)):
        text = re.sub(re.escape(opening) + ".*?(?:" + re.escape(closing) + r"|\Z)", "", text, flags=re.S)
    for marker in P.SPECIAL_TOKENS + P.RESERVED_TOKENS:
        text = text.partition(marker)[0]
    return P.redact(text).strip()


def chat_trial(reader, question, seed, limit=96):
    tok = reader.tok
    prompt = f"{P.USER}\n{question}{P.END}\n{P.ASSISTANT}\n"
    ids = tok.encode(prompt).ids
    if len(ids) + limit > reader.capacity:
        raise ValueError("Chat task would roll the context")
    stop = {tok.token_to_id(t) for t in (P.END, P.EOT)}
    cfg = sampling.SamplerConfig.preset("dry", stop)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        result = list(sampling.generate(reader.model, ids, limit, cfg, stop, use_cache=True))
    ended = result[-1] in stop
    raw = tok.decode(result[:-1] if ended else result, skip_special_tokens=False)
    text = visible_answer(raw)
    stats = sampling.repetition_stats(text)
    return dict(text=text, tokens=len(result), stop="end" if result[-1] == tok.token_to_id(P.END)
                else "eot" if ended else "limit", thinking=P.THINK in raw, tool=P.TOOL_CALL in raw,
                repeated=bool(stats["loop"] or stats["rep4"] >= 0.25 or re.search(r"(.{2,48})\1{3,}", text)),
                seed=seed)


def chat_suite(reader, jobs, seeds):
    rows = []
    for seed in seeds:
        for job in jobs:
            # Per-question seeds make results invariant to fixture order.
            value = int(fingerprint([seed, job["id"]])[:15], 16)
            sample = chat_trial(reader, job["question"], value)
            rows.append(dict(task=job["id"], family=job["family"], run=seed, **sample))
    return dict(cases_sha256=fingerprint(jobs), total=len(rows), empty=sum(not r["text"] for r in rows),
                stops=Counter(r["stop"] for r in rows), repeated=sum(r["repeated"] for r in rows),
                tool=sum(r["tool"] for r in rows), generated_tokens=sum(r["tokens"] for r in rows), rows=rows)


def blind_review(reports, jobs):
    lookup = {t["id"]: t for t in jobs}
    indexed = [(name, row) for name, r in reports.items() for row in r["rows"]]
    random.Random(7119).shuffle(indexed)
    samples, key = [], {}
    for i, (name, row) in enumerate(indexed):
        uid = f"R{i+1:03d}"
        samples.append(dict(**lookup[row["task"]], review_id=uid, response=row["text"]))
        key[uid] = dict(model=name, seed=row["run"], task=row["task"], digest=fingerprint(samples[-1]))
    return samples, key


def score_review(samples, key, grades):
    """Independent, binary judgments for intelligibility, relevance and task success."""
    if set(grades) != set(key) or {s["review_id"] for s in samples} != set(key) or len(samples) != len(key):
        raise ValueError("Grade each sample exactly once")
    results = {}
    for sample in samples:
        uid = sample["review_id"]
        record = key[uid]
        if fingerprint(sample) != record["digest"]:
            raise ValueError("Review text changed after blinding")
        grade = grades[uid]
        if grade not in {"000", "010", "100", "110", "111"} or (not sample["response"] and grade != "000"):
            raise ValueError(f"Invalid coherence, relevance or success rating for {uid}")
        scores = results.setdefault(record["model"], Counter())
        scores.update(total=1, coherent=int(grade[0]), relevant=int(grade[1]), success=int(grade[2]))
    return results


def project_suite(reader, jobs):
    """Score exact evidence separately from answers, including plausible unsupported requests."""
    report = project_reader.evaluate(reader.library, reader.tok, reader.capacity, jobs)
    report["cases_sha256"] = fingerprint(jobs)
    report["library_sha256"] = fingerprint([vars(item[0]) for item in reader.library.rows])
    report["search_code_sha256"] = hashlib.sha256((ROOT / "project_reader.py").read_bytes()).hexdigest()
    latencies, drafts, masked = [], Counter(), Counter()
    for job, detail in zip(jobs, report["details"], strict=True):
        start = time.perf_counter()
        result = reader.query({"question": job["question"]})
        latencies.append((time.perf_counter() - start) * 1000)
        hits = result["matches"]
        detail.update(id=job["id"], family=job["family"], citations=[
            dict(source=h["source"], line=h["line"], included=h["included"]) for h in hits])
        if not any(hit["included"] for hit in hits):
            continue
        for mode, counts in (("normal", drafts), ("text_only", masked)):
            draft = reader.draft(result["prompt"], result["reserve"], text_only=mode == "text_only")
            reason = project_reader.draft_warning(draft, hits)
            detail[mode] = dict(withheld=reason, stop=draft["stop"], output=visible_answer(draft["text"]))
            counts["attempts"] += 1
            counts["withheld"] += int(bool(reason))
            if job["source"] is None:
                counts["unsupported_released"] += int(not reason)
                continue
            cited = set(re.findall(r"\[(\d+)\]", draft["text"]))
            support = any(str(h["number"]) in cited and h["included"] and
                          h["source"] == job["source"] and job["contains"] in " ".join(h["text"].split())
                          for h in hits)
            counts["released_with_expected_phrase_and_source"] += int(
                not reason and support and job["contains"] in " ".join(draft["text"].split()))
    report.update(drafts=drafts, text_only=masked, median_search_ms=statistics.median(latencies))
    return report


def tool_suite(reader, seeds):
    reply = sequence_eval.greedy_policy(reader.model, reader.tok)
    control = tool_utility.rule_policy(reader.tok)
    runs, controls = [], []
    for seed in seeds:
        tool_utility.verify(reader.tok, seed)
        for policy, output in [(control, controls), (reply, runs)]:
            start = time.perf_counter()
            result = tool_utility.evaluate(policy, seed)
            output.append(dict(**result, seconds=time.perf_counter() - start))
        if runs[-1]["cases_sha256"] != controls[-1]["cases_sha256"]:
            raise ValueError("Control and model received different episodes")
    return dict(engineering=runs, control=controls, transfer=transfer_eval.evaluate(reply, 96, 8417))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="NAME=checkpoint.pt, repeat for comparisons")
    parser.add_argument("--grade", type=Path, help="score a review ID to rating JSON file against an existing --out")
    parser.add_argument("--out", type=Path, required=True, help="new local output directory")
    parser.add_argument("--suites", nargs="+", choices=("chat", "project", "tools"), default=["chat", "project", "tools"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 1338])
    args = parser.parse_args()
    if args.grade:
        if args.model:
            parser.error("Grade an existing run separately")
        samples = json.loads((args.out / "blind-review.json").read_text())
        key = json.loads((args.out / "review-key.json").read_text())
        print(json.dumps(score_review(samples, key, json.loads(args.grade.read_text())), indent=2))
        return
    if not args.model:
        parser.error("Provide at least one --model or grade an existing run")
    checkpoints = {}
    for arg in args.model:
        name, sep, path = arg.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in checkpoints or not Path(path).is_file():
            parser.error("Expected a unique name and existing checkpoint")
        checkpoints[name] = Path(path)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct seeds")
    args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
    reports = {}
    for name, path in checkpoints.items():
        reader = Reader(path, "cpu")
        with path.open("rb") as f:
            checkpoint_hash = hashlib.file_digest(f, "sha256").hexdigest()
        run = dict(checkpoint=str(path), sha256=checkpoint_hash,
                   context=reader.capacity, step=reader.info["iteration"], torch=str(torch.__version__),
                   tokenizer_sha256=fingerprint(reader.tok.to_str()))
        for suite in dict.fromkeys(args.suites):
            start = time.perf_counter()
            if suite == "chat":
                jobs = tasks("coherence")
                run[suite] = reports[name] = chat_suite(reader, jobs, args.seeds)
            elif suite == "project":
                run[suite] = project_suite(reader, tasks("project"))
            else:
                run[suite] = tool_suite(reader, args.seeds)
            run[suite]["seconds"] = time.perf_counter() - start
            print(name, suite, round(run[suite]["seconds"], 2), "seconds", flush=True)
        write(args.out / (name + ".json"), run)
    if reports:
        samples, key = blind_review(reports, jobs)
        write(args.out / "blind-review.json", samples)
        write(args.out / "review-key.json", key)


if __name__ == "__main__":
    main()
