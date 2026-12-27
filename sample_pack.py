"""Build or verify the synthetic SFT pack. See recipebook/SAMPLE_PACK.md for usage."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tokenizers import Tokenizer

from prepare import ASSISTANT, END, END_TOOL_CALL, RESERVED_TOKENS, SPECIAL_TOKENS, TOOL, TOOL_CALL, USER
from sample_scenarios import GROUPS, SEED, scenarios
from sequence_eval import CALL
from sft_mix import encode_row
from verified_tasks import cases, turns


VERSION = "quality-v1"
CONTEXT = 256
OUTPUT_LIMIT = 64


def digest(data):
    return hashlib.sha256(data).hexdigest()


def serialize(record, indent=None):
    return (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=indent) + "\n").encode()


def dev_prompts():
    import frontier_eval
    import transfer_eval

    fixtures = [*cases("dev", 48), *transfer_eval.cases(48), *transfer_eval.cases(96, 8417),
                *(case for _, case in frontier_eval.cases())]
    return {row["prompt"] for case in fixtures for row in turns(case)}


def check_tokenizer(tok):
    markers = (USER, ASSISTANT, END, TOOL, TOOL_CALL, END_TOOL_CALL)
    if tok.get_vocab_size() > 65536 or any(tok.encode(t).ids != [tok.token_to_id(t)] for t in markers):
        raise ValueError("Expected a uint16 tokenizer with atomic role, tool and stop markers")
    return digest(tok.to_str().encode())


def materialize(split, tok, seed, blocked=(), context=CONTEXT):
    """Render complete transcripts and distinct supervision rows in a single pass."""
    counts, labels, by_kind, targets = Counter(), Counter(), Counter(), Counter()
    seen, rows, records = {}, [], []
    shared = longest = generated = 0
    for group, case in scenarios(split, seed):
        counts[case.family] += 1
        text = [case.instruction, case.answer, *(obs for _, obs in case.reads)]
        if any(t in s for s in text for t in SPECIAL_TOKENS + RESERVED_TOKENS):
            raise ValueError(f"Reserved marker in {case.id}")
        messages = [{"role": "user", "content": case.instruction}]
        cost = 0
        for j, row in enumerate(turns(case)):
            prompt, target = row["prompt"], row["completion"]
            if prompt in blocked:
                raise ValueError(f"Prompt overlap in {case.id}")
            item = encode_row(tok, row, context)
            if tok.decode(item.ids.tolist(), skip_special_tokens=False) != prompt + target:
                raise ValueError(f"Tokenizer is lossy for {row['id']}")
            cost += item.labels
            longest = max(longest, len(item.ids))
            messages.append({"role": "assistant", "content": target.removesuffix(END)})
            if row["kind"] == "action":
                match = CALL.fullmatch(target)
                filename, observation = case.reads[j]
                if not match or match[1] != filename:
                    raise ValueError(f"Invalid simulated read in {case.id}")
                messages.append({"role": "tool", "content": observation})
            # Only an identical tool call within the same group may be shared.
            if item.key in seen:
                if row["kind"] != "action" or seen[item.key] != (group, target):
                    raise ValueError(f"Ambiguous or duplicate prefix in {case.id}")
                shared += 1
                continue
            seen[item.key] = (group, target)
            rows.append(row)
            targets[target.removesuffix(END)] += 1
            labels[case.family] += item.labels
            by_kind[row["kind"]] += item.labels
        if cost > OUTPUT_LIMIT:
            raise ValueError(f"Episode {case.id} exceeds {OUTPUT_LIMIT} tokens")
        generated = max(generated, cost)
        records.append(dict(id=case.id, group_id=group, family=case.family, kind=case.kind, messages=messages))
    payload = b"".join(map(serialize, records))
    stats = dict(sha256=digest(payload), episodes=len(records), by_family=counts,
                 distinct_prompts=len(rows), shared_calls_removed=shared, distinct_targets=len(targets),
                 common_targets=targets.most_common(5), family_tokens=labels, kind_tokens=by_kind,
                 graded_tokens=sum(labels.values()), max_episode_output=generated, max_row_tokens=longest)
    return payload, stats, rows, records


def preview(manifest, review):
    lines = ["# Synthetic practice set", "",
             "Each group has four variants. The review examples below are fictional and share the "
             "training rules. All file reads are simulated. Use separate evaluations for transfer.", "",
             "| Skill | Train | Review | Train labels including stops | Label share |",
             "| --- | ---: | ---: | ---: | ---: |"]
    train = manifest["train"]
    for family in GROUPS:
        labels = train["family_tokens"][family]
        lines.append(f"| {family} | {train['by_family'][family]} | {manifest['review']['by_family'][family]} "
                     f"| {labels:,} | {labels / train['graded_tokens']:.1%} |")
    lines += ["", f"{train['distinct_prompts']:,} distinct training prefixes after collapsing "
              f"{train['shared_calls_removed']} shared calls. {train['graded_tokens']:,} supervised tokens.",
              "", "## When to read a backup", "",
              "Read the first four examples together. The first three change the backup policy. "
              "The fourth changes what the first read returns. A separate example shows a denial.", ""]
    examples = {r["id"]: r for r in review}
    picks = [*(f"tools-003-{i}" for i in range(4)), "tools-002-2", "evidence-000-1",
             "evidence-001-3", "evidence-002-3", "evidence-004-1", "evidence-004-3",
             "code-000-0", "code-001-3", "code-002-3", "seraph-000-3", "seraph-001-0",
             "planning-000-3", "planning-001-3", "planning-002-3"]
    for key in picks:
        record = examples["review-" + key]
        if key == "evidence-000-1":
            lines += ["## Evidence, repairs, geometry and training budgets", ""]
        lines += [f"### {record['id']}", "", "~~~text"]
        for message in record["messages"]:
            lines += [f"[{message['role']}]", message["content"], ""]
        lines += ["~~~", ""]
    return "\n".join(lines).encode()


def files(tok, seed):
    tokenizer = check_tokenizer(tok)
    blocked = dev_prompts()
    train, stats, rows, _ = materialize("train", tok, seed, blocked)
    review, qa, _, examples = materialize("review", tok, seed, blocked | {row["prompt"] for row in rows})
    manifest = dict(version=VERSION, seed=seed, tokenizer_sha256=tokenizer, vocab_size=tok.get_vocab_size(),
                    context=CONTEXT, output_limit=OUTPUT_LIMIT, screened_dev_prompts=len(blocked),
                    train=stats, review=qa, source="Synthetic, deterministic scenarios. No chat records.",
                    review_use="Manual inspection only. Shares training rules.")
    return {"train.jsonl": train, "review.jsonl": review, "manifest.json": serialize(manifest, indent=2),
            "PREVIEW.md": preview(manifest, examples)}


def load_train(directory, tok, context):
    """Validate only the training partition against a rebuild. No review access."""
    directory = Path(directory)
    info = json.loads((directory / "manifest.json").read_bytes())
    if info["version"] != VERSION or info["tokenizer_sha256"] != check_tokenizer(tok):
        raise ValueError("Sample pack version or tokenizer mismatch")
    expected, stats, rows, _ = materialize("train", tok, info["seed"], context=min(context, CONTEXT))
    if expected != (directory / "train.jsonl").read_bytes() or serialize(stats) != serialize(info["train"]):
        raise ValueError("Training pack does not match deterministic rebuild")
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    bundle = files(Tokenizer.from_file(args.tokenizer), args.seed)
    path = args.out / "samples.zip"
    if args.mode == "build":
        args.out.mkdir(parents=True, exist_ok=False)
        with ZipFile(path, "x") as archive:
            for name, data in bundle.items():
                (args.out / name).write_bytes(data)
                archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    with ZipFile(path) as archive:
        if archive.namelist() != list(bundle):
            raise ValueError("Unexpected archive contents")
        for name, expected in bundle.items():
            if (args.out / name).read_bytes() != expected or archive.read(name) != expected:
                raise ValueError(f"Mismatch in {name}")
    print(bundle["manifest.json"].decode())


if __name__ == "__main__":
    main()
