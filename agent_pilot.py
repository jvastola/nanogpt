"""Build synthetic assistant SFT data for the in-memory tasks in agent_tasks.py."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

import agent_tasks as tasks
import prepare as P


def demonstration(task):
    turns = [("user", task.prompt)]
    for filename in task.reads:
        turns.extend([("tool_call", f"exec_command\ncmd: cat {filename}"), ("tool_result", task.files[filename])])
    turns.append(("assistant", task.answer))
    return P.format_conversation(turns)


def datasets(count):
    # Reserve prompts for all supported evaluation sizes. Some lookup prompts can collide
    # even though the underlying file contents are different.
    reserved = {t.prompt for split in ("dev", "test") for t in tasks.fixtures(split, 100)}
    for split, n in [("val", max(32, count // 8)), ("train", count)]:
        seen = Counter()
        rows = []
        for task in tasks.fixtures(split, 3 * n):
            if task.prompt in reserved or seen[task.kind] == n:
                continue
            reserved.add(task.prompt)
            rows.append(task)
            seen[task.kind] += 1
            if len(rows) == n * 3:
                break
        if len(rows) != n * 3:
            raise ValueError("insufficient disjoint prompts")
        random.Random("pilot-" + split).shuffle(rows)
        yield split, rows


def build(init, data, count):
    base = torch.load(init, weights_only=True, map_location="cpu", mmap=True)
    tok = Tokenizer.from_str(base["tokenizer"])
    required = (P.USER, P.END, P.EOT, P.ASSISTANT, P.TOOL_CALL, P.END_TOOL_CALL, P.TOOL)
    if tok.get_vocab_size() > 65536 or any(tok.token_to_id(m) is None for m in required):
        raise ValueError("need a uint16 tokenizer with chat and tool markers")
    streams, manifest = {}, dict(iteration=base.get("iter"), per_kind=count)
    for split, rows in datasets(count):
        tokens = [tok.encode(demonstration(t)).ids for t in rows]
        if max(map(len, tokens)) > base["config"]["block_size"]:
            raise ValueError("a complete demonstration does not fit this model's context")
        streams[split] = np.concatenate(tokens).astype(np.uint16)
        manifest[split] = dict(tasks=len(rows), tokens=len(streams[split]))
    data.mkdir(parents=True, exist_ok=False)
    tok.save(str(data / "tokenizer.json"))
    for split, stream in streams.items():
        stream.tofile(data / f"{split}_chat.bin")
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--per-kind", type=int, default=512)
    args = ap.parse_args()
    if not 32 <= args.per_kind <= 2048:
        ap.error("--per-kind must be in 32..2048")
    print(build(args.init, args.data, args.per_kind))
