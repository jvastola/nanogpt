"""Read-only checks for a chat refresh of the eight-stream v3 dataset."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

STREAMS = ("chat", "code", "history", "godot", "rust", "lean", "docs", "c")


def _tokens(root, meta, name, split, block_size):
    path = root / f"{split}_{name}.bin"
    n = meta["groups"][name][f"{split}_tokens"]
    if type(n) is not int or n <= block_size or path.stat().st_size != n * 2:
        raise ValueError(f"invalid size for {path.name}")
    ids = np.memmap(path, mode="r", dtype=np.uint16)
    if int(ids.max()) >= meta["vocab_size"]:
        raise ValueError(f"token outside vocabulary in {path.name}")
    return ids


def _documents(ids, eot):
    """Count whole token sequences without decoding or printing private text."""
    docs = Counter()
    start = 0
    for end in np.flatnonzero(ids == eot):
        if end == start:
            raise ValueError("empty chat document")
        docs[hashlib.sha256(ids[start:end]).digest()] += 1
        start = end + 1
    if not docs or start != len(ids):
        raise ValueError("missing final chat EOT")
    return docs


def verify(data: Path, base: Path, block_size: int = 256, *, rebuilt_chat: bool = False) -> dict:
    if block_size < 1:
        raise ValueError("block size must be positive")
    old, new = (json.loads((d / "meta.json").read_bytes()) for d in (base, data))
    if any(set(meta["groups"]) != set(STREAMS) for meta in (old, new)):
        raise ValueError("expected the eight v3 streams in both datasets")
    if (base / "tokenizer.json").read_bytes() != (data / "tokenizer.json").read_bytes():
        raise ValueError("tokenizer bytes changed")
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    vocab = tok.get_vocab_size()
    eot = tok.token_to_id("<|endoftext|>")
    if (not 0 < vocab <= 65535 or eot != 0 or new["tokenizer"] != old["tokenizer"]
            or new["vocab_size"] != vocab or old["vocab_size"] != vocab):
        raise ValueError("incompatible tokenizer metadata or EOT")

    totals = {}
    chats = {}
    for split in ("train", "val"):
        total = 0
        for name in STREAMS:
            before = _tokens(base, old, name, split, block_size)
            after = _tokens(data, new, name, split, block_size)
            total += len(after)
            if name == "chat":
                chats[split] = _documents(after, eot)
                if split == "val":
                    held_out = _documents(before, eot)
                    if not rebuilt_chat and held_out - chats[split]:
                        raise ValueError("previous validation chats missing")
            elif not np.array_equal(before, after):
                raise ValueError(f"changed non-chat stream {split}_{name}")
        totals[f"{split}_tokens"] = total

    overlap = chats["train"] & chats["val"]
    if overlap:
        raise ValueError(f"{len(overlap)} distinct chat documents cross the split")
    leaked = chats["train"] & held_out
    if leaked:
        raise ValueError(f"{len(leaked)} previous validation chats found in training")
    return {
        "streams": len(STREAMS), "vocab_size": vocab, **totals,
        "train_chat_docs": chats["train"].total(), "val_chat_docs": chats["val"].total(),
        "previous_val_chat_docs": held_out.total(),
        "previous_val_docs_still_identical": (held_out & chats["val"]).total(),
        "previous_val_in_train_docs": 0, "chat_overlap_docs": 0,
        "nonchat_files_unchanged": 2 * (len(STREAMS) - 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--rebuilt-chat", action="store_true",
                        help="allow reformatted validation documents, still reject exact training leaks")
    args = parser.parse_args()
    try:
        report = verify(args.data, args.base, args.block_size, rebuilt_chat=args.rebuilt_chat)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"Dataset verification failed. {exc}") from None
    print(json.dumps(report, indent=2))
