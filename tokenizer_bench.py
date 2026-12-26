"""Compare deployed BPE and new vocabularies on the same held-out text.

    python tokenizer_bench.py --data data-v3 --tokenizer-mix @mixes.toml --vocab 12288 16384

Fit only on training streams. Compare compression on a fixed validation sample decoded with the
dataset's tokenizer, excluding exact tokenized documents present in any training stream.
Weights refer to raw character shares, independent of any candidate's vocabulary. The resulting
bytes/token measures compression, not language-model bits/byte or generation quality.
"""
from __future__ import annotations

import argparse
import hashlib
from itertools import chain
import json
from pathlib import Path
import random
import unicodedata

import numpy as np
from tokenizers import Tokenizer

import prepare as P


def documents(path: Path, eot: int):
    if path.stat().st_size == 0:
        raise ValueError(f"Empty token stream: {path.name}")
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    if ids[-1] != eot:
        raise ValueError(f"Expected a document boundary at the end of {path.name}")
    start = 0
    for end in np.flatnonzero(ids == eot) + 1:
        yield ids[start:end]
        start = end


def decoded_spans(docs, tok, seed, chunk=4096):
    """Sample disjoint spans within documents, moving cuts past incomplete UTF-8 pieces."""
    spans = []
    for doc in docs:
        start = 0
        while start < len(doc):
            end = min(start + chunk, len(doc))
            while end < len(doc) and tok.decode([int(doc[end])], skip_special_tokens=False).startswith("\ufffd"):
                end += 1
            spans.append(doc[start:end])
            start = end
    random.Random(seed).shuffle(spans)
    for span in spans:
        yield tok.decode(span.tolist(), skip_special_tokens=False)


def load_samples(root, tok, weights, train_chars, eval_chars, seed):
    eot = tok.token_to_id(P.EOT)
    if eot is None:
        raise ValueError("Dataset tokenizer has no document marker")
    train_docs = {g: list(documents(root / f"train_{g}.bin", eot)) for g in weights}
    seen = {hashlib.sha256(d).digest() for docs in train_docs.values() for d in docs}
    streams = {g: decoded_spans(docs, tok, f"train:{seed}:{g}") for g, docs in train_docs.items()}
    train = P.tokenizer_samples(streams, train_chars, weights)
    val, removed = {}, {}
    for g in weights:
        docs = list(documents(root / f"val_{g}.bin", eot))
        held_out = [d for d in docs if hashlib.sha256(d).digest() not in seen]
        removed[g] = len(docs) - len(held_out)
        if not held_out:
            raise ValueError(f"No disjoint validation documents for {g}")
        # Fixed across training sample seeds, vocabulary sizes and recipe weights.
        spans = decoded_spans(held_out, tok, f"val:{g}")
        val[g] = P.tokenizer_samples({g: spans}, eval_chars, {g: 1})[g]
    return train, val, removed


def sample_stats(groups):
    digest = hashlib.sha256()
    for name, docs in sorted(groups.items()):
        for text in chain([name], docs):
            raw = text.encode()
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
    return {"chars": {g: sum(map(len, docs)) for g, docs in groups.items()}, "sha256": digest.hexdigest()}


def score(tok, groups, weights, width, body_params):
    streams = {}
    for g, docs in groups.items():
        n = changed = failures = 0
        for start in range(0, len(docs), 16):
            texts = docs[start:start + 16]
            ids = [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
            n += sum(map(len, ids))
            for before, after in zip(texts, tok.decode_batch(ids, skip_special_tokens=False), strict=True):
                if before != after:
                    if unicodedata.normalize("NFC", before) == after:
                        changed += 1
                    else:
                        failures += 1
        if not n:
            raise ValueError(f"No tokens encoded for {g}")
        chars, nbytes = sum(map(len, docs)), sum(len(s.encode()) for s in docs)
        streams[g] = dict(tokens=n, chars=chars, utf8_bytes=nbytes, chars_per_token=chars / n,
                          bytes_per_token=nbytes / n, nfc_changes=changed, roundtrip_failures=failures)

    tokens_per_char = sum(weights[g] * s["tokens"] / s["chars"] for g, s in streams.items())
    bytes_per_char = sum(weights[g] * s["utf8_bytes"] / s["chars"] for g, s in streams.items())
    vocab = tok.get_vocab_size()
    emb = vocab * width
    return dict(vocab=vocab, emb_params=emb, emb_params_M=emb / 1e6, emb_share=emb / (emb + body_params),
                weighted_chars_per_token=1 / tokens_per_char,
                weighted_bytes_per_token=bytes_per_char / tokens_per_char,
                roundtrip_failures=sum(s["roundtrip_failures"] for s in streams.values()),
                nfc_changes=sum(s["nfc_changes"] for s in streams.values()), streams=streams)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data-v2"))
    ap.add_argument("--refs", type=Path, help="folder of external tokenizer .json files")
    ap.add_argument("--old", type=Path, help="optional earlier tokenizer.json")
    ap.add_argument("--vocab", type=int, nargs="+", default=[12288, 16384])
    ap.add_argument("--include-v1", action="store_true", help="also fit v1 at the largest requested size")
    ap.add_argument("--tokenizer-mix", help="same syntax as prepare.py, e.g. @mixes.toml")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--train-chars", type=int, default=24_000_000, help="total character budget for fitting")
    ap.add_argument("--eval-chars", type=int, default=400_000, help="held-out characters per stream")
    ap.add_argument("--n-embd", type=int, default=384, help="width of the tied embedding table")
    ap.add_argument("--body-params", type=float, default=10.6e6, help="non-embedding parameters (small preset)")
    ap.add_argument("--save", type=Path, default=Path("tokenizer_bench.json"))
    args = ap.parse_args()
    if not all(256 + len(P.SPECIAL_TOKENS + P.RESERVED_TOKENS) <= v <= 65535 for v in args.vocab):
        ap.error("Vocabularies must fit both the byte alphabet and control markers, and be <= 65535")

    source = args.data / "tokenizer.json"
    deployed = Tokenizer.from_file(str(source))
    meta = json.loads((args.data / "meta.json").read_bytes())
    weights = P.tokenizer_weights(meta["groups"], args.tokenizer_mix)
    train, val, removed = load_samples(args.data, deployed, weights, args.train_chars, args.eval_chars, args.seed)
    report = {"seed": args.seed, "weights": weights, "width": args.n_embd, "body_params": args.body_params,
              "source_tokenizer_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "train": sample_stats(train), "val": sample_stats(val), "excluded_val_docs": removed,
              "rows": []}
    print("Training characters", report["train"]["chars"])
    print("Held-out characters", report["val"]["chars"], "excluded documents", removed)
    print("Tokenizer | vocab | chars/token | UTF-8 bytes/token | tied params | share | NFC changes | failures")

    def measure(name, tok, require_roundtrip=True):
        row = score(tok, val, weights, args.n_embd, args.body_params)
        row["tokenizer"] = name
        report["rows"].append(row)
        print(f"{name} | {row['vocab']:,} | {row['weighted_chars_per_token']:.4f} | "
              f"{row['weighted_bytes_per_token']:.4f} | {row['emb_params']:,} | {row['emb_share']:.1%} | "
              f"{row['nfc_changes']} | {row['roundtrip_failures']}", flush=True)
        if require_roundtrip and row["roundtrip_failures"]:
            raise ValueError(f"Lossy tokenizer: {name}")

    measure("deployed", deployed)
    if args.old:
        measure("previous", Tokenizer.from_file(str(args.old)), False)
    if args.refs:
        for path in sorted(args.refs.glob("*.json")):
            if not path.name.endswith(".cfg.json"):
                measure(path.stem, Tokenizer.from_file(str(path)), False)
    trials = [("v2", size) for size in args.vocab]
    if args.include_v1:
        trials.append(("v1", max(args.vocab)))
    for version, size in trials:
        tok, trainer = P.new_tokenizer(version, size)
        tok.train_from_iterator(chain.from_iterable(train.values()), trainer=trainer)
        measure(f"{version}-{size}", tok)
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
