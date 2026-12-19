"""Compare tokenizers on your own held-out data: ours (v1, v2 at several vocab sizes) against open-model
tokenizers (Qwen3, SmolLM3, DeepSeek-V3, gpt-oss...).

    uv run python tokenizer_bench.py --data data-v2 --refs DIR_WITH_TOKENIZER_JSONS

Text comes from --data's val/train .bin files, decoded with its own tokenizer, so every tokenizer is measured on
exactly the text the model would train on (tool calls included if prepare.py ran with --tools).

Metric: chars per token (higher = more text per token). More text per token means more context fits in a
window and each step sees more data. The cost is the embedding table: vocab x n_embd parameters, which in a
model this small competes with the transformer layers for the same parameter budget.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

import numpy as np
from tokenizers import Tokenizer

import prepare as P


def decode_docs(data: str, split: str, group: str, tok: Tokenizer, max_chars: int, seed: int) -> list[str]:
    path = os.path.join(data, f"{split}_{group}.bin")
    if not os.path.exists(path):
        return []
    ids = np.fromfile(path, dtype=np.uint16)
    cuts = np.flatnonzero(ids == tok.token_to_id(P.EOT)) + 1
    docs = [d for d in np.split(ids, cuts) if len(d)]
    random.Random(seed).shuffle(docs)
    out, n = [], 0
    for i in range(0, len(docs), 256):
        for text in tok.decode_batch([d.tolist() for d in docs[i : i + 256]], skip_special_tokens=False):
            out.append(text)
            n += len(text)
            if n >= max_chars:
                return out
    return out


def count(tok: Tokenizer, docs: list[str]) -> int:
    return sum(len(e.ids) for e in tok.encode_batch(docs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data-v2")
    ap.add_argument("--refs", help="folder of reference tokenizer .json files (HF tokenizer.json format)")
    ap.add_argument("--old", default="data/tokenizer.json", help="current v1 tokenizer, as trained")
    ap.add_argument("--vocab", type=int, nargs="+", default=[8192, 16384, 32768])
    ap.add_argument("--train-chars", type=int, default=40_000_000, help="text for training candidate tokenizers")
    ap.add_argument("--eval-chars", type=int, default=6_000_000, help="held-out text per stream")
    ap.add_argument("--n-embd", type=int, default=384, help="model width, for the embedding-cost column")
    ap.add_argument("--body-params", type=float, default=10.6e6, help="non-embedding params (small preset)")
    ap.add_argument("--save", default="tokenizer_bench.json")
    args = ap.parse_args()

    data_tok = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    val = {g: decode_docs(args.data, "val", g, data_tok, args.eval_chars, 0) for g in ("chat", "code")}
    train = {g: decode_docs(args.data, "train", g, data_tok, args.train_chars // 2, 1) for g in ("chat", "code")}
    for g in val:
        print(f"{g}: eval {sum(map(len, val[g])) / 1e6:.1f}M chars, train sample {sum(map(len, train[g])) / 1e6:.1f}M")

    cands: dict[str, Tokenizer] = {}
    if os.path.exists(args.old):
        cands["ours v1 (8k, as trained)"] = Tokenizer.from_file(args.old)
    for f in sorted(glob.glob(os.path.join(args.refs or "", "*.json"))):
        if not f.endswith(".cfg.json"):
            cands[os.path.basename(f)[:-5]] = Tokenizer.from_file(f)
    for version in ("v1", "v2"):
        for v in args.vocab if version == "v2" else [max(args.vocab)]:  # v1 at the largest size isolates the split rule
            t0 = time.time()
            tok, trainer = P.new_tokenizer(version, v)
            tok.train_from_iterator(train["chat"] + train["code"], trainer=trainer)
            cands[f"ours {version} ({v // 1024}k)"] = tok
            print(f"trained {version} {v} in {time.time() - t0:.0f}s")

    rows = []
    chars = {g: sum(map(len, val[g])) for g in val}
    for name, tok in cands.items():
        n = {g: count(tok, val[g]) for g in val}
        V = tok.get_vocab_size()
        emb = V * args.n_embd
        rows.append({"tokenizer": name, "vocab": V, "chat": chars["chat"] / n["chat"],
                     "code": chars["code"] / n["code"] if n["code"] else 0.0,
                     "emb_params_M": emb / 1e6, "emb_share": emb / (emb + args.body_params)})
    print(f"\n| tokenizer | vocab | chat chars/tok | code chars/tok | embedding @{args.n_embd} | share of model |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['tokenizer']} | {r['vocab']:,} | {r['chat']:.2f} | {r['code']:.2f} | "
              f"{r['emb_params_M']:.1f}M | {r['emb_share']:.0%} |")
    json.dump(rows, open(args.save, "w"), indent=2)


if __name__ == "__main__":
    main()
