"""Deterministic ablation windows and an exact, token-aligned train overlap audit."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import prepare


def training_matches(targets: np.ndarray, paths: list[Path]) -> np.ndarray:
    """True where the full target appears anywhere in any training stream.

    A hit on three sampled tokens is only a candidate. Require byte equality
    over the whole uint16 row. Memory usage is independent of corpus size.
    """
    targets = np.asarray(targets, dtype=np.uint16)
    width = targets.shape[1]
    if not paths:
        raise FileNotFoundError("no train_*.bin files for overlap audit")

    def buckets(rows):
        h = rows[:, 0].astype(np.uint32) * 1063 + rows[:, width // 2]
        return (h * 1031 + rows[:, -1]) & ((1 << 21) - 1)

    keys = [row.tobytes() for row in targets]
    unseen = set(keys)
    wanted = np.zeros(1 << 21, dtype=bool)
    wanted[buckets(targets)] = True
    for path in paths:
        if path.stat().st_size < 2 * width:
            continue
        tokens = np.memmap(path, mode="r", dtype=np.uint16)
        # Include windows straddling chunk boundaries without copying them.
        rows = np.lib.stride_tricks.sliding_window_view(tokens, width)
        for start in range(0, len(rows), 500_000):
            chunk = rows[start : start + 500_000]
            for i in np.flatnonzero(wanted[buckets(chunk)]):
                unseen.discard(chunk[i].tobytes())
            if not unseen:
                return np.ones(len(keys), dtype=bool)
    return np.array([key not in unseen for key in keys])


@dataclass
class Windows:
    x: np.ndarray
    y: np.ndarray
    chars_per_token: float
    chars: np.ndarray
    roles: np.ndarray | None = None
    role_chars: np.ndarray | None = None
    clean: np.ndarray | None = None

    def scores(self, stream: str, nll: np.ndarray, label: str) -> dict:
        """Keep the old denominator for historical scores. Audit only full precision."""
        bits = nll.astype(np.float64) / np.log(2)
        out = {f"{label}_{stream}": float(bits.mean() / self.chars_per_token)}
        if label != "fp32":
            return out
        keep = self.clean
        out[f"windows_{stream}"] = len(keep)
        out[f"overlap_{stream}"] = int((~keep).sum())
        if keep.any():
            out[f"clean_{stream}"] = float(bits[keep].sum() / self.chars[keep].sum())
        if self.roles is not None:
            # Preserve the user-inclusive metric separately. The agent generates
            # assistant (including thinking) and tool-call tokens only.
            reply = np.isin(self.roles, (2, 3))
            for key, mask in (("fp32_chat_agent", reply | (self.roles == 1)),
                              ("fp32_chat_reply", reply), ("clean_chat_reply", reply & keep[:, None])):
                chars = self.role_chars[mask].sum()
                if chars:
                    out[key] = float(bits[mask].sum() / chars)
            out["reply_tokens"] = int(reply.sum())
            out["clean_reply_tokens"] = int(reply[keep].sum())
        return out


def fixed_windows(data: str, streams: list[str], block_size: int, windows: int) -> dict[str, Windows]:
    """Cache only selected windows and masks, invalidating on local corpus changes."""
    root = Path(data).resolve()
    paths = [root / "tokenizer.json", *(root / f"val_{s}.bin" for s in streams),
             *sorted(root.glob("train_*.bin"))]
    signature = tuple((p, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
    return _prepare(signature, tuple(streams), block_size, windows)


@lru_cache(maxsize=4)
def _prepare(signature, streams: tuple[str, ...], T: int, windows: int) -> dict[str, Windows]:
    tok = Tokenizer.from_file(str(signature[0][0]))
    result = {}
    for g, (path, _, _) in zip(streams, signature[1:]):
        ids = np.fromfile(path, dtype=np.uint16)
        # Identical to the original split for normally sized streams.
        population = range(0, len(ids) - T - 1, T)
        count = min(windows, max(1, (len(ids) - T - 1) // T))
        if windows <= 0 or len(ids) <= T:
            raise ValueError(f"need positive --windows and at least {T + 1} validation tokens in {g}")
        starts = sorted(random.Random(0).sample(population or [0], count))
        pos = np.array(starts)[:, None] + np.arange(T)
        scored = pos[:, T // 2 :] + 1
        y = ids[scored]
        sample = ids[:100_000]
        cpt = len(tok.decode(sample.tolist(), skip_special_tokens=False)) / len(sample)
        chars = np.array([len(tok.decode(row.tolist(), skip_special_tokens=False)) for row in y])
        batch = Windows(ids[pos].astype(np.int64), y.astype(np.int64), cpt, chars)
        if g == "chat":
            batch.roles = prepare.role_ids(ids, tok)[scored]
            lens = np.array([len(tok.decode([i], skip_special_tokens=False)) for i in range(tok.get_vocab_size())])
            batch.role_chars = lens[y]
        result[g] = batch
    train_paths = [p for p, _, _ in signature[1 + len(streams) :]]
    clean = ~training_matches(np.concatenate([b.y for b in result.values()]), train_paths)
    offset = 0
    for batch in result.values():
        batch.clean = clean[offset : offset + len(batch.y)]
        offset += len(batch.y)
    return result
