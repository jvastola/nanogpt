"""Deterministic ablation windows and an exact, token-aligned train overlap audit."""

from __future__ import annotations

import hashlib
import random
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

import prepare
import chat_roles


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


def _signature(root, streams):
    paths = [root / "tokenizer.json", *(root / f"val_{s}.bin" for s in streams),
             *sorted(root.glob("train_*.bin"))]
    signature = []
    for path in paths:
        st = path.stat()
        signature.append((path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(signature)


def _save_mask(path, data):
    # Multiple workers can miss at once. Publish only complete files and tolerate read-only datasets.
    tmp = None
    try:
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(path)
    except OSError:
        if tmp is not None:
            with suppress(OSError):
                tmp.unlink()


def _cached_matches(targets, signature, streams, T, windows):
    """Cache one byte per suffix and a checksum. Never persist prompts, tokens or pickle data."""
    tokenizer = signature[0][0]
    root = tokenizer.parent
    key = hashlib.sha256(b"fixed-windows-v1")
    key.update(repr((signature, streams, T, windows, targets.shape, targets.dtype.str)).encode())
    key.update(tokenizer.read_bytes())
    key.update(targets.tobytes())
    path = root / ".overlap-cache" / f"{key.hexdigest()}.mask"
    try:
        with path.open("rb") as f:
            checksum = f.read(key.digest_size)
            payload = f.read(len(targets) + 1)
        if len(payload) == len(targets) and checksum == hashlib.sha256(key.digest() + payload).digest():
            return np.frombuffer(payload, dtype=np.bool_)
    except OSError:
        pass

    train_paths = [item[0] for item in signature[1 + len(streams):]]
    matches = training_matches(targets, train_paths)
    if signature != _signature(root, streams):
        raise RuntimeError("dataset changed during overlap audit, retry with a stable snapshot")
    payload = matches.tobytes()
    _save_mask(path, hashlib.sha256(key.digest() + payload).digest() + payload)
    return matches


def _scored_roles(ids, tok, starts, targets, *, detailed=False):
    """Forward-fill roles only on sorted, disjoint suffixes and their preceding control token."""
    control = np.zeros(65536, dtype=bool)
    for tag in prepare.SPECIAL_TOKENS:
        # ULTRA is not a boundary in prepare.role_ids.
        i = tok.token_to_id(tag)
        if i is not None and (detailed or tag != prepare.ULTRA):
            control[i] = True
    if not control.any():
        return np.zeros_like(targets, dtype=np.uint8)

    packed = np.empty((len(targets), targets.shape[1] + 1), dtype=np.uint16)
    packed[:, 1:] = targets
    previous, marker = 0, ids[0]
    for i, start in enumerate(starts):
        # Search backward in small chunks, never revisiting an earlier suffix's prefix.
        end = start
        while end > previous:
            left = max(previous, end - 16384)
            offsets = np.flatnonzero(control[ids[left:end]])
            if len(offsets):
                marker = ids[left + offsets[-1]]
                break
            end = left
        packed[i, 0] = marker
        previous = start
    classifier = chat_roles.classify if detailed else prepare.role_ids
    return classifier(packed.ravel(), tok).reshape(packed.shape)[:, 1:]


@dataclass
class Windows:
    x: np.ndarray
    y: np.ndarray
    chars_per_token: float
    chars: np.ndarray
    roles: np.ndarray | None = None
    role_chars: np.ndarray | None = None
    clean: np.ndarray | None = None
    detailed_roles: np.ndarray | None = None
    documents: np.ndarray | None = None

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
        if self.detailed_roles is not None:
            for role in (chat_roles.ANSWER, chat_roles.CALL, chat_roles.TRACE, chat_roles.RESULT):
                key = f"clean_chat_{chat_roles.NAMES[role]}"
                mask = (self.detailed_roles == role) & keep[:, None]
                out[key + "_tokens"] = int(mask.sum())
                if not mask.any():
                    continue
                values = bits[mask]
                out[key + "_bpt"] = float(values.mean())
                if self.documents is not None:
                    _, doc = np.unique(self.documents[mask], return_inverse=True)
                    counts = np.bincount(doc)
                    out[key + "_docs"] = len(counts)
                    out[key + "_doc_bpt"] = float(np.mean(np.bincount(doc, weights=values) / counts))
        return out


def fixed_windows(data: str, streams: list[str], block_size: int, windows: int) -> dict[str, Windows]:
    """Cache selected windows in memory and only overlap masks on disk."""
    root = Path(data).resolve()
    return _prepare(_signature(root, streams), tuple(streams), block_size, windows)


@lru_cache(maxsize=4)
def _prepare(signature, streams: tuple[str, ...], T: int, windows: int) -> dict[str, Windows]:
    tok = Tokenizer.from_file(str(signature[0][0]))
    result = {}
    targets = []
    for g, (path, *_) in zip(streams, signature[1:]):
        if windows <= 0 or T <= 0 or path.stat().st_size < 2 * (T + 1):
            raise ValueError(f"need positive --windows and at least {T + 1} validation tokens in {g}")
        ids = np.memmap(path, dtype=np.uint16, mode="r")
        # Identical to the original split for normally sized streams.
        population = range(0, len(ids) - T - 1, T)
        count = min(windows, max(1, (len(ids) - T - 1) // T))
        starts = sorted(random.Random(0).sample(population or [0], count))
        pos = np.array(starts)[:, None] + np.arange(T)
        scored = pos[:, T // 2 :] + 1
        y = ids[scored]
        targets.append(y)
        sample = ids[:100_000]
        cpt = len(tok.decode(sample.tolist(), skip_special_tokens=False)) / len(sample)
        chars = np.array([len(tok.decode(row.tolist(), skip_special_tokens=False)) for row in y])
        batch = Windows(ids[pos].astype(np.int64), y.astype(np.int64), cpt, chars)
        if g == "chat":
            batch.roles = _scored_roles(ids, tok, scored[:, 0], y)
            batch.detailed_roles = _scored_roles(ids, tok, scored[:, 0], y, detailed=True)
            eot = tok.token_to_id(prepare.EOT)
            if eot is not None:
                batch.documents = np.searchsorted(np.flatnonzero(ids == eot), scored)
            lens = np.array([len(tok.decode([i], skip_special_tokens=False)) for i in range(tok.get_vocab_size())])
            batch.role_chars = lens[y]
        result[g] = batch
    clean = ~_cached_matches(np.concatenate(targets), signature, streams, T, windows)
    offset = 0
    for batch in result.values():
        batch.clean = clean[offset : offset + len(batch.y)]
        offset += len(batch.y)
    return result
