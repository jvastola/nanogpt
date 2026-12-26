"""Build a training-only, non-overlapping chat window index in memory.

A priority is a relative sampling rate without replacement, never a promise of
a fixed percentage. Revisit the exposure report when the data or budget changes.
"""

from __future__ import annotations

import hashlib
import numpy as np

import chat_roles as roles
import prepare as P


POOLS = ("raw", "answer_passage", "complete_reply", "complete_action")
RATES = np.array([1., 5., 6., 1.5])


def _pairs(ids, tok, width, taken, counters):
    """Prioritize complete adjacent condition/response pairs, never stitch turns."""
    markers = {tag: tok.token_to_id(tag) for tag in P.SPECIAL_TOKENS}
    user, tool, assistant, end, eot, call, close = (
        markers[tag] for tag in (P.USER, P.TOOL, P.ASSISTANT, P.END, P.EOT, P.TOOL_CALL, P.END_TOOL_CALL)
    )
    if None in (user, assistant, end, eot):
        raise ValueError("aligned chat requires user, assistant, end and document markers")
    flags = np.zeros(65536, dtype=bool)
    flags[[i for i in markers.values() if i is not None]] = True
    pos = np.flatnonzero(flags[ids])
    tags = ids[pos]
    docs = np.r_[-1, pos[tags == eot], len(ids)]
    candidates = np.flatnonzero(tags == assistant)
    candidates = candidates[(candidates >= 2) & (candidates + 1 < len(tags))]
    candidates = candidates[(tags[candidates - 1] == end) &
                            np.isin(tags[candidates - 2], [x for x in (user, tool) if x is not None])]
    seen = set()
    for j in candidates:
        if tags[j + 1] == end:
            # Exclude trivial formatting-only and one-token acknowledgements.
            if pos[j + 1] - pos[j] < 4:
                continue
            kind, stop = 2, pos[j + 1]
        elif (j + 3 < len(tags) and call is not None and close is not None and
              tuple(tags[j+1:j+4]) == (call, close, end) and pos[j + 2] > pos[j + 1] + 1):
            kind, stop = 3, pos[j + 3]
        else:
            continue  # traces, multiple calls and malformed spans remain eligible as raw text
        begin = pos[j - 2]
        if stop - begin > width or pos[j - 1] <= begin + 1:
            continue
        d = np.searchsorted(docs, begin)
        start = max(docs[d - 1] + 1, stop - width)
        if start + width >= docs[d] or start < taken:
            continue
        fingerprint = hashlib.sha256(ids[begin:stop+1]).digest()
        if fingerprint in seen:
            counters["duplicate_pairs_skipped"] += 1
            continue
        seen.add(fingerprint)
        yield int(start), kind
        taken = start + width


class ChatPlan:
    """Same block size as the control, deterministic order keyed only by seed and epoch."""

    def __init__(self, ids, tok, width, seed, labels):
        self.width, self.seed = width, seed
        self.counters = {"duplicate_pairs_skipped": 0}
        starts, kinds = [], []

        def fill(start, stop):
            raw = range(start, stop - width + 1, width)
            starts.extend(raw)
            kinds.extend([0] * len(raw))

        cursor = 0
        for start, kind in _pairs(ids, tok, width, 0, self.counters):
            fill(cursor, start)
            starts.append(start)
            kinds.append(kind)
            cursor = start + width
        fill(cursor, len(ids) - 1)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.kinds = np.asarray(kinds, dtype=np.uint8)
        # Include sustained ordinary text even when a complete turn exceeds context.
        for i in range(0, len(starts), 4096):
            chunk = self.starts[i:i+4096]
            bodies = labels[chunk[:, None] + np.arange(1, width + 1)] == roles.ANSWER
            k = self.kinds[i:i+len(chunk)]
            k[(k == 0) & (bodies.sum(1) * 2 >= width)] = 1
        self.counters["uncovered_targets"] = int(len(ids) - 1 - len(starts) * width)
        self.epoch = None

    def at(self, index):
        epoch, cursor = divmod(index, len(self.starts))
        if epoch != self.epoch:
            rng = np.random.default_rng([self.seed, epoch, 976])
            # An exponential race samples proportional to rates among remaining rows.
            self.order = np.argsort(rng.exponential(size=len(self.starts)) / RATES[self.kinds], kind="stable")
            self.epoch = epoch
        return int(self.starts[self.order[cursor]])

    def report(self, rows):
        epochs, prefix = divmod(rows, len(self.starts))
        self.at(rows)
        available = np.bincount(self.kinds, minlength=len(POOLS))
        drawn = available * epochs + np.bincount(self.kinds[self.order[:prefix]], minlength=len(POOLS))
        return {**self.counters, "eligible_rows": dict(zip(POOLS, available.tolist())),
                "drawn_rows": dict(zip(POOLS, drawn.tolist())),
                "repeated_targets": max(0, rows - len(self.starts)) * self.width}
