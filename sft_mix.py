"""Complete prompt/completion examples with a budget in supervised tokens, including stops."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch

from prepare import ASSISTANT, END, SPECIAL_TOKENS, USER

DEFAULT_MIX = "answer=60,action=25,recovery=15"
KINDS = ("answer", "action", "recovery", "replay")


def weights(spec):
    values = {}
    for item in spec.replace(":", "=").split(","):
        name, value = item.strip().split("=")
        if name not in KINDS or name in values:
            raise ValueError(f"expected unique kinds from {KINDS}")
        values[name] = float(value)
    total = sum(values.values())
    if not math.isfinite(total) or total <= 0 or min(values.values()) < 0:
        raise ValueError("expected finite nonnegative weights with a positive sum")
    return {k: v / total for k, v in values.items() if v}


def quotas(mix, budget):
    """Largest remainder rounding gives an exact total even for small budgets."""
    counts = {k: int(v * budget) for k, v in mix.items()}
    ordered = sorted(mix, key=lambda k: mix[k] * budget - counts[k], reverse=True)
    for k in ordered[:budget - sum(counts.values())]:
        counts[k] += 1
    return counts


@dataclass(frozen=True)
class Row:
    ids: np.ndarray
    first: int  # index of first completion token, with END at ids[-1]

    @property
    def labels(self):
        return len(self.ids) - self.first

    @property
    def key(self):
        return self.ids[:self.first].tobytes()


def direct_replies(path, tok, block_size):
    """Conservative replay. Only adjacent, complete user + plain reply pairs fit for one context.

    No answers containing calls, traces, nested control markers or missing stops. This is
    structural filtering only. The human quality of these answers has not been reviewed.
    """
    ids = np.memmap(path, dtype=np.uint16, mode="r")
    if ids.max() >= tok.get_vocab_size():
        raise ValueError(f"out-of-vocabulary token in {path}")
    special = np.zeros(65536, dtype=bool)
    special[[tok.token_to_id(t) for t in SPECIAL_TOKENS if tok.token_to_id(t) is not None]] = True
    pos = np.flatnonzero(special[ids])
    markers = ids[pos]
    user, end, assistant = [tok.token_to_id(t) for t in (USER, END, ASSISTANT)]
    match = ((markers[:-3] == user) & (markers[1:-2] == end) &
             (markers[2:-1] == assistant) & (markers[3:] == end))
    nl = tok.encode("\n").ids
    for i in np.flatnonzero(match):
        start, question_end, role, stop = map(int, pos[i:i + 4])
        if stop - start > block_size or question_end <= start + 1 + len(nl):
            continue
        if ids[question_end + 1:role].tolist() != nl:
            continue
        first = role + 1 + len(nl)
        if first < stop and ids[role + 1:first].tolist() == nl:
            yield Row(ids[start:stop + 1], first - start)


def encode_row(tok, row, block_size):
    """Encode one verified turn without truncating either side."""
    prefix = tok.encode(row["prompt"]).ids
    target = tok.encode(row["completion"]).ids
    if not prefix or not target or target[-1] != tok.token_to_id(END):
        raise ValueError(f"incomplete synthetic row {row['id']}")
    if len(prefix) + len(target) - 1 > block_size:
        raise ValueError(f"synthetic row {row['id']} exceeds context, increase block size")
    return Row(np.asarray(prefix + target, dtype=np.uint16), len(prefix))


def build_pools(tok, data, block_size, kinds, count, seed, *, practice=False, sample_rows=None):
    """Check duplicate prompts across both splits after tokenization. Never read the test split."""
    if practice and sample_rows is not None:
        raise ValueError("Choose either practice or a sample pack")
    pools = {}
    seen = set()
    for split in ("val", "train"):
        groups = {k: [] for k in kinds}
        if kinds - {"replay"}:
            from verified_tasks import examples

            if sample_rows is not None and split == "train":
                synthetic = sample_rows
            elif practice and split == "train":
                from practice import examples as practice_examples
                synthetic = practice_examples(count, seed)
            else:
                synthetic = examples("dev" if split == "val" else split, count, seed=seed)
            for row in synthetic:
                if row["kind"] not in kinds:
                    continue
                item = encode_row(tok, row, block_size)
                if item.key in seen:
                    raise ValueError(f"duplicate synthetic prompt {row['id']}")
                groups[row["kind"]].append(item)
                seen.add(item.key)
        if "replay" in kinds:
            for item in direct_replies(Path(data) / f"{split}_chat.bin", tok, block_size):
                if item.key not in seen:
                    groups["replay"].append(item)
                    seen.add(item.key)
        for k, items in groups.items():
            if not items:
                raise ValueError(f"no {split} examples for {k}")
        pools[split] = groups
    return pools


def batch(rows, device):
    """Right pad after each causal example. Only completion labels (including END) pay loss.

    At most one terminal row per kind can have a partial label budget. Keep the full row
    intact, including the prompt and action, but mask labels beyond its allocation.
    """
    shape = len(rows), max(len(r.ids) - 1 for r, _ in rows)
    x = np.zeros(shape, dtype=np.int64)
    y = np.full(shape, -1, dtype=np.int64)
    for i, (r, count) in enumerate(rows):
        x[i, :len(r.ids) - 1] = r.ids[:-1]
        y[i, r.first - 1:r.first - 1 + count] = r.ids[r.first:r.first + count]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


class Mixer:
    """Draw complete examples without replacement per epoch, balancing *labels* instead of rows."""

    def __init__(self, pools, mix, budget, seed):
        self.pools, self.mix = pools, mix
        self.rng = np.random.RandomState(seed)
        self.order = {k: [] for k in mix}
        self.budget = budget
        self.limits = quotas(mix, budget) if budget else {}
        self.tokens, self.draws, self.partial = Counter(), Counter(), Counter()

    @property
    def done(self):
        return self.budget > 0 and sum(self.tokens.values()) == self.budget

    def get(self, size, device):
        rows = []
        while len(rows) < size and not self.done:
            # Serve the least-filled share first. Longer completions consume their share faster.
            k = min((k for k in self.mix if not self.budget or self.tokens[k] < self.limits[k]),
                    key=lambda k: self.tokens[k] / self.mix[k])
            if not self.order[k]:
                self.order[k] = self.rng.permutation(len(self.pools[k])).tolist()
            item = self.pools[k][self.order[k].pop()]
            n = min(item.labels, self.limits[k] - self.tokens[k]) if self.budget else item.labels
            rows.append((item, n))
            self.tokens[k] += n
            self.draws[k] += 1
            self.partial[k] += int(n < item.labels)
        if not rows:
            raise StopIteration
        return batch(rows, device)

    def report(self):
        return {
            "budget": self.budget, "budget_reached": self.done,
            "graded": dict(self.tokens), "draws": dict(self.draws),
            "distinct": {k: min(self.draws[k], len(self.pools[k])) for k in self.mix},
            "partially_graded_rows": dict(self.partial),
        }


def fixed_batches(pool, count, batch_size, device):
    """A stable subset per kind, independent of model seed, training draws and mixture."""
    indices = np.random.RandomState(0).permutation(len(pool))[:count]
    for start in range(0, len(indices), batch_size):
        rows = [(pool[i], pool[i].labels) for i in indices[start:start + batch_size]]
        yield batch(rows, device)
