"""Allocate a fixed supervised-token budget using separate, training-only skill checks."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import replace
import hashlib
import random
import time

import torch

import sft_mix
import skill_worlds
from verified_tasks import turns


def priorities(passed, count, mode):
    """Keep some review everywhere. Favor the first unsolved level of each skill."""
    if mode not in ("uniform", "adaptive") or count < 1:
        raise ValueError("expected a curriculum mode and a positive probe count")
    result = {}
    for skill in skill_worlds.SKILLS:
        prerequisite = 1.0
        for level in skill_worlds.LEVELS:
            key = f"{skill}/{level}"
            hits = passed[key]
            if not 0 <= hits <= count:
                raise ValueError("invalid probe count")
            rate = hits / count
            weight = 0.1 + (1 - rate) * (0.2 + 0.8 * prerequisite)
            result[key] = weight if mode == "adaptive" else 1.0
            prerequisite = min(prerequisite, rate)
    return result


def build_worlds(tok, block_size, pools, seed, *, per_cell=128, probes=8):
    """Reject collisions across training, probes, replay and ordinary validation."""
    if not 1 <= probes <= 100 or not 1 <= per_cell <= 2900:
        raise ValueError("invalid world count")
    seen = {r.key for split in pools.values() for group in split.values() for r in group}
    buckets, checks = defaultdict(list), {}
    digest = hashlib.sha256()
    for skill in skill_worlds.SKILLS:
        for level in skill_worlds.LEVELS:
            key = f"{skill}/{level}"
            for i in [*range(probes), *range(100, 100 + per_cell)]:
                world = skill_worlds.case(skill, level, i, seed)
                episode = []
                for turn in turns(world):
                    row = sft_mix.encode_row(tok, turn, block_size)
                    if row.key in seen:
                        raise ValueError(f"repeated world prompt {turn['id']}")
                    seen.add(row.key)
                    digest.update(f"{key}:{i}:{row.first}:{len(row.ids)}:".encode())
                    digest.update(row.ids.tobytes())
                    episode.append(row)
                    if i >= 100:
                        buckets[turn["kind"], key].append(row)
                if sum(r.labels for r in episode) > 64:
                    raise ValueError(f"reference exceeds generation budget {world.id}")
                if i < probes:
                    checks[key, i] = episode
    return dict(buckets), checks, digest.hexdigest()


@torch.inference_mode()
def score_probes(model, checks, batch_size=16):
    """Parallel teacher-forced token checks. An episode must match every reference ID.

    Count this as a training diagnostic. Development uses real greedy generation,
    which can also emit an equivalent string with an alternate tokenization.
    """
    device = next(model.parameters()).device
    was_training = model.training
    failed, positions, labels = set(), 0, 0
    rows = sorted(((key, row) for key, episode in checks.items() for row in episode),
                  key=lambda pair: len(pair[1].ids))
    model.eval()
    try:
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            x, y = sft_mix.batch([(r, r.labels) for _, r in chunk], device)
            positions += x.numel()
            keep = y.reshape(-1).ne(-1).nonzero().flatten()
            labels += keep.numel()
            h = model.hidden(x).flatten(0, 1).index_select(0, keep)
            logits = model.head(h)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("nonfinite curriculum logits")
            wrong = logits.argmax(-1).ne(y.reshape(-1).index_select(0, keep))
            failed.update(chunk[i][0] for i in (keep[wrong] // x.size(1)).tolist())
    finally:
        model.train(was_training)
    passed = Counter(key for key, _ in checks)
    passed.subtract(key for key, _ in failed)
    return dict(passed), positions, labels, failed


def length_batches(rows, step, rng):
    """Regroup a finite stage by length, then randomize complete updates.

    Keep every (prompt, supervised position) pair. Split replies only at a
    label boundary and keep any short update at the very end of the run.
    """
    batches, current = [], []
    remaining = step
    for row, labels in sorted(rows, key=lambda pair: len(pair[0].ids)):
        while labels:
            take = min(labels, remaining)
            current.append((row, take))
            remaining -= take
            labels -= take
            if not remaining:
                batches.append(current)
                current, remaining = [], step
            if labels:
                row = replace(row, first=row.first + take)
    rng.shuffle(batches)
    if current:
        batches.append(current)
    return batches


class Curriculum:
    """Separate random streams per bucket and exact label counts per optimizer step."""

    def __init__(self, pools, mix, budget, seed, worlds, mode, labels_per_step=128, bucket_steps=0):
        if budget <= 0 or labels_per_step < 1 or not {"answer", "action"} & mix.keys():
            raise ValueError("curriculum needs a positive budget, step size and answer or action mix")
        buckets, self.checks, self.digest = worlds
        self.mode, self.budget, self.step = mode, budget, labels_per_step
        self.bucket_steps = bucket_steps
        self.batch_rng = random.Random(f"length-order-{seed}")
        self.planned = deque()
        self.limits = sft_mix.quotas(mix, budget)
        self.pools = {(k, "core"): pools[k] for k in mix}
        self.pools.update({k: rows for k, rows in buckets.items() if k[0] in mix})
        self.cells = {k: [name for kind, name in self.pools if kind == k and name != "core"] for k in mix}
        # Reserve 20% of each applicable kind for the original training pool.
        # Recovery and real replay have no graduated buckets and keep their full share.
        self.targets = {}
        for kind, n in self.limits.items():
            world = n * 4 // 5 if self.cells[kind] else 0
            self.targets[kind, False] = n - world
            if world:
                self.targets[kind, True] = world
        self.rng = {k: random.Random(f"worlds-v1-{seed}-{k}") for k in self.pools}
        self.orders = {k: [] for k in self.pools}
        self.used, self.draws, self.stage, self.graded = Counter(), Counter(), Counter(), Counter()
        self.partial, self.history, self.pending = Counter(), [], None
        self.positions = self.real_positions = self.consumed = 0

    @property
    def done(self):
        return self.consumed == self.budget

    def refresh(self, model):
        if self.planned:
            raise RuntimeError("cannot refresh before the planned stage has been consumed")
        start = time.perf_counter()
        passed, positions, labels, _ = score_probes(model, self.checks)
        count = len(self.checks) // len(passed)
        self.weights = priorities(passed, count, self.mode)
        self.stage.clear()
        self.history.append(dict(at_label=self.consumed, per_cell=count, passed=passed,
                                 weights=self.weights, positions=positions, labels=labels,
                                 seconds=time.perf_counter() - start))
        return sum(passed.values()), len(self.checks)

    def _next(self):
        lane = min((k for k, n in self.targets.items() if self.used[k] < n),
                   key=lambda k: self.used[k] / self.targets[k])
        kind, world = lane
        cell = "core"
        if world:
            cell = min(self.cells[kind], key=lambda c: self.stage[kind, c] / self.weights[c])
        key = kind, cell
        order = self.orders[key]
        if not order:
            order.extend(range(len(self.pools[key])))
            self.rng[key].shuffle(order)
        row = self.pools[key][order.pop()]
        self.draws[key] += 1
        n = min(row.labels, self.targets[lane] - self.used[lane])
        self.partial[kind] += int(n < row.labels)
        return key, row, n

    def _reserve(self, remaining):
        rows = []
        while remaining:
            key, row, n = self.pending or self._next()
            kind, cell = key
            take = min(n, remaining)
            rows.append((row, take))
            # If an update ends within a reply, carry all unscored labels into
            # the next one. Earlier labels become context and are never paid twice.
            self.pending = (key, replace(row, first=row.first + take), n - take) if take < n else None
            self.used[kind, cell != "core"] += take
            self.stage[key] += take
            self.graded[key] += take
            remaining -= take
        return rows

    def get(self, size, device):
        if self.done:
            raise StopIteration
        if not self.history:
            raise ValueError("refresh the training probes before sampling")
        if self.bucket_steps:
            if not self.planned:
                n = min(self.step * self.bucket_steps, self.budget - self.consumed)
                self.planned.extend(length_batches(self._reserve(n), self.step, self.batch_rng))
            rows = self.planned.popleft()
        else:
            rows = self._reserve(min(self.step, self.budget - self.consumed))
        if len(rows) > size:
            raise ValueError(f"curriculum update needs {len(rows)} rows, increase --batch-size")
        x, y = sft_mix.batch(rows, device)
        self.consumed += sum(n for _, n in rows)
        self.positions += x.numel()
        self.real_positions += sum(len(r.ids) - 1 for r, _ in rows)
        return x, y

    def report(self):
        if self.planned:
            raise RuntimeError("bucket accounting is available only at stage boundaries")
        return dict(budget=self.budget, budget_reached=self.done, worlds_sha256=self.digest,
                    graded={k: self.used[k, True] + self.used[k, False] for k in self.limits},
                    partially_graded_rows=dict(self.partial), input_positions=self.positions,
                    unpadded_positions=self.real_positions, probes=self.history,
                    buckets={f"{k}/{c}": dict(labels=self.graded[k, c], draws=self.draws[k, c],
                             distinct=min(self.draws[k, c], len(pool)), size=len(pool))
                             for (k, c), pool in self.pools.items()})
