"""Fit a small discriminative action head. Checkpoint parameters stay frozen."""
from collections import Counter
import hashlib
import re

import torch
import torch.nn.functional as F

from guide_agent import ACTIONS, candidates


def features(text):
    words = re.findall("[a-z']+", text)
    return words + [" ".join(pair) for pair in zip(words, words[1:])]


@torch.no_grad()
def encode(reader, texts, vocab, kind):
    """The lexical and frozen-state branches see the same slot-masked requests."""
    parts = []
    if kind in ("lexical", "hybrid"):
        matrix = torch.zeros(len(texts), len(vocab))
        for i, text in enumerate(texts):
            for f in features(text):
                if f in vocab:
                    matrix[i, vocab[f]] = 1.
        parts.append(F.normalize(matrix))
    if kind in ("frozen", "hybrid"):
        model = reader.model
        if model.training:
            raise ValueError("Action features require an eval-mode checkpoint")
        states = []
        for i in range(0, len(texts), 32):
            rows = [reader.tok.encode(t).ids for t in texts[i:i+32]]
            if not all(0 < len(row) <= reader.capacity for row in rows):
                raise ValueError("The request exceeds the action encoder window")
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in rows], batch_first=True)
            # Causal attention keeps right padding invisible to real tokens.
            hidden = model.ln_f(model.hidden(ids.to(reader.device))).float().cpu()
            lengths = torch.tensor(list(map(len, rows)))
            valid = torch.arange(ids.shape[1]) < lengths[:, None]
            mean = (hidden * valid[:, :, None]).sum(1) / lengths[:, None]
            last = hidden[torch.arange(len(rows)), lengths - 1]
            states.append(torch.cat([F.normalize(mean), F.normalize(last)], dim=1))
        parts.append(F.normalize(torch.cat(states)))
    if not parts:
        raise ValueError("Unknown action encoder")
    return F.normalize(torch.cat(parts, dim=1))


def fingerprint(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mask(requests):
    return torch.tensor([[a in options for a in ACTIONS] for options in map(candidates, requests)])


def fit(reader, requests, actions, kind, digest):
    texts = [r.intent for r in requests]
    counts = Counter(f for t in texts for f in set(features(t)))
    vocab = {f: i for i, f in enumerate(sorted(k for k, n in counts.items() if n >= 2))}
    x = encode(reader, texts, vocab, kind)
    y = torch.tensor([ACTIONS.index(label) for label in actions])
    legal = mask(requests)
    if not legal[torch.arange(len(y)), y].all():
        raise ValueError("Training action lacks required arguments")
    # Smooth only over feasible alternatives. Forbidden logits receive no gradient.
    targets = 0.985 * F.one_hot(y, len(ACTIONS)) + 0.015 * legal / legal.sum(1, keepdim=True)
    weights = torch.zeros(x.shape[1], len(ACTIONS), requires_grad=True)
    bias = torch.zeros(len(ACTIONS), requires_grad=True)
    optimizer = torch.optim.AdamW([weights, bias], lr=0.12)
    for _ in range(120):
        optimizer.zero_grad()
        logits = (x @ weights + bias).masked_fill(~legal, -1e6)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
    return dict(version=2, actions=ACTIONS, kind=kind, checkpoint=digest, vocab=vocab,
                weights=weights.detach(), bias=bias.detach(), threshold=0.)


def predict(reader, head, requests):
    matrix = encode(reader, [r.intent for r in requests], head["vocab"], head["kind"])
    logits = (matrix @ head["weights"] + head["bias"]).masked_fill(~mask(requests), -torch.inf)
    probs = logits.softmax(-1)
    scores, indices = probs.max(-1)
    return [(ACTIONS[i], score) for i, score in zip(indices.tolist(), scores.tolist())]


def agree(first, second):
    """Require agreement of both learned heads. Apply the stricter score floor separately."""
    return [(a if a == b else "abstain", min(p, q))
            for (a, p), (b, q) in zip(first, second, strict=True)]


def floor(heads):
    return max(heads["lexical"]["threshold"], heads["hybrid"]["threshold"])


def load(path, checkpoint):
    head = torch.load(path, map_location="cpu", weights_only=True)
    if (head["version"] != 2 or head["actions"] != ACTIONS or head["checkpoint"] != fingerprint(checkpoint)
            or not 0 <= head["threshold"] <= 1 or not all(torch.isfinite(head[k]).all() for k in ("weights", "bias"))):
        raise ValueError("Invalid action head or incompatible base checkpoint")
    return head
