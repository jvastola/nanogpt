"""Fixed-budget SoFT with exact vocabulary targets (arxiv.org/abs/2609.32493v2, §3).

Each input row is one trajectory. The sampler already shifts the labels and
uses -1 for context, padding, and positions outside the training budget.
"""

import torch
import torch.nn.functional as F


def _floors(gold, fraction):
    """Solve sum relu(tau - p_gold) = fraction * sum(1 - p_gold) per row.

    A value of one at ignored positions contributes zero to both sums.
    Fixed iterations avoid synchronizing the accelerator inside bisection.
    """
    budget = (1 - gold).sum(1, keepdim=True) * fraction
    lo, hi = torch.zeros_like(budget), torch.ones_like(budget)
    if fraction == 0:
        return lo
    if fraction == 1:
        return hi
    for _ in range(28):
        mid = (lo + hi) * 0.5
        below = (mid - gold).clamp_min(0).sum(1, keepdim=True) < budget
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    return (lo + hi) * 0.5


def loss(model, reference, x, y, fraction, *, head_chunk_size=0):
    """Mean cross-entropy on graded tokens against an evaluation-mode base copy.

    Only project supervised positions. For more than one chunk, recompute
    reference probabilities from frozen hidden states and checkpoint the
    student head so even backward needs only O(chunk * vocab) logit storage.
    A chunk size of zero selects the default of 512 graded tokens.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("SoFT fraction must be finite and in [0, 1]")
    if head_chunk_size < 0:
        raise ValueError("head_chunk_size must be nonnegative")
    if reference is model or reference.training:
        raise ValueError("SoFT requires a separate evaluation-mode reference")
    if x.ndim != 2 or x.shape != y.shape or y.dtype != torch.long:
        raise ValueError("expected matching [batch, time] inputs and long labels")
    if model.cfg.vocab_size != reference.cfg.vocab_size:
        raise ValueError("model and reference vocabularies differ")

    keep = y.reshape(-1).ne(-1).nonzero().flatten()
    if not keep.numel():
        raise ValueError("SoFT needs at least one graded token")
    labels = y.reshape(-1).index_select(0, keep)[:, None]
    if ((labels < 0) | (labels >= model.cfg.vocab_size)).any():
        raise ValueError("graded labels must be valid vocabulary IDs")
    size = head_chunk_size or 512
    chunked = labels.numel() > size

    @torch.no_grad()
    def probabilities(states):
        return F.softmax(reference.head(states), dim=-1, dtype=torch.float32)

    with torch.no_grad():
        base = reference.hidden(x).flatten(0, 1).index_select(0, keep)
        if chunked:
            gold = torch.cat([probabilities(h).gather(1, t)
                              for h, t in zip(base.split(size), labels.split(size))])
        else:
            cached = probabilities(base)
            gold = cached.gather(1, labels)
        padded = gold.new_ones(y.numel()).index_copy_(0, keep, gold.flatten()).view_as(y)
        floors = _floors(padded, fraction).expand_as(y).reshape(-1).index_select(0, keep)
        raised = torch.maximum(gold, floors[:, None])

    def chunk_loss(states, frozen, targets, p_gold, q_gold):
        with torch.no_grad():
            probs = probabilities(frozen) if chunked else cached
            # Preserve relative non-gold probabilities. Saturated p_gold = 1
            # yields a one-hot target without dividing by zero.
            scale = (1 - q_gold) / (1 - p_gold).clamp_min(1e-12)
            q = (probs * scale).scatter_(1, targets, q_gold)
        logp = F.log_softmax(model.head(states), dim=-1, dtype=torch.float32)
        return -(q * logp).sum()

    student = model.hidden(x).flatten(0, 1).index_select(0, keep)
    total = gold.new_zeros(())
    for args in zip(*(a.split(size) for a in (student, base, labels, gold, raised))):
        if chunked and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            total = total + checkpoint(chunk_loss, *args, use_reentrant=False, preserve_rng_state=False)
        else:
            total = total + chunk_loss(*args)
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite SoFT loss, check student and reference logits")
    return total / labels.numel()
