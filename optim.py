"""Optimizers to compare against AdamW (see RESEARCH.md and hypotheses.md).

  adamw  the baseline. Per "Fantastic Pretraining Optimizers" (Wen et al. 2025), most reported speedups over
         AdamW shrink once its learning rate is tuned, so ablations always include an AdamW LR sweep.
  muon   orthogonalized momentum for 2-D weight matrices (Keller Jordan 2024; "Muon is Scalable", Moonlight
         2025): the update G is replaced by the nearest semi-orthogonal matrix, computed with 5 Newton-Schulz
         iterations. Embeddings, the output head and 1-D params (norms) still use AdamW. Reported: ~1.3x over a
         tuned AdamW below ~0.5B params (Wen et al.), 1.4-1.7x at 51M in a 2026 overtraining study.
  lion   sign of an interpolated momentum (Chen et al. 2023, found by program search): AdamW-like quality with
         half the optimizer state; needs a ~3-10x smaller LR and larger weight decay.

All are plain tensor ops, so they run on MPS. Each param group keeps its own `base_lr`; train.py scales every
group by the schedule (lr_at / peak lr), so Muon's much larger LR follows the same warmup/decay shape.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Orthogonalize one matrix or a stack of equal-size matrices, independently in fp32."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    batched = X.ndim == 3
    norm = torch.linalg.vector_norm(X, dim=(-2, -1), keepdim=True) if batched else X.norm()
    X = X / (norm + 1e-7)
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT
    for _ in range(steps):
        A = X @ X.mT
        if batched:
            # Fold the scalar multiplies and adds into the two batch products.
            B = torch.baddbmm(A, A, A, beta=b, alpha=c)
            X = torch.baddbmm(X, B, X, beta=a)
        else:
            X = a * X + (b * A + c * A @ A) @ X
    return X.mT if transpose else X


class Muon(torch.optim.Optimizer):
    """Batch at most batch_size matrices per iteration. One uses the original scalar path."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0, batch_size=1):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Muon batch_size must be a positive integer")
        # A runtime memory limit, independent of the checkpoint's optimizer state.
        self.batch_size = batch_size
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    def _direction(self, p, group):
        state = self.state[p]
        if "momentum" not in state:
            state["momentum"] = torch.zeros_like(p)
        m = group["momentum"]
        buf = state["momentum"].mul_(m).add_(p.grad)
        return p.grad.add(buf, alpha=m) if group["nesterov"] else buf

    def _chunks(self, params):
        pending = {}
        for p in params:
            if p.grad is None:
                continue
            if self.batch_size == 1:
                yield [p]
                continue
            key = (p.device, p.dtype, p.shape)
            chunk = pending.setdefault(key, [])
            chunk.append(p)
            if len(chunk) == self.batch_size:
                yield pending.pop(key)
        yield from pending.values()

    def _step_chunk(self, params, group):
        first = params[0]
        if len(params) == 1:
            updates = (newton_schulz(self._direction(first, group), group["ns_steps"]).to(first.dtype),)
        else:
            stacked = torch.stack([self._direction(p, group) for p in params])
            updates = newton_schulz(stacked, group["ns_steps"]).to(first.dtype).unbind(0)
        # Scale so the RMS update size is about the same for tall and wide matrices.
        scale = max(1.0, first.size(0) / first.size(1)) ** 0.5
        for p, upd in zip(params, updates):
            if group["weight_decay"]:
                p.mul_(1 - group["lr"] * group["weight_decay"])
            p.add_(upd, alpha=-group["lr"] * scale)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for chunk in self._chunks(g["params"]):
                self._step_chunk(chunk, g)


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("exp_avg", torch.zeros_like(p))
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(torch.sign(m * b1 + p.grad * (1 - b1)), alpha=-g["lr"])
                m.mul_(b2).add_(p.grad, alpha=1 - b2)


class Combined:
    """Several optimizers behind one step()/zero_grad()/param_groups/state_dict interface."""

    def __init__(self, *opts):
        self.opts = [o for o in opts if o is not None]

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def step(self):
        for o in self.opts:
            o.step()

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return {"opts": [o.state_dict() for o in self.opts]}

    def load_state_dict(self, sd):
        for o, s in zip(self.opts, sd["opts"]):
            o.load_state_dict(s)


def build(model, name: str, lr: float, weight_decay: float, muon_lr: float = 0.02, emb_lr_mult: float = 1.0,
          muon_batch_size: int = 1, emb_weight_decay: float | None = None):
    """Returns an optimizer whose groups all carry `base_lr` (the peak LR the schedule scales).
    emb_lr_mult: the token embedding (tied with the head unless --untie) gets lr * emb_lr_mult in its own AdamW
    group (nanochat uses a much higher embedding LR than for matrices)."""
    # Keep old group layouts for checkpoints. Explicit decay isolates LR changes in a sweep.
    emb = [model.wte.weight] if emb_lr_mult != 1.0 or emb_weight_decay is not None else []
    decay = [p for p in model.parameters() if p.dim() >= 2 and not any(p is e for e in emb)]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    if name == "adamw":
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
    elif name == "lion":
        opt = Lion([{"params": decay, "weight_decay": weight_decay},
                    {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    elif name == "muon":
        embed = {id(model.wte.weight), id(model.lm_head.weight)} - {id(e) for e in emb}  # (tied: same tensor)
        matrices = [p for p in decay if p.dim() == 2 and id(p) not in embed]
        others = [p for p in decay if p.dim() != 2 or id(p) in embed]
        adam = torch.optim.AdamW([{"params": others, "weight_decay": weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
        opt = Combined(Muon(matrices, lr=muon_lr, weight_decay=weight_decay, batch_size=muon_batch_size), adam)
    else:
        raise ValueError(f"unknown optimizer {name}")
    if emb:
        emb_opt = torch.optim.AdamW([{"params": emb, "weight_decay": emb_weight_decay or 0.0}],
                                    lr=lr * emb_lr_mult, betas=(0.9, 0.95))
        opt = Combined(*(opt.opts if isinstance(opt, Combined) else [opt]), emb_opt)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    return opt
