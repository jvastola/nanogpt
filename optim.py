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
    """Approximately orthogonalize G (the quintic iteration from modded-nanogpt), in fp32."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    X = X / (X.norm() + 1e-7)
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if transpose else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                                      weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("momentum", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                upd = newton_schulz(upd, g["ns_steps"]).to(p.dtype)
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                # scale so the RMS update size is about the same for tall and wide matrices
                p.add_(upd, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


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


def build(model, name: str, lr: float, weight_decay: float, muon_lr: float = 0.02, emb_lr_mult: float = 1.0):
    """Returns an optimizer whose groups all carry `base_lr` (the peak LR the schedule scales).
    emb_lr_mult: the token embedding (tied with the head unless --untie) gets lr * emb_lr_mult in its own AdamW
    group (nanochat uses a much higher embedding LR than for matrices)."""
    emb = [model.wte.weight] if emb_lr_mult != 1.0 else []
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
        matrices = [p for p in decay if id(p) not in embed]
        others = [p for p in decay if id(p) in embed]
        adam = torch.optim.AdamW([{"params": others, "weight_decay": weight_decay},
                                  {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))
        opt = Combined(Muon(matrices, lr=muon_lr, weight_decay=weight_decay), adam)
    else:
        raise ValueError(f"unknown optimizer {name}")
    if emb:
        emb_opt = torch.optim.AdamW([{"params": emb, "weight_decay": 0.0}], lr=lr * emb_lr_mult, betas=(0.9, 0.95))
        opt = Combined(*(opt.opts if isinstance(opt, Combined) else [opt]), emb_opt)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    return opt
