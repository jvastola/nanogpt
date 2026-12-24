"""Compiled MLX implementation for the paired benchmark. Use --recipe nanochat-muon for the Muon stack."""

from __future__ import annotations

# Delay importing MLX until the worker starts so --help works without Metal.
if __name__ == "__main__":
    from bench_frameworks import main

    main(backend="mlx")
    raise SystemExit

from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import torch
from mlx.utils import tree_flatten


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.h = cfg.n_embd, cfg.n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(d // self.h, traditional=True, base=10000.0)
        self.qk_norm = cfg.qk_norm

    def __call__(self, x):
        B, T, C = x.shape
        q, k, v = mx.split(self.qkv(x), 3, axis=-1)
        q, k, v = (t.reshape(B, T, self.h, C // self.h).transpose(0, 2, 1, 3) for t in (q, k, v))
        if self.qk_norm:
            eps = float(np.finfo(np.float32).eps)  # torch.nn.functional.rms_norm default
            q, k = mx.fast.rms_norm(q, None, eps), mx.fast.rms_norm(k, None, eps)
        y = mx.fast.scaled_dot_product_attention(
            self.rope(q), self.rope(k), v, scale=(C // self.h) ** -0.5, mask="causal")
        return self.proj(y.transpose(0, 2, 1, 3).reshape(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.n_embd
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(4 * d, d, bias=False)
        self.relu2 = cfg.mlp == "relu2"

    def __call__(self, x):
        x = self.fc(x)
        return self.proj(mx.square(nn.relu(x)) if self.relu2 else nn.gelu(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.RMSNorm(cfg.n_embd, eps=1e-6)
        self.ln2 = nn.RMSNorm(cfg.n_embd, eps=1e-6)
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, initial):
        super().__init__()
        cfg = initial.cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = [Block(cfg) for _ in range(cfg.n_layer)]
        self.ln_f = nn.RMSNorm(cfg.n_embd, eps=1e-6)
        self.softcap = cfg.softcap
        # named_parameters omits the duplicate tied head, exactly as in this MLX module.
        self.load_weights([(key, mx.array(p.detach().numpy())) for key, p in initial.named_parameters()], strict=True)

    def __call__(self, idx):
        x = self.wte(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.wte.as_linear(self.ln_f(x))
        return self.softcap * mx.tanh(logits / self.softcap) if self.softcap else logits


class Muon(optim.Optimizer):
    """Mirror optim.Muon on transformer matrices only, including its aspect-ratio scaling."""

    def __init__(self, lr, decay):
        super().__init__()
        self.learning_rate = lr
        self.decay = decay

    def init_single(self, parameter, state):
        state["momentum"] = mx.zeros_like(parameter)

    def apply_single(self, gradient, parameter, state):
        state["momentum"] = 0.95 * state["momentum"] + gradient
        x = gradient + 0.95 * state["momentum"]
        x = x / (mx.sqrt(mx.sum(x * x)) + 1e-7)
        rows, cols = parameter.shape
        if rows > cols:
            x = x.T
        for _ in range(5):
            a = x @ x.T
            x = 3.4445 * x + (-4.7750 * a + 2.0315 * a @ a) @ x
        if rows > cols:
            x = x.T
        lr = self.learning_rate
        return parameter * (1 - lr * self.decay) - lr * max(1.0, rows / cols) ** 0.5 * x


def loss_fn(model, x, y):
    return nn.losses.cross_entropy(model(x), y).mean()


class MLXTrainer:
    def __init__(self, initial, args):
        self.device = "cpu" if args.cpu else "gpu"
        mx.set_default_device(mx.cpu if args.cpu else mx.gpu)
        if not args.cpu:
            mx.reset_peak_memory()
        self.initial = initial
        self.model = GPT(initial)
        self.lr = args.lr
        self.muon_lr = args.muon_lr
        self.muon = args.optimizer == "muon"
        adam = dict(learning_rate=args.lr, betas=[0.9, 0.95], bias_correction=True)
        opts = [optim.AdamW(**adam, weight_decay=args.weight_decay), optim.AdamW(**adam, weight_decay=0.0)]
        filters = [lambda path, p: p.ndim >= 2]
        if self.muon:
            opts.insert(0, Muon(args.muon_lr, args.weight_decay))
            filters.insert(0, lambda path, p: p.ndim == 2 and path != "wte.weight")
        self.opt = optim.MultiOptimizer(opts, filters)
        self.opt.init(self.model.trainable_parameters())
        self.state = [self.model.state, self.opt.state]
        value_and_grad = nn.value_and_grad(self.model, loss_fn)

        @partial(mx.compile, inputs=self.state, outputs=self.state)
        def update(x, y):
            loss, grads = value_and_grad(self.model, x, y)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            self.opt.update(self.model, grads)
            return loss

        self.update = update

    def step(self, x, y, scale, profile=None):
        x, y = mx.array(x.numpy(), dtype=mx.int32), mx.array(y.numpy(), dtype=mx.int32)
        if profile:
            mx.eval(x, y)
            profile("transfer")
        self.opt.learning_rate = self.lr * scale
        if self.muon:
            self.opt.optimizers[0].learning_rate = self.muon_lr * scale
        loss = self.update(x, y)
        mx.async_eval(self.state, loss)
        if profile:
            profile("compiled_update")
        return loss

    def sync(self):
        mx.eval(self.state)
        mx.synchronize()

    def memory_stats(self):
        return {"peak_device_bytes": mx.get_peak_memory()} if self.device == "gpu" else {}

    @torch.no_grad()
    def torch_model(self):
        params = dict(self.initial.named_parameters())
        for key, value in tree_flatten(self.model.parameters()):
            params[key].copy_(torch.from_numpy(np.array(value, copy=True)))
        return self.initial
