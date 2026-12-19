"""A small decoder-only transformer in the spirit of nanoGPT, with a few modern touches:
RMSNorm, rotary position embeddings, fused SDPA attention (works on MPS), tied embeddings.

Optional (all off by default, so older checkpoints load and behave exactly as before), for ablate.py:
  qk_norm   RMS-normalize q and k per head (nanochat, modded-nanogpt)
  mlp       "gelu" or "relu2" (ReLU squared, modded-nanogpt / nanochat)
  softcap   cap logits smoothly at +-softcap (Gemma 2, nanochat uses 15)
  untie     separate output head instead of reusing the token embedding
  mtp       multi-token prediction depth (DeepSeek-V3 style sequential modules): module k predicts token
            t+k+1 from the previous depth's hidden state and the embedding of token t+k. Training adds
            mtp_weight * mean(aux losses); eval/inference ignore the modules (reported loss stays next-token).
  qk_gain   (with qk_norm) learnable per-head scale on q, initialised to this value (parameter-golf: ~5)
  mlp       also "leaky_relu2" = LeakyReLU(0.5)^2 (parameter-golf)
  mlp_mult  MLP hidden size as a multiple of n_embd (default 4; parameter-golf / autoresearch-mlx favour 3)
  parallel  attention and MLP read the same input and add in parallel (parameter-golf "parallel residuals")
  recur     depth recurrence "A-BxN": run layers A..B N times in a row, e.g. "1-2x2" -> 0,1,2,1,2,3
  embed_bottleneck  factored tied embedding: tokens embed to this width, then a learned up-projection to n_embd
            (and down before the tied head). At a 16k vocab the embedding is most of a tiny model (parameter-golf)
  backout   subtract a learned fraction (init 0.2) of the mid-depth residual before the head (nanochat)
  ln_scale  scale block norms by 1/sqrt(layer+1) (parameter-golf)
  embed_norm RMS-normalize token embeddings before the first block (nanochat)
  z_loss    add z_loss * mean(logsumexp(logits)^2) to the training loss (PaLM; parameter-golf ternary record)
  qat_bits  fake-quantize Linear weights in attention/MLP to N bits (per-output-channel, symmetric) with a
            straight-through estimator, when enabled via set_qat(). quantize_weights_() does real (PTQ) rounding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 8192
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    qk_norm: bool = False
    mlp: str = "gelu"
    softcap: float = 0.0
    untie: bool = False
    mtp: int = 0
    mtp_weight: float = 0.3
    qat_bits: int = 0
    qk_gain: float = 0.0
    mlp_mult: int = 4
    parallel: bool = False
    recur: str = ""
    embed_bottleneck: int = 0
    backout: bool = False
    ln_scale: bool = False
    embed_norm: bool = False
    z_loss: float = 0.0


def layer_order(n_layer: int, recur: str) -> list[int]:
    """Block execution order for depth recurrence, e.g. layer_order(4, "1-2x2") == [0, 1, 2, 1, 2, 3]."""
    if not recur:
        return list(range(n_layer))
    span, times = recur.split("x")
    a, b = (int(v) for v in span.split("-"))
    assert 0 <= a <= b < n_layer and int(times) >= 1, f"bad recur spec {recur!r} for {n_layer} layers"
    return list(range(a)) + list(range(a, b + 1)) * int(times) + list(range(b + 1, n_layer))


def fake_quant(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-output-channel quantization to `bits`, with a straight-through gradient."""
    qmax = 2 ** (bits - 1) - 1
    scale = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    wq = (w / scale).round().clamp(-qmax - 1, qmax) * scale
    return w + (wq - w).detach()


class QLinear(nn.Linear):
    """nn.Linear whose weight is fake-quantized while `qat_bits` > 0 (set by GPT.set_qat)."""

    qat_bits = 0

    def forward(self, x):
        w = fake_quant(self.weight, self.qat_bits) if self.qat_bits else self.weight
        return F.linear(x, w, self.bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_cache(seq_len: int, head_dim: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv)  # (T, hd/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, hd); rotate pairs (even, odd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = QLinear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = QLinear(cfg.n_embd, cfg.n_embd, bias=False)
        self.dropout = cfg.dropout
        self.qk_norm = cfg.qk_norm
        self.q_gain = nn.Parameter(torch.full((1, cfg.n_head, 1, 1), cfg.qk_gain)) if cfg.qk_norm and cfg.qk_gain else None

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.qk_norm:
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
            if self.q_gain is not None:
                q = q * self.q_gain
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = QLinear(cfg.n_embd, cfg.mlp_mult * cfg.n_embd, bias=False)
        self.proj = QLinear(cfg.mlp_mult * cfg.n_embd, cfg.n_embd, bias=False)
        self.act = cfg.mlp

    def forward(self, x):
        h = self.fc(x)
        if self.act == "relu2":
            h = F.relu(h).square()
        elif self.act == "leaky_relu2":
            h = F.leaky_relu(h, 0.5).square()
        else:
            h = F.gelu(h)
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig, layer: int = 0):
        super().__init__()
        self.scale = 1.0 / math.sqrt(layer + 1) if cfg.ln_scale else 1.0
        self.ln1, self.ln2 = RMSNorm(cfg.n_embd), RMSNorm(cfg.n_embd)
        self.attn, self.mlp = Attention(cfg), MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.parallel = cfg.parallel

    def forward(self, x, cos, sin):
        s = self.scale
        if self.parallel:
            return x + self.drop(self.attn(self.ln1(x) * s, cos, sin)) + self.drop(self.mlp(self.ln2(x) * s))
        x = x + self.drop(self.attn(self.ln1(x) * s, cos, sin))
        return x + self.drop(self.mlp(self.ln2(x) * s))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        e = cfg.embed_bottleneck or cfg.n_embd
        self.wte = nn.Embedding(cfg.vocab_size, e)
        self.emb_up = nn.Linear(e, cfg.n_embd, bias=False) if cfg.embed_bottleneck else None
        self.emb_down = nn.Linear(cfg.n_embd, e, bias=False) if cfg.embed_bottleneck else None
        self.emb_norm = RMSNorm(cfg.n_embd) if cfg.embed_norm else None
        self.backout_lambda = nn.Parameter(torch.tensor(0.2)) if cfg.backout else None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layer))
        self.order = layer_order(cfg.n_layer, cfg.recur)
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(e, cfg.vocab_size, bias=False)
        if not cfg.untie:
            self.lm_head.weight = self.wte.weight  # weight tying
        # multi-token prediction modules (training-only auxiliary heads; share wte, ln_f and lm_head)
        self.mtp = nn.ModuleList(
            nn.ModuleDict({"norm_h": RMSNorm(cfg.n_embd), "norm_e": RMSNorm(cfg.n_embd),
                           "proj": nn.Linear(2 * cfg.n_embd, cfg.n_embd, bias=False), "block": Block(cfg)})
            for _ in range(cfg.mtp))
        cos, sin = rope_cache(cfg.block_size, cfg.n_embd // cfg.n_head)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init)
        for name, p in self.named_parameters():  # GPT-2 scaled init on residual projections
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed(self, idx):
        x = self.wte(idx)
        if self.emb_up is not None:
            x = self.emb_up(x)
        if self.emb_norm is not None:
            x = self.emb_norm(x)
        return x

    def head(self, x):
        h = self.ln_f(x)
        if self.emb_down is not None:
            h = self.emb_down(h)
        logits = self.lm_head(h)
        if self.cfg.softcap:
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)
        return logits

    def forward(self, idx, targets=None, return_all_logits: bool = False):
        T = idx.size(1)
        assert T <= self.cfg.block_size, f"sequence {T} > block_size {self.cfg.block_size}"
        x = self.drop(self.embed(idx))
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        mid = None
        for j, i in enumerate(self.order):
            x = self.blocks[i](x, cos, sin)
            if self.backout_lambda is not None and j == len(self.order) // 2 - 1:
                mid = x
        if mid is not None:
            x = x - self.backout_lambda * mid
        if targets is None and not return_all_logits:
            return self.head(x[:, [-1], :]), None
        logits = self.head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        if self.training and self.cfg.z_loss:
            loss = loss + self.cfg.z_loss * torch.logsumexp(logits.float(), -1).pow(2).mean()
        if self.training and self.cfg.mtp:
            h, aux = x, []
            for k, m in enumerate(self.mtp, start=1):
                L = T - k  # positions that still have a target k tokens further on
                if L <= 0:
                    break
                e = self.embed(targets[:, k - 1 : k - 1 + L].clamp_min(0))  # token t+k (ignored targets -> 0)
                h = m["proj"](torch.cat([m["norm_h"](h[:, :L]), m["norm_e"](e)], dim=-1))
                h = m["block"](h, cos[:L], sin[:L])
                lk = self.head(h)
                aux.append(F.cross_entropy(lk.reshape(-1, lk.size(-1)), targets[:, k : k + L].reshape(-1), ignore_index=-1))
            if aux:
                self.last_main_loss = loss.detach()
                loss = loss + self.cfg.mtp_weight * torch.stack(aux).mean()
        return logits, loss

    def set_qat(self, bits: int):
        """Turn fake quantization of attention/MLP weights on (bits > 0) or off (0)."""
        for m in self.modules():
            if isinstance(m, QLinear):
                m.qat_bits = bits

    @torch.no_grad()
    def quantize_weights_(self, bits: int):
        """Real post-training quantization of attention/MLP weights, in place (for measuring PTQ loss)."""
        for m in self.modules():
            if isinstance(m, QLinear):
                m.weight.copy_(fake_quant(m.weight, bits))

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95)):
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        return torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr,
            betas=betas,
        )

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature=0.8, top_k=50, stop_ids=()):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, nxt), dim=1)
            yield nxt.item()
            if nxt.item() in stop_ids:
                return
