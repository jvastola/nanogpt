"""Samplers for generation: temperature, top-k, min-p, and DRY ("Don't Repeat Yourself").

Why not a classic repetition penalty: it divides the logit of *every* token already in the context, so it
punishes the tokens code and prose must repeat (`self`, `)`, `the`, indentation) as much as a loop.
DRY (from text-generation-webui / koboldcpp / llama.cpp) only penalizes a token if it would *extend a
sequence that already occurred*, and the penalty grows exponentially with the length of that repeat:

    penalty(t) = multiplier * base ** (match_len - allowed_len)    if match_len >= allowed_len

where match_len is the longest suffix of the context that, earlier in the context, was followed by t.
Repeating a 2-token phrase is free; re-emitting a 12-token heading is nearly impossible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import re

import torch
import torch.nn.functional as F

from model import KVCache


@dataclass
class SamplerConfig:
    temperature: float = 0.8
    top_k: int = 0
    min_p: float = 0.05  # drop tokens with p < min_p * p(top token); adapts to how sure the model is
    dry_multiplier: float = 0.8  # 0 disables DRY
    dry_base: float = 1.75
    dry_allowed_len: int = 2
    dry_range: int = 512  # how far back to look for repeats
    breakers: set[int] = field(default_factory=set)  # token ids a repeat can't span (e.g. <|end|>)
    rep_penalty: float = 1.0  # classic CTRL-style penalty, for comparison only

    @classmethod
    def preset(cls, name: str, breakers: set[int] = frozenset()) -> "SamplerConfig":
        return {
            "topk": cls(top_k=50, min_p=0.0, dry_multiplier=0.0),  # what chat.py did before
            "minp": cls(min_p=0.05, dry_multiplier=0.0),
            "reppen": cls(top_k=50, min_p=0.0, dry_multiplier=0.0, rep_penalty=1.3),
            "dry": cls(min_p=0.05, breakers=set(breakers)),
        }[name]


def dry_penalties(ctx: list[int], cfg: SamplerConfig) -> dict[int, float]:
    """{token: penalty} for tokens that would extend a repeated sequence. O(range * match) per step."""
    ctx = ctx[-cfg.dry_range :]
    n = len(ctx)
    if n < 2:
        return {}
    last = ctx[-1]
    if last in cfg.breakers:
        return {}
    out: dict[int, float] = {}
    for j in range(n - 2, -1, -1):  # earlier positions whose token equals the last one
        if ctx[j] != last:
            continue
        nxt = ctx[j + 1]
        if nxt in cfg.breakers:
            continue
        k = 1  # length of the match ending at j vs ending at n-1
        while k <= j and ctx[j - k] == ctx[n - 1 - k] and ctx[j - k] not in cfg.breakers:
            k += 1
        if k >= cfg.dry_allowed_len:
            out[nxt] = max(out.get(nxt, 0.0), cfg.dry_multiplier * cfg.dry_base ** (k - cfg.dry_allowed_len))
    return out


def sample(logits: torch.Tensor, ctx: list[int], cfg: SamplerConfig) -> int:
    """logits: (vocab,) for the next position; ctx: tokens so far (prompt + generated)."""
    logits = logits.float().clone()
    if cfg.rep_penalty != 1.0 and ctx:
        seen = torch.tensor(sorted(set(ctx[-cfg.dry_range :])), device=logits.device)
        v = logits[seen]
        logits[seen] = torch.where(v > 0, v / cfg.rep_penalty, v * cfg.rep_penalty)
    if cfg.dry_multiplier > 0:
        for t, p in dry_penalties(ctx, cfg).items():
            if t < logits.numel():
                logits[t] -= p
    logits = logits / max(cfg.temperature, 1e-5)
    if cfg.top_k:
        v, _ = torch.topk(logits, min(cfg.top_k, logits.numel()))
        logits[logits < v[-1]] = -float("inf")
    probs = F.softmax(logits, dim=-1)
    if cfg.min_p > 0:
        probs[probs < cfg.min_p * probs.max()] = 0.0
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1).item())


def generate(model, ids: list[int], max_new: int, cfg: SamplerConfig, stop_ids=(), *, use_cache=False):
    """Yields new token ids; stops after yielding a stop id."""
    yield from generate_constrained(model, ids, max_new, cfg, stop_ids, use_cache=use_cache)


def repetition_stats(text: str) -> dict:
    """rep4: share of word 4-grams that already occurred in the same text (0 = no repeats).
    loop: some non-empty line appears 3+ times. distinct2: unique word bigrams / bigrams."""
    w = text.split()
    g4 = [tuple(w[i : i + 4]) for i in range(len(w) - 3)]
    g2 = [tuple(w[i : i + 2]) for i in range(len(w) - 1)]
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return {"rep4": 1 - len(set(g4)) / len(g4) if g4 else 0.0,
            "loop": any(lines.count(l) >= 3 for l in set(lines)),
            "distinct2": len(set(g2)) / len(g2) if g2 else 1.0}


class ToolCallConstraint:
    """Grammar-style constrained decoding for tool calls (cf. XGrammar / Outlines structural tags): only constrains
    the text between <|tool_call|> and <|/tool_call|>, using the registry learned by tool_validator.py:
      - the name line must be (a prefix of) a known tool name
      - the first argument line must start with one of that tool's keys
      - `cmd:` / `command:` must start with a known program
      - <|/tool_call|> is only allowed once the tool's required keys are present
    Checks the model's top-k candidates each step and masks the rest; free text outside calls is untouched."""

    def __init__(self, tok, registry: dict, top_k: int = 100, min_count: int = 20):
        import prepare as P

        self.tok = tok
        self.start, self.end = tok.token_to_id(P.TOOL_CALL), tok.token_to_id(P.END_TOOL_CALL)
        self.tools = {n: t for n, t in registry["tools"].items() if t["count"] >= min_count}
        self.progs = set(registry.get("executables", [])) | {"cd", "echo", "printf", "test"}
        self.top_k = top_k

    def partial(self, ctx: list[int]) -> list[int] | None:
        """Token ids of the call being written, or None when not inside a call."""
        for i in range(len(ctx) - 1, max(-1, len(ctx) - 400), -1):
            if ctx[i] == self.end:
                return None
            if ctx[i] == self.start:
                return ctx[i + 1 :]
        return None

    def ok(self, text: str, closing: bool = False) -> bool:
        if "\n" not in text:
            return not closing and any(n.startswith(text) for n in self.tools)
        name, rest = text.split("\n", 1)
        tool = self.tools.get(name)
        if tool is None:
            return False
        lines = rest.split("\n")
        first = lines[0]
        keys = [k + ":" for k in tool["keys"]] or ["input:"]
        if not any(k.startswith(first) or first.startswith(k) for k in keys):
            return tool["keys"] == ["input"]  # free-form tools (apply_patch, exec) take raw input lines
        m = re.match(r"(?:cmd|command): ?(\S*)(\s?)", first)
        if m is not None and first.rstrip() in ("command:", "cmd:"):
            m2 = re.match(r"(\S*)(\s?)", lines[1]) if len(lines) > 1 else None  # value on the next line
            word, done = (m2.group(1), m2.group(2)) if m2 else (None, "")
        elif m is not None:
            word, done = m.group(1), m.group(2)
        else:
            word, done = None, ""
        if word:
            word = word.strip("'\"(")
            if done and word not in self.progs:
                return False
            if not done and not any(p.startswith(word) for p in self.progs):
                return False
        if closing:
            have = {l.split(":")[0] for l in lines if re.match(r"^[A-Za-z_][\w-]*:", l)}
            return all(k in have for k in tool["required"]) or tool["keys"] == ["input"]
        return True

    def mask(self, ctx: list[int], logits: torch.Tensor) -> torch.Tensor:
        part = self.partial(ctx)
        if part is None:
            return logits
        prefix = self.tok.decode(part, skip_special_tokens=False)
        allowed = []
        for k in (self.top_k, 2000):  # widen once if nothing in the top-k fits
            top = torch.topk(logits, min(k, logits.numel())).indices.tolist()
            for c in top:
                if c == self.end:
                    if self.ok(prefix, closing=True):
                        allowed.append(c)
                elif self.ok(self.tok.decode(part + [c], skip_special_tokens=False)):
                    allowed.append(c)
            if allowed:
                break
        if not allowed:
            if self.ok(prefix, closing=True):
                allowed = [self.end]  # complete enough: close the call rather than let it go invalid
            else:
                self.fallbacks = getattr(self, "fallbacks", 0) + 1
                return logits  # nothing fits: unconstrained (counted), validation still catches it
        out = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(allowed, device=logits.device)
        out[idx] = logits[idx]
        return out


@torch.no_grad()
def generate_constrained(model, ids: list[int], max_new: int, cfg: SamplerConfig, stop_ids=(),
                         constraint=None, *, use_cache=False):
    """generate() with an optional ToolCallConstraint applied before sampling."""
    device = next(model.parameters()).device
    ctx = list(ids)
    cache = KVCache(model.cfg.block_size) if use_cache else None
    for _ in range(max_new):
        width = cache.input_length if use_cache else model.cfg.block_size
        x = torch.tensor([ctx[-width:]], device=device)
        logits = model.decode_logits(x, cache) if use_cache else model(x)[0]
        raw = logits[0, -1].float()
        if constraint is not None:
            raw = constraint.mask(ctx, raw)
        t = sample(raw, ctx, cfg)
        ctx.append(t)
        yield t
        if t in stop_ids:
            return
