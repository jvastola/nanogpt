"""Find where the model goes wrong: on real text, in its own samples, and inside the network.

    uv run python diagnose.py --out out-remote                 # everything -> diagnose_report.html
    uv run python diagnose.py --out out-remote --samples 12 --oracle 8

1. Real text (teacher forcing): per-token loss on held-out chat and code, grouped by token kind
   (identifier, word, punctuation, whitespace, digit, special) and by where it sits (user / assistant /
   thinking / tool / code). Shows which kinds of tokens the model can't predict.
2. Samples: generate replies to held-out prompts and flag errors with simple detectors:
     stutter     a word or identifier part repeated: release_release, panel panel
     invented    a code identifier (snake_case, camelCase, foo()) never seen in the training text
     loop        a line repeated 3+ times
   For each error, the "branch point" is the token where the sample went wrong: a token picked with
   low probability (p < 0.15) means a SAMPLING error (a better sampler would avoid it); if every token
   in the span was the model's confident choice, it's a MODEL error (needs data / training).
3. Inside the model, at each flagged token:
     logit lens  the chosen token's rank after each layer (project the residual stream through the final
                 norm + output head): where the wrong prediction forms
     attention   which earlier token the last layers attend to most: a copy from context (an
                 "induction head" repeating what it saw) shows up as attention to the earlier copy
4. Oracle: K samples per prompt, picked four ways: at random, by the model's own mean log-prob, by
   fewest detected errors, and by overlap with the real reply (the oracle, which knows the answer).
   If the oracle pick is much better than random, good replies are reachable and reranking can help;
   if the model's own score also picks well, it can rerank without the oracle.

The report contains your conversation text: it's written locally and gitignored.
"""

from __future__ import annotations

import argparse
import html
import math
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import prepare as P
import sampling as SP
from chat import load
from bpc_eval import held_out_turns
from model import apply_rope
from train import pick_device

# ---------------------------------------------------------------- instrumented forward


@torch.no_grad()
def trace(model, idx: torch.Tensor):
    """Same math as GPT.forward, but returns the residual stream after every layer and the attention
    weights (B, H, T, T) of every layer."""
    T = idx.size(1)
    cos, sin = model.rope_cos[:T], model.rope_sin[:T]
    x = model.embed(idx) if hasattr(model, "embed") else model.wte(idx)
    resid, attns = [x], []
    mid = None
    mask = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    order = list(getattr(model, "order", range(len(model.blocks))))  # depth recurrence repeats some blocks
    for j, i in enumerate(order):
        blk = model.blocks[i]
        a = blk.attn
        sc = getattr(blk, "scale", 1.0)
        h = blk.ln1(x) * sc
        B, _, C = h.shape
        q, k, v = a.qkv(h).split(C, dim=2)
        q, k, v = (t.view(B, T, a.n_head, C // a.n_head).transpose(1, 2) for t in (q, k, v))
        if getattr(a, "qk_norm", False):
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
            if getattr(a, "q_gain", None) is not None:
                q = q * a.q_gain
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        w = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        w = w.masked_fill(~mask, float("-inf")).softmax(-1)
        y = (w @ v).transpose(1, 2).contiguous().view(B, T, C)
        if getattr(blk, "parallel", False):
            x = x + a.proj(y) + blk.mlp(blk.ln2(x) * sc)
        else:
            x = x + a.proj(y)
            x = x + blk.mlp(blk.ln2(x) * sc)
        if getattr(model, "backout_lambda", None) is not None and j == len(order) // 2 - 1:
            mid = x
        resid.append(x)
        attns.append(w)
    if mid is not None:
        x = x - model.backout_lambda * mid
        resid[-1] = x
    logits = model.head(x) if hasattr(model, "head") else model.lm_head(model.ln_f(x))
    return logits, resid, attns


def logit_lens(model, resid: list[torch.Tensor], pos: int, token: int) -> list[int]:
    """Rank of `token` (0 = top choice) when each layer's residual is read out directly."""
    ranks = []
    for r in resid[1:]:
        logits = model.head(r[0, pos]) if hasattr(model, "head") else model.lm_head(model.ln_f(r[0, pos]))
        ranks.append(int((logits > logits[token]).sum().item()))
    return ranks


# ---------------------------------------------------------------- token categories

SPECIALS = set(P.SPECIAL_TOKENS)


def kind(piece: str) -> str:
    if piece in SPECIALS:
        return "special"
    s = piece.strip()
    if not s:
        return "newline" if "\n" in piece else "space"
    if s.isdigit():
        return "digit"
    if re.fullmatch(r"[A-Za-z]+", s):
        return "word"
    if re.fullmatch(r"[\w]+", s):
        return "identifier"  # has _ or digits mixed with letters
    if re.fullmatch(r"[^\w\s]+", s):
        return "punct"
    return "mixed"


def roles(pieces: list[str], start: str = "code") -> list[str]:
    """Which part of a conversation/document each token is in, from the control tokens before it.
    `start` labels tokens before the first control token (a chat window can begin mid-turn)."""
    role, out = start, []
    for p in pieces:
        out.append(role)
        if p == P.USER:
            role = "user"
        elif p == P.ASSISTANT:
            role = "assistant"
        elif p == P.THINK:
            role = "thinking"
        elif p == P.END_THINK:
            role = "assistant"
        elif p == P.TOOL_CALL:
            role = "tool_call"
        elif p == P.END_TOOL_CALL:
            role = "assistant"
        elif p == P.TOOL:
            role = "tool"
        elif p in (P.FILE, P.COMMIT):
            role = "code"
    return out


# ---------------------------------------------------------------- 1. real text


@torch.no_grad()
def real_text(model, tok, data: str, windows: int, device: str) -> dict:
    T = model.cfg.block_size
    rows = []  # (loss, kind, role, stream)
    for stream in ("chat", "code"):
        path = os.path.join(data, f"val_{stream}.bin")
        if not os.path.exists(path):
            continue
        ids = np.fromfile(path, dtype=np.uint16)
        rng = random.Random(1)
        for _ in range(windows):
            a = rng.randrange(0, len(ids) - T - 1)
            x = torch.from_numpy(ids[a : a + T].astype(np.int64))[None].to(device)
            y = torch.from_numpy(ids[a + 1 : a + 1 + T].astype(np.int64))[None].to(device)
            logits, _ = model(x, y)
            loss = F.cross_entropy(logits[0], y[0], reduction="none").tolist()
            pieces = [tok.decode([i], skip_special_tokens=False) for i in ids[a : a + T + 1].tolist()]
            rl = roles(pieces, "code" if stream == "code" else "mid-turn (unknown)")
            for t in range(T // 2, T):  # tokens with at least T/2 of context
                rows.append((loss[t], kind(pieces[t + 1]), rl[t + 1], stream))
    total = sum(r[0] for r in rows)

    def group(key):
        g = defaultdict(list)
        for r in rows:
            g[key(r)].append(r[0])
        return sorted(((k, len(v), sum(v) / len(v), sum(v) / total) for k, v in g.items()), key=lambda r: -r[3])

    return {"by_kind": group(lambda r: r[1]), "by_role": group(lambda r: f"{r[3]}/{r[2]}"), "n": len(rows)}


# ---------------------------------------------------------------- 2. samples + detectors

IDENT = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z]\w+|[A-Za-z_]\w*(?=\())")


def known_words(tok, data: str, max_tokens: int = 4_000_000) -> Counter:
    c: Counter = Counter()
    for stream in ("chat", "code"):
        path = os.path.join(data, f"train_{stream}.bin")
        if os.path.exists(path):
            ids = np.fromfile(path, dtype=np.uint16)[:max_tokens]
            c.update(re.findall(r"\w+", tok.decode(ids.tolist())))
    return c


def detect(text: str, known: Counter) -> list[tuple[str, int, int, str]]:
    """(kind, start char, end char, matched text)"""
    errs = []
    for m in re.finditer(r"\b(\w{3,})(?:[_.]|\s+)\1\b", text):
        errs.append(("stutter", m.start(), m.end(), m.group(0)))
    for m in IDENT.finditer(text):
        name = m.group(0)
        if known[name] == 0:
            errs.append(("invented", m.start(), m.end(), name))
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    seen = set()
    for l in lines:
        if lines.count(l) >= 3 and l not in seen:
            seen.add(l)
            i = text.find(l, text.find(l) + 1)
            errs.append(("loop", i, i + len(l), l[:60]))
    return errs


@torch.no_grad()
def sample_with_stats(model, tok, prompt_ids: list[int], cfg: SP.SamplerConfig, max_new: int, stops: set, device):
    """Generate, recording each step's probability of the chosen token (from the model's own, untempered
    distribution), its rank and the distribution's entropy."""
    ctx = list(prompt_ids)
    steps = []
    for _ in range(max_new):
        x = torch.tensor([ctx[-model.cfg.block_size :]], device=device)
        logits, _ = model(x)
        raw = logits[0, -1].float()
        t = SP.sample(raw, ctx, cfg)
        p = raw.softmax(-1)
        steps.append({"id": t, "p": p[t].item(), "rank": int((p > p[t]).sum().item()),
                      "entropy": float(-(p * p.clamp_min(1e-12).log()).sum().item())})
        ctx.append(t)
        if t in stops:
            break
    return ctx, steps


def char_to_token(pieces: list[str]) -> list[int]:
    out = []
    for i, p in enumerate(pieces):
        out += [i] * len(p)
    return out


def analyze_sample(model, tok, prompt_ids, ctx, steps, known, device):
    gen = ctx[len(prompt_ids) :]
    pieces = [tok.decode([t], skip_special_tokens=False) for t in gen]
    text = "".join(pieces)
    c2t = char_to_token(pieces)
    found = []
    window = ctx[-model.cfg.block_size :]
    offset = len(ctx) - len(window)  # position of window[0] in ctx
    _, resid, attns = trace(model, torch.tensor([window], device=device))
    for kind_, a, b, what in detect(text, known):
        if not c2t or a >= len(c2t):
            continue
        t0, t1 = c2t[a], c2t[min(b, len(c2t)) - 1]
        lo = max(0, t0 - 6)
        branch = next((i for i in range(lo, t1 + 1) if steps[i]["p"] < 0.15), None)
        focus = branch if branch is not None else t1
        pos = len(prompt_ids) + focus - offset - 1  # residual position that predicted gen[focus]
        info = {"kind": kind_, "text": what, "span": (t0, t1), "branch": focus,
                "cause": "sampling" if branch is not None else "model",
                "p": steps[focus]["p"], "rank": steps[focus]["rank"], "entropy": steps[focus]["entropy"]}
        if 0 <= pos < len(window):
            info["lens"] = logit_lens(model, resid, pos, gen[focus])
            att = torch.stack([w[0, :, pos] for w in attns[-2:]]).mean((0, 1))  # last 2 layers, all heads
            src = int(att[: pos + 1].argmax().item())
            info["attends"] = (tok.decode([window[src]], skip_special_tokens=False), float(att[src].item()),
                               pos - src)
        found.append(info)
    return text, pieces, found


# ---------------------------------------------------------------- 4. oracle


def overlap(a: str, b: str) -> float:
    """Word-bag F1 between a sample and the real reply."""
    wa, wb = Counter(re.findall(r"\w+", a.lower())), Counter(re.findall(r"\w+", b.lower()))
    common = sum((wa & wb).values())
    if not common:
        return 0.0
    p, r = common / sum(wa.values()), common / sum(wb.values())
    return 2 * p * r / (p + r)


# ---------------------------------------------------------------- report


def heat(pieces: list[str], losses: list[float], tips: list[str]) -> str:
    out = []
    for p, l, tip in zip(pieces, losses, tips):
        a = min(1.0, l / 8.0)
        out.append(f'<span style="background:rgba(220,60,40,{a:.2f})" title="{html.escape(tip)}">'
                   f"{html.escape(p).replace(chr(10), '↵<br>')}</span>")
    return "".join(out)


@torch.no_grad()
def real_heatmaps(model, tok, pairs, device, n: int) -> list[str]:
    out = []
    for user, reply in pairs[:n]:
        ids = tok.encode(f"{P.USER}\n{user}{P.END}\n{P.ASSISTANT}\n{reply}{P.END}").ids[: model.cfg.block_size + 1]
        x = torch.tensor([ids[:-1]], device=device)
        y = torch.tensor([ids[1:]], device=device)
        logits, _ = model(x, y)
        loss = F.cross_entropy(logits[0], y[0], reduction="none").tolist()
        top = logits[0].topk(3, -1).indices.tolist()
        pieces = [tok.decode([i], skip_special_tokens=False) for i in ids[1:]]
        tips = [f"loss {l:.2f} | model expected: " + " / ".join(repr(tok.decode([j])) for j in tp)
                for l, tp in zip(loss, top)]
        out.append(heat(pieces, loss, tips))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--windows", type=int, default=150, help="real-text windows per stream")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--oracle", type=int, default=6, help="samples per prompt for the oracle comparison (0 = skip)")
    ap.add_argument("--oracle-prompts", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--sampler", default="dry", choices=("topk", "minp", "reppen", "dry"))
    ap.add_argument("--report", default="diagnose_report.html")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    stops = {tok.token_to_id(P.END), tok.token_to_id(P.EOT)}

    # the instrumented forward must match the real one
    x = torch.randint(0, model.cfg.vocab_size, (1, 32), device=device)
    ref, _ = model(x, x)
    got, _, _ = trace(model, x)
    assert torch.allclose(ref, got, atol=1e-3), "trace() drifted from GPT.forward"

    print(f"{args.out}: iter {ckpt.get('iter')}")
    real = real_text(model, tok, args.data, args.windows, device)
    print(f"\n1. real text: {real['n']:,} scored tokens. Loss by token kind (share of all loss):")
    for k, n, mean, share in real["by_kind"]:
        print(f"   {k:11s} {n:7,} tokens  mean {mean:5.2f}  share {share:5.1%}")
    print("   by stream/role:")
    for k, n, mean, share in real["by_role"][:10]:
        print(f"   {k:18s} {n:7,} tokens  mean {mean:5.2f}  share {share:5.1%}")

    known = known_words(tok, args.data)
    pairs = held_out_turns(tok, args.data, max(args.samples, args.oracle_prompts))
    cfg = SP.SamplerConfig.preset(args.sampler, breakers=stops)

    print(f"\n2-3. {args.samples} samples ({args.sampler} sampler), error detectors + branch points:")
    sample_html, all_errs = [], []
    for user, _ in pairs[: args.samples]:
        prompt = tok.encode(f"{P.USER}\n{user}{P.END}\n{P.ASSISTANT}\n").ids[-(model.cfg.block_size // 2) :]
        ctx, steps = sample_with_stats(model, tok, prompt, cfg, args.max_new, stops, device)
        text, pieces, errs = analyze_sample(model, tok, prompt, ctx, steps, known, device)
        all_errs += errs
        marks = set()
        for e in errs:
            marks.update(range(e["span"][0], e["span"][1] + 1))
        branch = {e["branch"] for e in errs}
        spans = []
        for i, (p, st) in enumerate(zip(pieces, steps)):
            style = "background:#f6c" if i in branch else ("background:#fd8" if i in marks else "")
            tip = f"p={st['p']:.3f} rank={st['rank']} entropy={st['entropy']:.2f}"
            spans.append(f'<span style="{style}" title="{tip}">{html.escape(p).replace(chr(10), "↵<br>")}</span>')
        rows = "".join(
            f"<li><b>{e['kind']}</b> <code>{html.escape(e['text'])}</code>: {e['cause']} error at token "
            f"{e['branch']} (p={e['p']:.3f}, rank {e['rank']}, entropy {e['entropy']:.2f})"
            + (f"; logit-lens rank by layer {e['lens']}" if "lens" in e else "")
            + (f"; last layers attend to <code>{html.escape(repr(e['attends'][0]))}</code> "
               f"{e['attends'][2]} tokens back ({e['attends'][1]:.0%})" if "attends" in e else "")
            + "</li>" for e in errs)
        sample_html.append(f"<div class=s><p class=u>{html.escape(user[:300])}</p><p>{''.join(spans)}</p>"
                           f"<ul>{rows}</ul></div>")
        for e in errs:
            print(f"   {e['kind']:9s} {e['text'][:40]!r:44s} {e['cause']:8s} p={e['p']:.3f} lens={e.get('lens')} "
                  f"attends={e.get('attends', ('', 0, 0))[0]!r} {e.get('attends', ('', 0, 0))[2]} back")
    by = Counter((e["kind"], e["cause"]) for e in all_errs)
    print(f"   totals: {dict(by)}  ({len(all_errs) / max(1, args.samples):.1f} errors/sample)")

    oracle_rows = []
    if args.oracle:
        print(f"\n4. oracle: {args.oracle} samples x {args.oracle_prompts} prompts, overlap with the real reply (F1)")
        picks = defaultdict(list)
        for user, reply in pairs[: args.oracle_prompts]:
            prompt = tok.encode(f"{P.USER}\n{user}{P.END}\n{P.ASSISTANT}\n").ids[-(model.cfg.block_size // 2) :]
            cands = []
            for _ in range(args.oracle):
                ctx, steps = sample_with_stats(model, tok, prompt, cfg, args.max_new, stops, device)
                text = tok.decode([t for t in ctx[len(prompt) :] if t not in stops])
                cands.append({"f1": overlap(text, reply),
                              "self": sum(math.log(max(s["p"], 1e-12)) for s in steps) / max(1, len(steps)),
                              "errors": len(detect(text, known))})
            picks["random"].append(sum(c["f1"] for c in cands) / len(cands))
            picks["model's own log-prob"].append(max(cands, key=lambda c: c["self"])["f1"])
            picks["fewest errors"].append(min(cands, key=lambda c: (c["errors"], -c["self"]))["f1"])
            picks["oracle (best F1)"].append(max(c["f1"] for c in cands))
        for k, v in picks.items():
            print(f"   {k:22s} F1 {sum(v) / len(v):.3f}")
            oracle_rows.append(f"<tr><td>{k}</td><td>{sum(v) / len(v):.3f}</td></tr>")

    table = lambda rows: "".join(f"<tr><td>{k}</td><td>{n:,}</td><td>{m:.2f}</td><td>{s:.1%}</td></tr>"
                                 for k, n, m, s in rows)
    heatmaps = real_heatmaps(model, tok, pairs, device, 4)
    doc = f"""<!doctype html><meta charset=utf-8><title>Model diagnosis</title>
<style>body{{font:14px/1.5 system-ui;max-width:1100px;margin:24px auto;padding:0 16px}}
.s,.h{{border:1px solid #ccc;border-radius:6px;padding:8px 12px;margin:12px 0;white-space:normal;font-family:ui-monospace,monospace;font-size:12px}}
.u{{color:#555;font-family:system-ui}} table{{border-collapse:collapse}} td,th{{padding:2px 10px;border-bottom:1px solid #ddd}}</style>
<h1>Model diagnosis: {html.escape(args.out)} (iter {ckpt.get('iter')})</h1>
<h2>1. Real text: loss by token kind</h2><table><tr><th>kind</th><th>tokens</th><th>mean loss</th><th>share of loss</th></tr>{table(real['by_kind'])}</table>
<h3>by stream / role</h3><table><tr><th>where</th><th>tokens</th><th>mean loss</th><th>share</th></tr>{table(real['by_role'])}</table>
<h2>Real replies, teacher-forced</h2><p>Red = high loss (hover: what the model expected).</p>{''.join(f'<div class=h>{h}</div>' for h in heatmaps)}
<h2>2-3. Samples</h2><p>Yellow = detected error span, pink = branch point (hover any token for p / rank / entropy).</p>{''.join(sample_html)}
<h2>4. Oracle</h2><table><tr><th>pick</th><th>F1 vs real reply</th></tr>{''.join(oracle_rows)}</table>"""
    with open(args.report, "w") as f:
        f.write(doc)
    print(f"\nwrote {args.report}")


if __name__ == "__main__":
    main()
