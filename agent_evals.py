"""Small-model stand-ins for SWE-bench and Terminal-Bench, on held-out data (the val split).

    uv run python agent_evals.py --out out-v3 --data data-v3

Real SWE-bench / Terminal-Bench run an agent in Docker over many turns; models under a few billion
parameters score ~0, so they can't show progress at this scale. These measure the same two skills in a
way a 14M model can move on:

  swe   "commit -> diff": given a held-out commit's message, which of 4 diffs from the same repo is the
        real one? Scored by the model's mean log-prob of each diff given the message (chance 25%).
        Also bits/char of the real diff given the message.
  term  "next tool call": at a tool call in a held-out conversation, which of 4 calls (the real one and
        3 from elsewhere) does the model prefer after the preceding context (chance 25%), and does
        greedy decoding produce the right tool name (Bash, exec_command, Read, ...)?

Needs data built with --tools and --history (tokenizer v2 special tokens).
"""

from __future__ import annotations

import argparse
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

import prepare as P
from chat import load
from train import pick_device


def docs_of(data: str, stream: str, eot: int) -> list[np.ndarray]:
    ids = np.fromfile(os.path.join(data, f"val_{stream}.bin"), dtype=np.uint16).astype(np.int64)
    cuts = np.flatnonzero(ids == eot) + 1
    return [d for d in np.split(ids, cuts) if len(d) > 1]


@torch.no_grad()
def cont_logprob(model, prompt: list[int], cont: list[int], device) -> tuple[float, int]:
    """Sum of log p(cont | prompt) and number of scored tokens (prompt is left-truncated to fit)."""
    T = model.cfg.block_size
    cont = cont[: T // 2]
    prompt = prompt[-(T - len(cont)) :]
    x = torch.tensor([prompt + cont[:-1]], device=device)
    y = torch.tensor([prompt[1:] + cont], device=device)
    logits, _ = model(x, y)
    lp = F.log_softmax(logits[0, len(prompt) - 1 :].float(), -1)
    return lp.gather(-1, torch.tensor(cont, device=device)[:, None]).sum().item(), len(cont)


def choose(model, prompt, true_cont, distractors, device) -> bool:
    scores = []
    for c in [true_cont] + distractors:
        s, n = cont_logprob(model, prompt, c, device)
        scores.append(s / max(1, n))  # length-normalized
    return int(np.argmax(scores)) == 0


def swe(model, tok, data, n, device, rng) -> dict:
    sp = {t: tok.token_to_id(t) for t in (P.EOT, P.COMMIT, P.FILE)}
    items = []
    for d in docs_of(data, "history", sp[P.EOT]):
        d = d.tolist()
        if d[0] != sp[P.COMMIT] or sp[P.FILE] not in d:
            continue
        f = d.index(sp[P.FILE])
        repo = tok.decode(d[1:f]).split("\n", 1)[0]
        diff = d[f + 1 : -1]
        if len(diff) >= 24:
            items.append((repo, d[: f + 1], diff))
    by_repo: dict[str, list] = {}
    for it in items:
        by_repo.setdefault(it[0], []).append(it)
    pool = [it for it in items if len(by_repo[it[0]]) >= 4]
    rng.shuffle(pool)
    hits, nll, chars = 0, 0.0, 0
    for repo, prompt, diff in pool[:n]:
        others = rng.sample([x[2] for x in by_repo[repo] if x[2] is not diff], 3)
        hits += choose(model, prompt, diff, others, device)
        s, k = cont_logprob(model, prompt, diff, device)
        nll -= s
        chars += len(tok.decode(diff[:k]))
    m = min(n, len(pool))
    return {"items": m, "accuracy": hits / max(1, m), "diff_bits_per_char": nll / math.log(2) / max(1, chars)}


def term(model, tok, data, n, device, rng) -> dict:
    sp = {t: tok.token_to_id(t) for t in (P.EOT, P.TOOL_CALL, P.END_TOOL_CALL)}
    calls = []  # (context ids, call ids)
    for d in docs_of(data, "chat", sp[P.EOT]):
        d = d.tolist()
        for i, t in enumerate(d):
            if t == sp[P.TOOL_CALL] and i >= 64:
                try:
                    j = d.index(sp[P.END_TOOL_CALL], i)
                except ValueError:
                    continue
                calls.append((d[max(0, i - 200) : i + 1], d[i + 1 : j + 1]))
    rng.shuffle(calls)
    hits = name_hits = 0
    m = min(n, len(calls))
    from collections import Counter
    names = Counter(tok.decode(c).split("\n", 1)[0].strip() for _, c in calls[:m])
    nl = tok.encode("\n").ids[0]
    for ctx, call in calls[:m]:
        others = [c for _, c in rng.sample(calls, 4) if c is not call][:3]
        hits += choose(model, ctx, call[:48], [o[:48] for o in others], device)
        # greedy tool name: decode until newline or end of call
        out, x = [], list(ctx)
        for _ in range(8):
            logits, _ = model(torch.tensor([x[-model.cfg.block_size :]], device=device))
            t = int(logits[0, -1].argmax())
            if t in (nl, sp[P.END_TOOL_CALL]):
                break
            out.append(t)
            x.append(t)
        true_name = tok.decode(call).split("\n", 1)[0].strip()
        name_hits += tok.decode(out).strip() == true_name
    top, top_n = names.most_common(1)[0] if names else ("", 0)
    return {"items": m, "accuracy": hits / max(1, m), "tool_name_exact": name_hits / max(1, m),
            "majority": top_n / max(1, m), "majority_name": top}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out-v3")
    ap.add_argument("--data", default="data-v3")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=300, help="items per eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    if tok.token_to_id(P.TOOL_CALL) is None:
        raise SystemExit("this checkpoint's tokenizer has no tool/commit tokens (needs tokenizer v2 data)")
    print(f"{args.out}: iter {ckpt.get('iter')}")
    r = swe(model, tok, args.data, args.n, device, random.Random(args.seed))
    print(f"swe  (commit -> diff, 4-way):   accuracy {r['accuracy']:.1%} (chance 25%) on {r['items']} held-out commits; "
          f"diff {r['diff_bits_per_char']:.3f} bits/char given the message")
    r = term(model, tok, args.data, args.n, device, random.Random(args.seed))
    print(f"term (next tool call, 4-way):   accuracy {r['accuracy']:.1%} (chance 25%) on {r['items']} held-out calls; "
          f"tool name exact {r['tool_name_exact']:.1%} (always-'{r['majority_name']}' baseline {r['majority']:.1%})")


if __name__ == "__main__":
    main()
