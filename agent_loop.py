"""Let a checkpoint act: execute its tool calls (read-only, allowlisted) against a real repo and feed results back.

    uv run python agent_loop.py --out out-v3-remote --data data-v3 --task "fix the grab release bug in the hand controller"
    uv run python agent_loop.py --out out-v3-remote --data data-v3 --eval 40        # grounding metrics on held-out requests

Safety: only read-only commands run (ls, rg, grep, sed -n, cat, head, tail, wc, find without -exec/-delete, and
git log/show/diff/status), each with a timeout, in --repo. Anything else (writes, redirection, $(...), python, etc.) is
refused and the refusal is fed back as the tool result. Workdirs the model invents are mapped to --repo.

Grounding metrics (--eval): of all tool calls the model makes on held-out user requests, the share that
  parse      have a command we can extract
  allowed    pass the read-only allowlist
  ran        exit 0
  real_path  mention at least one path that exists in the repo
"""

from __future__ import annotations

import argparse
import os
import random
import re
import shlex
import subprocess

import numpy as np
import torch

import prepare as P
import sampling as SP
from chat import load, pretty
from train import pick_device

ALLOWED = {"ls", "rg", "grep", "cat", "head", "tail", "wc", "find", "sed", "git", "pwd", "echo", "nl", "sort", "uniq", "cut"}
GIT_OK = {"log", "show", "diff", "status", "ls-files", "grep", "blame"}
FORBIDDEN = re.compile(r"[<>]|\$\(|`|\b(rm|mv|cp|tee|python3?|uv|node|bash|sh|zsh|curl|wget|chmod|kill|open)\b")


def extract_command(call: str) -> str | None:
    """Our rendered tool call -> shell command. Handles Claude Code `Bash` and Codex `exec_command` / `exec`."""
    m = re.search(r"^(?:command|cmd):\s*\n?(.*?)(?:\n[a-z_]+:\s|\Z)", call, re.S | re.M)
    if m:
        return m.group(1).strip()
    m = re.search(r'"cmd"\s*:\s*"((?:[^"\\]|\\.)*)"', call)  # tools.exec_command({"cmd": "..."})
    if m:
        return bytes(m.group(1), "utf-8").decode("unicode_escape")
    return None


def allowed(cmd: str) -> tuple[bool, str]:
    cmd = re.sub(r"\s2>(&1|/dev/null)", "", cmd)  # stderr redirection is harmless
    if FORBIDDEN.search(cmd):
        return False, "refused: only read-only commands are allowed (no redirection, substitution, interpreters, writes)"
    for seg in re.split(r"\|\||&&|;|\|", cmd):
        seg = seg.strip()
        if not seg or seg.startswith(("cd ", "echo ")) or seg == "cd":
            continue
        try:
            words = shlex.split(seg)
        except ValueError:
            return False, "refused: could not parse the command"
        if not words or words[0] not in ALLOWED:
            return False, f"refused: `{words[0] if words else seg}` is not on the read-only allowlist"
        if words[0] == "sed" and "-i" in words:
            return False, "refused: sed -i writes files"
        if words[0] == "find" and any(w in ("-exec", "-delete", "-execdir") for w in words):
            return False, "refused: find -exec/-delete"
        if words[0] == "git" and (len(words) < 2 or words[1] not in GIT_OK):
            return False, "refused: only read-only git subcommands"
    return True, ""


def run_tool(call: str, repo: str, max_chars: int) -> dict:
    cmd = extract_command(call)
    rec = {"call": call, "cmd": cmd, "parse": cmd is not None, "allowed": False, "ran": False, "real_path": False}
    if cmd is None:
        rec["output"] = "error: no command found in the tool call"
        return rec
    cmd = re.sub(r"(?:/Users/\w+/(?:Documents|projects)/example-project(?: 2)?)", repo, cmd)
    cmd = re.sub(r"^cd\s+\S+\s*(&&|;)\s*", "", cmd)
    ok, why = allowed(cmd)
    rec["allowed"] = ok
    if not ok:
        rec["output"] = why
        return rec
    paths = [w for w in re.findall(r"[\w./-]+\.(?:gd|tscn|tres|py|md|cs|cpp|h|json|toml|rs|lean)\b", cmd)]
    rec["real_path"] = any(os.path.exists(os.path.join(repo, p)) or os.path.exists(p) for p in paths)
    try:
        r = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True, text=True, timeout=5)
        rec["ran"] = r.returncode == 0
        out = (r.stdout + r.stderr).strip()
    except subprocess.TimeoutExpired:
        out = "error: timed out"
    rec["output"] = out[:max_chars] + (f"\n[... {len(out) - max_chars} chars]" if len(out) > max_chars else "")
    return rec


def act(model, tok, task: str, repo: str, steps: int, max_tool_chars: int, cfg, verbose: bool,
        constraint=None, registry=None) -> list[dict]:
    sp = {t: tok.token_to_id(t) for t in (P.END, P.EOT, P.END_TOOL_CALL)}
    text = f"{P.USER}\n{task}{P.END}\n{P.ASSISTANT}\n"
    head = tok.encode(text).ids  # the task: always kept in the window (the context is only block_size tokens)
    calls = []
    for _ in range(steps):
        ids = tok.encode(text).ids
        room = model.cfg.block_size - 1 - min(len(head), model.cfg.block_size // 2)
        if len(ids) > model.cfg.block_size - 1:
            ids = head[: model.cfg.block_size // 2] + ids[len(head):][-room:]
        out = []
        for t in SP.generate_constrained(model, ids, 200, cfg, {sp[P.END], sp[P.EOT], sp[P.END_TOOL_CALL]}, constraint):
            out.append(t)
            if t in (sp[P.END], sp[P.EOT], sp[P.END_TOOL_CALL]):
                break
        piece = tok.decode(out, skip_special_tokens=False)
        text += piece
        if verbose:
            print(pretty(piece), end="", flush=True)
        if not out or out[-1] != sp[P.END_TOOL_CALL]:
            break  # the model answered instead of calling a tool
        call = piece.split(P.TOOL_CALL)[-1].replace(P.END_TOOL_CALL, "")
        if registry is not None:  # validate BEFORE running (pre-execution checks)
            import tool_validator as V

            issues = V.validate(call, registry, repo)
            call_ids = tok.encode(call).ids
            conf = V.confidence(model, tok, tok.encode(text[: len(text) - len(piece)]).ids, call_ids)
        rec = run_tool(call, repo, max_tool_chars)
        if registry is not None:
            rec["issues"], rec["confidence"] = issues, conf
        calls.append(rec)
        if verbose:
            print(f"\n\033[33m[result{' REFUSED' if not rec['allowed'] else ''}]\n{rec['output'][:400]}\033[0m\n")
        text += f"{P.END}\n{P.TOOL}\n{rec['output']}{P.END}\n{P.ASSISTANT}\n"
    return calls


def held_out_requests(tok, data: str, n: int, seed: int) -> list[str]:
    ids = np.fromfile(os.path.join(data, "val_chat.bin"), dtype=np.uint16)
    text = tok.decode(ids[:3_000_000].tolist(), skip_special_tokens=False)
    reqs = re.findall(re.escape(P.USER) + r"\n(.{15,300}?)" + re.escape(P.END) + r"\n" + re.escape(P.ASSISTANT)
                      + r"\n(?:[^<]|<(?!\|end\|>))*?" + re.escape(P.TOOL_CALL), text, re.S)
    return random.Random(seed).sample(reqs, min(n, len(reqs)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="out-v3-remote")
    ap.add_argument("--data", default="data-v3")
    ap.add_argument("--repo", default=os.path.expanduser("~/projects/example-project"))
    ap.add_argument("--task")
    ap.add_argument("--eval", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-tool-chars", type=int, default=120, help="the model's context is short: clip tool output hard")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--constrain", action="store_true", help="constrained decoding of tool calls (registry grammar)")
    ap.add_argument("--validate", action="store_true", help="run tool_validator on every call (L1-L5)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    model, tok, ckpt = load(args.out, args.data, pick_device(None))
    cfg = SP.SamplerConfig.preset("dry", breakers={tok.token_to_id(P.END), tok.token_to_id(P.EOT)})
    cfg.temperature = 0.7
    print(f"{args.out}: iter {ckpt.get('iter')}, context {model.cfg.block_size} tokens, repo {args.repo}, "
          f"constrained={args.constrain}\n")
    import json

    registry = json.load(open(os.path.join(args.data, "tool_registry.json"))) if (args.constrain or args.validate) else None
    constraint = SP.ToolCallConstraint(tok, registry) if args.constrain else None
    reg_for_validation = registry if args.validate else None
    if args.task:
        act(model, tok, args.task, args.repo, args.steps, args.max_tool_chars, cfg, verbose=True,
            constraint=constraint, registry=reg_for_validation)
        return
    tasks = held_out_requests(tok, args.data, args.eval, args.seed)
    allc = []
    for i, t in enumerate(tasks):
        calls = act(model, tok, t, args.repo, args.steps, args.max_tool_chars, cfg, verbose=False,
                    constraint=constraint, registry=reg_for_validation)
        allc += calls
        print(f"[{i + 1}/{len(tasks)}] {len(calls)} calls  {t[:70]!r}", flush=True)
    n = max(1, len(allc))
    print(f"\n{len(allc)} tool calls over {len(tasks)} held-out requests ({len(allc) / max(1, len(tasks)):.1f}/request)")
    for k in ("parse", "allowed", "ran", "real_path"):
        print(f"  {k:10s} {sum(c[k] for c in allc) / n:6.1%}")
    cmds = [c["cmd"].split()[0] for c in allc if c["cmd"]]
    from collections import Counter

    print("  commands:", Counter(cmds).most_common(8))
    print("  examples that ran:", [c["cmd"][:90] for c in allc if c["ran"]][:5])
    if args.validate and allc:
        from collections import Counter as C2

        valid = [c for c in allc if not c["issues"]]
        print(f"\n  validator: {len(valid) / n:.1%} of calls pass every layer")
        layers = C2(l for c in allc for l in {i[0] for i in c["issues"]})
        for l in ("L1", "L2", "L3", "L4"):
            print(f"    {l} flagged {layers[l] / n:6.1%}")
        inv = [c for c in allc if c["issues"]]
        mean = lambda xs: sum(xs) / max(1, len(xs))
        print(f"    L5 confidence (mean log-prob of call tokens): valid {mean([c['confidence'][0] for c in valid]):.2f}"
              f"  vs flagged {mean([c['confidence'][0] for c in inv]):.2f}")
        print("    flagged examples:", [i[1][:70] for c in inv[:6] for i in c["issues"][:1]])


if __name__ == "__main__":
    main()
