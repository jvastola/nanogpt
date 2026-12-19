"""Detect invalid tool calls before running them: layered checks, cheapest first.

    uv run python tool_validator.py build --data data-v3             # learn the tool registry from training data
    uv run python tool_validator.py check "exec_command\ncmd: sed -n 1,40p src/x.gd"   # validate one call

Layers (2026 state of the art, adapted to our rendered format `Name\\nkey: value...`):
  L1 syntax     the call parses: tool-name line, `key: value` lines                    (BFCL-style AST check)
  L2 registry   closed world: tool name and argument keys were seen in training; required keys present
                ("Closed-World Resolution Against Tool Hallucination", 2026)
  L3 shell      the command parses as bash (`bash -n`, no execution) and every program in it exists
  L4 state      preconditions hold in the repo *before* running: referenced files exist; an apply_patch's
                files exist and its context/removed lines are really in them (StateMirror, 2026: pre-execution
                precondition checks, 0.94 precision; feeding the reason back let agents fix >95% of flagged calls)
  L5 confidence the model's own mean / min token log-prob over the call (internal-signal detectors, 2026)
Constrained decoding (sampling.ToolCallConstraint) prevents L1/L2 errors while generating; L3-L5 still need checks.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "posttrain"))

NAME = re.compile(r"^[A-Za-z_][\w.-]{0,63}$")
KEY = re.compile(r"^([A-Za-z_][\w-]*):(?: (.*))?$")
BUILTINS = {"cd", "echo", "export", "set", "test", "[", "true", "false", "printf", "pwd", "source", ".", "exit",
            "read", "wait", "trap", "for", "while", "if", "then", "do", "done", "fi", "else", "elif", "case", "esac"}
# real programs that may not be on this Mac's PATH but exist on the machines the sessions ran on
ELSEWHERE = {"godot", "adb", "lake", "lean", "elan", "cargo", "rustc", "npm", "npx", "node", "uv", "docker",
             "docker-compose", "xcodebuild", "swift", "gradle", "java", "blender", "ffmpeg", "nakama", "livekit-server"}
PATH_RE = re.compile(r"(?<![\w$])((?:\.{0,2}/)?(?:[\w.-]+/)*[\w.-]+\.(?:gd|tscn|tres|py|md|cs|cpp|h|hpp|json|toml|rs|lean|ts|js|txt|yml|yaml|sh|gdshader))\b")


def split_call(text: str) -> tuple[str, dict[str, str]]:
    from build_sft import parse_call

    f = parse_call(text)["function"]
    return f["name"], f["arguments"]


def build_registry(tok, data: str, max_tokens: int) -> dict:
    from prepare import END_TOOL_CALL, TOOL_CALL

    ids = np.fromfile(os.path.join(data, "train_chat.bin"), dtype=np.uint16)[:max_tokens]
    text = tok.decode(ids.tolist(), skip_special_tokens=False)
    calls = re.findall(re.escape(TOOL_CALL) + r"(.*?)" + re.escape(END_TOOL_CALL), text, re.S)
    tools: dict[str, dict] = {}
    exes: Counter = Counter()
    for c in calls:
        name, args = split_call(c)
        t = tools.setdefault(name, {"count": 0, "keys": Counter()})
        t["count"] += 1
        t["keys"].update(args.keys())
        cmd = args.get("cmd") or args.get("command")
        if cmd:
            exes.update(programs(cmd))
    # programs: real executables (on PATH here) or very frequent words that look like commands; drops heredoc noise
    reg = {"tools": {}, "executables": [e for e, n in exes.most_common()
                                         if re.fullmatch(r"[a-z][\w.+-]*", e) and (shutil.which(e) or e in ELSEWHERE)
                                         and e not in BUILTINS]}
    for name, t in tools.items():
        if t["count"] < 3:
            continue  # one-off names are as likely corrupt as real
        # keys seen in >= 1% of this tool's calls (drops commit-message lines parsed as `Key: value`)
        reg["tools"][name] = {"count": t["count"], "keys": [k for k, n in t["keys"].items() if n >= max(2, 0.01 * t["count"])],
                              "required": [k for k, n in t["keys"].items() if n >= 0.95 * t["count"]]}
    print(f"registry: {len(calls):,} calls -> {len(reg['tools'])} tools, {len(reg['executables'])} programs")
    return reg


def programs(cmd: str) -> list[str]:
    """First word of each simple command in a pipeline/list (best effort, no execution)."""
    out = []
    for seg in re.split(r"\|\||&&|;|\||\n", cmd):
        words = seg.strip().split()
        while words and ("=" in words[0] and not words[0].startswith("=")):  # VAR=x cmd
            words = words[1:]
        if words:
            out.append(os.path.basename(words[0].strip("'\"()")))
    return [p for p in out if p and not p.startswith(("-", "#", "<<", "*"))]


def validate(text: str, reg: dict, repo: str) -> list[tuple[str, str]]:
    """[(layer, problem)]; empty means the call passed every check."""
    issues = []
    lines = text.strip("\n").split("\n")
    name = lines[0].strip() if lines else ""
    if not NAME.match(name):
        return [("L1", f"tool name line is not a name: {name[:40]!r}")]
    _, args = split_call(text)
    tool = reg["tools"].get(name)
    if tool is None:
        issues.append(("L2", f"unknown tool {name!r}"))
    else:
        if tool["keys"] and set(args) - set(tool["keys"]) - {"input"}:
            issues.append(("L2", f"unknown argument(s) {sorted(set(args) - set(tool['keys']))} for {name}"))
        missing = [k for k in tool["required"] if k not in args]
        if missing:
            issues.append(("L2", f"missing required {missing} for {name}"))
    cmd = args.get("cmd") or args.get("command")
    if cmd:
        r = subprocess.run(["bash", "-n", "-c", cmd], capture_output=True, text=True)
        if r.returncode != 0:
            issues.append(("L3", "bash syntax: " + r.stderr.strip().splitlines()[-1][:120]))
        known = set(reg.get("executables", []))
        for p in programs(cmd):
            if p not in BUILTINS and p not in known and not shutil.which(p):
                issues.append(("L3", f"program not found: {p}"))
        for path in PATH_RE.findall(cmd):
            p = re.sub(r"^/Users/\w+/(?:Documents|projects)/example-project(?: 2)?/?", "", path)
            if not os.path.exists(os.path.join(repo, p)) and not os.path.exists(path) and "*" not in p:
                issues.append(("L4", f"file does not exist: {p}"))
                break
    patch = args.get("input", "") if name == "apply_patch" else ""
    for f in re.findall(r"^\*\*\* (?:Update|Delete) File: (.+)$", patch, re.M):
        rel = re.sub(r"^/Users/\w+/(?:Documents|projects)/example-project(?: 2)?/?", "", f.strip())
        path = os.path.join(repo, rel)
        if not os.path.exists(path):
            issues.append(("L4", f"patch target missing: {rel}"))
            continue
        body = open(path, errors="replace").read()
        context = [l[1:] for l in patch.splitlines() if l.startswith(("-", " ")) and not l.startswith("---") and l[1:].strip()]
        absent = [c for c in context if c not in body]
        if absent:
            issues.append(("L4", f"{len(absent)}/{len(context)} patch context lines not in {rel}, e.g. {absent[0][:60]!r}"))
    return issues


def confidence(model, tok, prefix_ids: list[int], call_ids: list[int]) -> tuple[float, float]:
    """L5: mean and min log-prob the model assigns to its own call tokens (in nats)."""
    import torch
    import torch.nn.functional as F

    T = model.cfg.block_size
    ids = (prefix_ids + call_ids)[-T:]
    n = min(len(call_ids), len(ids) - 1)
    x = torch.tensor([ids[:-1]], device=next(model.parameters()).device)
    y = torch.tensor([ids[1:]], device=x.device)
    with torch.no_grad():
        logits, _ = model(x, y)
    lp = F.log_softmax(logits[0, -n:].float(), -1).gather(-1, y[0, -n:, None]).squeeze(-1)
    return lp.mean().item(), lp.min().item()


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "check"))
    ap.add_argument("call", nargs="?")
    ap.add_argument("--data", default="data-v3")
    ap.add_argument("--repo", default=os.path.expanduser("~/projects/example-project"))
    ap.add_argument("--max-tokens", type=int, default=12_000_000)
    args = ap.parse_args()
    path = os.path.join(args.data, "tool_registry.json")
    if args.cmd == "build":
        from tokenizers import Tokenizer

        reg = build_registry(Tokenizer.from_file(os.path.join(args.data, "tokenizer.json")), args.data, args.max_tokens)
        json.dump(reg, open(path, "w"), indent=1)
        top = sorted(reg["tools"].items(), key=lambda kv: -kv[1]["count"])[:12]
        for n, t in top:
            print(f"  {n:22s} {t['count']:6,}  required {t['required']}  keys {t['keys'][:8]}")
        print("  programs:", reg["executables"][:30])
    else:
        reg = json.load(open(path))
        issues = validate(args.call.replace("\\n", "\n"), reg, args.repo)
        print("valid" if not issues else "\n".join(f"{l}: {m}" for l, m in issues))


if __name__ == "__main__":
    main()
