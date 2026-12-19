"""Turn one Claude Code session log (~/.claude/projects/*/<id>.jsonl) into readable files.

    uv run python transcript.py SESSION.jsonl              # -> SESSION.md and SESSION.tokens.txt
    uv run python transcript.py SESSION.jsonl --out notes  # -> notes.md and notes.tokens.txt

.md         Markdown: your prompts, Claude's replies, thinking, and tool calls collapsed into <details>.
.tokens.txt Exactly what train.py sees for this session (same loader, cleaning and redaction as
            prepare.py), split into tokens by data/tokenizer.json. Tool calls aren't in the training data.
"""

from __future__ import annotations

import argparse
import json
import os
import re

import prepare as P
import sources as S

_SKIP_USER = ("<command-", "<local-command", "Caveat:", "<system-reminder>", "<task-notification>")


def _tool_summary(b: dict) -> str:
    """One-line description of a tool call, e.g. `Bash` run tests / `Write` sft.py."""
    name, inp = b.get("name", "tool"), b.get("input") or {}
    detail = (inp.get("description") or inp.get("file_path") or inp.get("pattern") or inp.get("url")
              or inp.get("command") or inp.get("prompt") or "")
    detail = re.sub(r"\s+", " ", str(detail)).strip()
    if len(detail) > 100:
        detail = detail[:97] + "..."
    return f"`{name}` {detail}".rstrip()


def _tool_body(b: dict) -> str:
    inp = b.get("input") or {}
    if "command" in inp:
        return f"```bash\n{inp['command']}\n```"
    if "content" in inp and "file_path" in inp:
        ext = os.path.splitext(inp["file_path"])[1].lstrip(".") or ""
        return f"```{ext}\n{inp['content']}\n```"
    if "old_string" in inp:
        return f"```diff\n" + "".join(f"- {l}\n" for l in inp["old_string"].splitlines()) + \
               "".join(f"+ {l}\n" for l in inp["new_string"].splitlines()) + "```"
    return f"```json\n{json.dumps(inp, indent=2)[:4000]}\n```"


def _result_text(content, limit: int = 1500) -> str:
    text = content if isinstance(content, str) else "\n".join(
        c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")
    text = text.strip()
    return text[:limit] + f"\n... ({len(text) - limit} more chars)" if len(text) > limit else text


def to_markdown(path: str) -> str:
    out: list[str] = []
    last = None  # who spoke last, so consecutive assistant blocks share one heading
    pending: dict[str, str] = {}  # tool_use_id -> index in out, to attach results
    for d in S._jsonl(path):
        kind = d.get("type")
        if kind not in ("user", "assistant") or d.get("isMeta") or d.get("isSidechain"):
            continue
        content = (d.get("message") or {}).get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        for b in blocks:
            if not isinstance(b, dict):
                continue
            t = b.get("type")
            if kind == "user" and t == "tool_result":
                i = pending.pop(b.get("tool_use_id"), None)
                res = _result_text(b.get("content"))
                if i is not None and res:
                    out[i] = out[i].replace("</details>", f"\n**Result**\n\n~~~~\n{res}\n~~~~\n</details>")  # ~~~~ so ``` in output can't close it
                continue
            if kind == "user" and t == "text":
                text = b.get("text", "").strip()
                if not text or text.startswith(_SKIP_USER):
                    continue
                out.append("---\n\n## You\n\n" + "\n".join("> " + l for l in text.splitlines()))
                last = "user"
                continue
            if kind != "assistant":
                continue
            if last != "assistant":
                out.append("## Claude")
                last = "assistant"
            if t == "text" and b.get("text", "").strip():
                out.append(b["text"].strip())
            elif t == "thinking" and b.get("thinking", "").strip():
                out.append("<details><summary><em>thinking</em></summary>\n\n"
                           + b["thinking"].strip() + "\n</details>")
            elif t == "tool_use":
                pending[b.get("id")] = len(out)
                out.append(f"<details><summary>{_tool_summary(b)}</summary>\n\n{_tool_body(b)}\n</details>")
    title = os.path.basename(path)
    return f"# Session {title}\n\n" + "\n\n".join(out) + "\n"


def to_tokens(path: str, tokenizer: str, max_chars: int) -> str:
    from tokenizers import Tokenizer

    turns = P.merge_turns([(r, P.clean(t, max_chars)) for r, t in S.load_claude_code_file(path)])
    text = P.format_conversation(turns)
    tok = Tokenizer.from_file(tokenizer)
    ids = tok.encode(text).ids
    pieces = []
    for i in ids:
        piece = tok.decode([i], skip_special_tokens=False)
        pieces.append(piece if piece in P.SPECIAL_TOKENS else piece.replace("\n", "\\n\n"))
    counts = {r: sum(1 for x, _ in turns if x == r) for r in ("user", "assistant", "thinking")}
    head = (f"# {os.path.basename(path)}: {len(ids):,} tokens, {len(text):,} chars "
            f"({len(text) / max(len(ids), 1):.2f} chars/token), vocab {tok.get_vocab_size():,}\n"
            f"# turns: {counts}\n# token boundaries shown as |, newlines as \\n\n\n")
    return head + "|".join(pieces).replace("|\n", "\n") + "\n\n# ids\n" + " ".join(map(str, ids)) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="a Claude Code .jsonl session log")
    ap.add_argument("--out", help="output path without extension (default: next to this script, named after the session)")
    ap.add_argument("--tokenizer", default="data/tokenizer.json")
    ap.add_argument("--max-chars", type=int, default=4000, help="same per-message cap prepare.py uses")
    args = ap.parse_args()

    base = args.out or os.path.splitext(os.path.basename(args.session))[0]
    with open(base + ".md", "w") as f:
        f.write(to_markdown(args.session))
    print(f"wrote {base}.md")
    if os.path.exists(args.tokenizer):
        with open(base + ".tokens.txt", "w") as f:
            f.write(to_tokens(args.session, args.tokenizer, args.max_chars))
        print(f"wrote {base}.tokens.txt")
    else:
        print(f"no {args.tokenizer}; run prepare.py first for the token view")


if __name__ == "__main__":
    main()
