"""Loaders for each place your conversations (and code) live.

Every chat loader returns list[list[Turn]], one list per conversation, keeping text a human would see
plus the model's thinking where it is stored in plaintext (role "thinking"), never harness-injected context.
Claude Code and Codex loaders also take tools=True to keep tool calls ("tool_call": the tool name, then its
arguments) and their output ("tool_result"). Cleaning, truncation and redaction happen later in prepare.py.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path

Turn = tuple[str, str]  # (role, text), role in {"user", "assistant", "thinking", "tool_call", "tool_result"}


def render_tool_call(name: str, args) -> str:
    """Tool name on the first line, then one `key: value` per argument. Multi-line values (commands, file
    contents, patches) go on the lines after `key:` unescaped, so the model sees real code, not JSON escapes."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return f"{name}\n{args}"
    if not isinstance(args, dict):
        return f"{name}\n{json.dumps(args, ensure_ascii=False)}"
    lines = [name]
    for k, v in args.items():
        if not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        lines.append(f"{k}:\n{v}" if "\n" in v else f"{k}: {v}")
    return "\n".join(lines)


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") if c.get("type") == "text" else f"[{c.get('type')}]"
                         for c in content if isinstance(c, dict))
    return ""


def _expand(p: str) -> str:
    return os.path.expanduser(p)


def _block_text(content) -> str:
    """Text from a str or a list of content blocks (Anthropic format); ignores tool/thinking blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _jsonl(path: str):
    try:
        fh = open(path, encoding="utf-8", errors="replace")
    except OSError:
        return
    with fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# ---------------------------------------------------------------- Claude Code


def load_claude_code_file(path: str, allow_sidechain: bool = False, tools: bool = False) -> list[Turn]:
    turns: list[Turn] = []
    for d in _jsonl(path):
        kind = d.get("type")
        if kind not in ("user", "assistant") or d.get("isMeta"):
            continue
        if d.get("isSidechain") and not allow_sidechain:
            continue
        content = (d.get("message") or {}).get("content")
        if kind == "user" and isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            if tools:  # tool output, not something you typed
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        out = _result_text(b.get("content"))
                        turns.append(("tool_result", ("[error]\n" if b.get("is_error") else "") + out))
            continue
        if kind == "assistant" and isinstance(content, list) and tools:
            for b in content:  # keep block order: thinking, text, tool calls
                t = b.get("type") if isinstance(b, dict) else None
                if t == "thinking" and b.get("thinking", "").strip():
                    turns.append(("thinking", b["thinking"]))
                elif t == "text":
                    turns.append(("assistant", b.get("text", "")))
                elif t == "tool_use":
                    turns.append(("tool_call", render_tool_call(b.get("name", "tool"), b.get("input") or {})))
            continue
        if kind == "assistant" and isinstance(content, list):
            for b in content:  # most stored thinking is redacted to "" + signature; keep what's there
                if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking", "").strip():
                    turns.append(("thinking", b["thinking"]))
        text = _block_text(content)
        if kind == "user" and text.lstrip().startswith(("<command-", "<local-command", "Caveat:")):
            continue
        turns.append((kind, text))
    return turns


def claude_code_files(root: str = "~/.claude/projects", subagents: bool = True) -> list[tuple[str, bool]]:
    """(path, is_subagent) for every session; subagents live in <project>/<session>/subagents/agent-*.jsonl,
    where the "user" side is the parent agent's prompt."""
    root = _expand(root)
    files = [(p, False) for p in sorted(glob.glob(os.path.join(root, "*", "*.jsonl")))]
    if subagents:
        files += [(p, True) for p in sorted(glob.glob(os.path.join(root, "*", "*", "subagents", "*.jsonl")))]
    return files


def load_claude_code(root: str = "~/.claude/projects", subagents: bool = True, tools: bool = False) -> list[list[Turn]]:
    return [load_claude_code_file(p, allow_sidechain=sub, tools=tools) for p, sub in claude_code_files(root, subagents)]


def load_claude_jsonl_glob(pattern: str, tools: bool = False) -> list[list[Turn]]:
    """Loose Claude Code-format .jsonl files, e.g. session exports in ~/Downloads."""
    return [load_claude_code_file(p, tools=tools) for p in sorted(glob.glob(_expand(pattern), recursive=True))]


# ---------------------------------------------------------------- Codex

_CODEX_INJECTED = ("<environment_context>", "# AGENTS.md instructions", "<user_instructions>", "<turn_aborted>",
                   "<permissions")


_CODEX_OUT_HEADER = re.compile(r"^(Chunk ID|Wall time|Original token count): .*\n|^Output:\n", re.M)


def _codex_output(out) -> str:
    """function_call_output is plain text with a small header; custom_tool_call_output is JSON {"output": ...}."""
    if isinstance(out, str) and out.startswith("{"):
        try:
            out = json.loads(out).get("output", out)
        except (json.JSONDecodeError, AttributeError):
            pass
    return _CODEX_OUT_HEADER.sub("", out if isinstance(out, str) else json.dumps(out))


def codex_files(root: str = "~/.codex/sessions") -> list[str]:
    return sorted(glob.glob(os.path.join(_expand(root), "**", "*.jsonl"), recursive=True))


def load_codex(root: str = "~/.codex/sessions", tools: bool = False, paths: list[str] | None = None) -> list[list[Turn]]:
    """paths: a subset of codex_files(root), so prepare.py can split the work across processes."""
    convs = []
    for path in paths if paths is not None else codex_files(root):
        turns: list[Turn] = []
        try:
            fh = open(path, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with fh:
            for line in fh:
                if '"message"' not in line and '"reasoning"' not in line and not (tools and "_call" in line):
                    continue  # token counts, events (and tool calls unless tools=True)
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                p = d.get("payload") or {}
                role = p.get("role")
                if d.get("type") == "response_item" and p.get("type") == "reasoning":
                    # raw reasoning is stored encrypted; content (rarely set) or the summary is plaintext
                    parts = p.get("content") or p.get("summary") or []
                    turns.append(("thinking", "\n".join(x.get("text", "") for x in parts if isinstance(x, dict))))
                    continue
                if tools and d.get("type") == "response_item":
                    if p.get("type") == "function_call":
                        turns.append(("tool_call", render_tool_call(p.get("name", "tool"), p.get("arguments") or "{}")))
                        continue
                    if p.get("type") == "custom_tool_call":
                        turns.append(("tool_call", f"{p.get('name', 'tool')}\n{p.get('input', '')}"))
                        continue
                    if p.get("type") in ("function_call_output", "custom_tool_call_output"):
                        turns.append(("tool_result", _codex_output(p.get("output", ""))))
                        continue
                if d.get("type") != "response_item" or p.get("type") != "message" or role not in ("user", "assistant"):
                    continue
                texts = [b.get("text", "") for b in p.get("content") or []
                         if isinstance(b, dict) and b.get("type") in ("input_text", "output_text")]
                turns.append((role, "\n".join(t for t in texts if not t.lstrip().startswith(_CODEX_INJECTED))))
        convs.append(turns)
    return convs


# ---------------------------------------------------------------- OpenCode


def load_opencode(db: str = "~/.local/share/opencode/opencode.db") -> list[list[Turn]]:
    db = _expand(db)
    if not os.path.exists(db):
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(
        """select p.session_id, json_extract(m.data,'$.role'), json_extract(p.data,'$.text'),
                  json_extract(p.data,'$.type')
           from part p join message m on m.id = p.message_id
           where json_extract(p.data,'$.type') in ('text', 'reasoning')
             and coalesce(json_extract(p.data,'$.synthetic'), 0) = 0
           order by p.session_id, m.time_created, m.id, p.id"""
    )
    convs: dict[str, list[Turn]] = {}
    for sid, role, text, ptype in rows:
        if role in ("user", "assistant") and text:
            convs.setdefault(sid, []).append(("thinking" if ptype == "reasoning" else role, text))
    con.close()
    return list(convs.values())


# ---------------------------------------------------------------- Antigravity


def _pb_fields(buf: bytes) -> list[tuple[int, int, object]] | None:
    """Decode one level of protobuf wire format -> [(field, wiretype, value)]. None if not valid protobuf."""
    i, out = 0, []

    def varint():
        nonlocal i
        r = s = 0
        while True:
            b = buf[i]
            i += 1
            r |= (b & 0x7F) << s
            s += 7
            if b < 0x80:
                return r

    try:
        while i < len(buf):
            key = varint()
            field, wt = key >> 3, key & 7
            if wt == 0:
                out.append((field, wt, varint()))
            elif wt == 1:
                out.append((field, wt, buf[i : i + 8]))
                i += 8
            elif wt == 5:
                out.append((field, wt, buf[i : i + 4]))
                i += 4
            elif wt == 2:
                n = varint()
                out.append((field, wt, buf[i : i + n]))
                i += n
            else:
                return None
        return out if i == len(buf) else None
    except IndexError:
        return None


def _pb_path(buf: bytes, path: tuple[int, ...]) -> str | None:
    """First UTF-8 string at a nested field path, e.g. (19, 2)."""
    for field, wt, val in _pb_fields(buf) or []:
        if field == path[0] and wt == 2:
            if len(path) == 1:
                try:
                    return val.decode("utf-8")
                except UnicodeDecodeError:
                    return None
            hit = _pb_path(val, path[1:])
            if hit is not None:
                return hit
    return None


# step_type -> (role, protobuf path to the visible text). Found by inspection (Antigravity, Nov 2026):
# 14 = user input (19.2); 15 = planner response: thinking (20.3) then visible reply (20.1).
_AGY_STEPS = {14: [("user", (19, 2))], 15: [("thinking", (20, 3)), ("assistant", (20, 1))]}
_AGY_USER_REQUEST = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.S)


def load_antigravity(root: str = "~/.gemini/antigravity") -> list[list[Turn]]:
    root = _expand(root)
    convs: dict[str, list[Turn]] = {}
    # 1) unencrypted per-conversation sqlite DBs with protobuf step payloads (the .pb files are encrypted)
    for db in sorted(glob.glob(os.path.join(root, "conversations", "*.db"))):
        cid = Path(db).stem
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            rows = con.execute("select step_type, step_payload from steps order by idx").fetchall()
            con.close()
        except sqlite3.Error:
            continue
        turns = []
        for step_type, payload in rows:
            for role, path in _AGY_STEPS.get(step_type, []) if payload else []:
                text = _pb_path(payload, path)
                if text:
                    turns.append((role, text))
        if turns:
            convs[cid] = turns
    # 2) readable JSON transcripts for conversations not covered above
    for path in sorted(glob.glob(os.path.join(root, "brain", "*", ".system_generated", "logs", "transcript.jsonl"))):
        cid = Path(path).parents[2].name
        if cid in convs:
            continue
        turns = []
        for d in _jsonl(path):
            text = d.get("content") or ""
            if d.get("type") == "USER_INPUT":
                m = _AGY_USER_REQUEST.search(text)
                turns.append(("user", m.group(1) if m else text))
            elif d.get("type") == "PLANNER_RESPONSE":
                if d.get("thinking"):
                    turns.append(("thinking", d["thinking"]))
                if text:
                    turns.append(("assistant", text))
        convs[cid] = turns
    return list(convs.values())


def load_antigravity_docs(root: str = "~/.gemini/antigravity") -> list[str]:
    """Agent-written artifacts: implementation_plan.md, task.md, walkthrough.md, ..."""
    paths = glob.glob(os.path.join(_expand(root), "brain", "*", "*.md"))
    return [Path(p).read_text(encoding="utf-8", errors="replace") for p in sorted(paths)]


# ---------------------------------------------------------------- exports


def load_chatgpt(path: str) -> list[list[Turn]]:
    convs = []
    for conv in json.load(open(_expand(path), encoding="utf-8")):
        mapping = conv.get("mapping") or {}
        node_id = conv.get("current_node")
        chain = []
        while node_id and node_id in mapping:  # follow the branch you actually ended on
            node = mapping[node_id]
            if node.get("message"):
                chain.append(node["message"])
            node_id = node.get("parent")
        turns: list[Turn] = []
        for m in reversed(chain):
            role = (m.get("author") or {}).get("role")
            c = m.get("content") or {}
            if role not in ("user", "assistant") or c.get("content_type") not in (None, "text", "multimodal_text"):
                continue
            turns.append((role, "\n".join(p for p in c.get("parts") or [] if isinstance(p, str))))
        convs.append(turns)
    return convs


def load_claude_ai(path: str) -> list[list[Turn]]:
    convs = []
    for conv in json.load(open(_expand(path), encoding="utf-8")):
        turns: list[Turn] = []
        for m in conv.get("chat_messages") or []:
            role = {"human": "user", "assistant": "assistant"}.get(m.get("sender"))
            if role:
                turns.append((role, _block_text(m.get("content")) or m.get("text", "")))
        convs.append(turns)
    return convs


def load_text_dir(root: str) -> list[str]:
    return [p.read_text(encoding="utf-8", errors="replace")
            for p in sorted(Path(_expand(root)).rglob("*")) if p.suffix.lower() in (".txt", ".md") and p.is_file()]


# ---------------------------------------------------------------- code

CODE_EXTS = {
    ".gd", ".gdshader", ".gdshaderinc", ".cs", ".py", ".c", ".cc", ".cpp", ".h", ".hh", ".hpp", ".inc", ".m", ".mm",
    ".glsl", ".hlsl", ".metal", ".wgsl", ".lean", ".hs", ".rs", ".js", ".ts", ".swift", ".java", ".kt",
    ".md", ".rst", ".txt", ".toml", ".cfg", ".json", ".xml", ".yml", ".yaml", ".sh", ".cmake",
}
CODE_EXCLUDE = ("thirdparty/", "third_party/", "vendor/", "node_modules/", ".godot/", "/tests/data/", "/.git/",
                "/stage0/", "/generated/")  # stage0: lean4's generated C bootstrap


def load_code_repo(repo: str, max_bytes: int = 256_000, exclude=CODE_EXCLUDE) -> list[tuple[str, str]]:
    """(relative path, text) for git-tracked source files. Skips binaries, vendored code and generated blobs."""
    repo = _expand(repo)
    try:
        files = subprocess.run(["git", "-C", repo, "ls-files", "-z"], capture_output=True, check=True).stdout
        paths = [p for p in files.decode("utf-8", "replace").split("\0") if p]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = [str(p.relative_to(repo)) for p in Path(repo).rglob("*") if p.is_file()]
    out = []
    for rel in sorted(paths):
        p = Path(repo, rel)
        if p.suffix.lower() not in CODE_EXTS or any(x in f"/{rel}" for x in exclude):
            continue
        try:
            if not 0 < p.stat().st_size <= max_bytes:
                continue
            text = p.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        lines = text.count("\n") + 1
        if len(text) / lines > 200:  # minified / generated data
            continue
        out.append((rel, text))
    return out


# ---------------------------------------------------------------- git history


def load_git_history(repo: str, max_commits: int = 3000, max_diff_chars: int = 3000) -> list[tuple[str, str]]:
    """(commit message, unified diff) for the newest non-merge commits. In a shallow clone the boundary
    commits are skipped: their "diff" would be the whole tree. Author names/emails are not read."""
    repo = _expand(repo)
    shallow = Path(repo, ".git", "shallow")
    stop = [f"^{h}" for h in shallow.read_text().split()] if shallow.exists() else []
    try:
        raw = subprocess.run(
            ["git", "-C", repo, "log", "--no-merges", "--no-color", "-p", "-U2", f"--max-count={max_commits}",
             "--format=%x1e%B%x1f", "HEAD", *stop],
            capture_output=True, check=True).stdout.decode("utf-8", "replace")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    out = []
    for rec in raw.split("\x1e")[1:]:
        msg, _, diff = rec.partition("\x1f")
        msg, diff = msg.strip(), diff.strip()
        if not msg or not diff:
            continue
        if len(diff) > max_diff_chars:  # keep the start (which files, first hunks) and the end
            head = max_diff_chars * 3 // 4
            diff = f"{diff[:head]}\n[... {len(diff) - max_diff_chars} chars of diff ...]\n{diff[-(max_diff_chars - head):]}"
        out.append((msg, diff))
    return out
