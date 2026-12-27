r"""Read a single training-format call on stdin and return cited guide lines as JSON.

    printf 'Grep\npattern: Plain AdamW\npath: recipebook/TRAINING_CYCLE.md\n' | .venv/bin/python reader_tools.py

Search is case-sensitive and literal. Read uses a one-based offset. Glob matches
the full guide name. Shell-shaped calls are parsed as aliases, never executed.
"""

from fnmatch import fnmatchcase
from functools import cache
import json
import re
import shlex
import sys

from prepare import END, END_TOOL_CALL, RESERVED_TOKENS, SPECIAL_TOKENS, TOOL_CALL
from project_reader import Library, safe


MAX_INPUT = 4096
MAX_ROWS = 12
MAX_CHARS = 480


@cache
def _guide():
    return Library.guide().lines


def _parse(text):
    if not isinstance(text, str) or len(text) > MAX_INPUT or "\0" in text:
        raise ValueError("Expected a short text call")
    text = text.removesuffix("\n")
    if text.startswith(TOOL_CALL):
        text = text.removesuffix(END)
        if not text.endswith(END_TOOL_CALL):
            raise ValueError("Incomplete call")
        text = text[len(TOOL_CALL):-len(END_TOOL_CALL)]
    if not text or any(tag in text for tag in SPECIAL_TOKENS + RESERVED_TOKENS):
        raise ValueError("Expected exactly one call")
    name, *fields = text.splitlines()
    args = {}
    for field in fields:
        key, sep, value = field.partition(": ")
        if not sep or not value.strip() or key in args:
            raise ValueError("Expected unique, nonempty, single-line arguments")
        args[key] = value
    if name in ("exec_command", "Bash"):
        key = "cmd" if name == "exec_command" else "command"
        if set(args) != {key} or re.search(r"[;&|<`$>()]", args[key]):
            raise ValueError("Only a simple guide lookup is allowed")
        words = shlex.split(args[key])
        if words in (["ls"], ["rg", "--files"]):
            return "Glob", {"pattern": "*"}
        if words[:3] in (["rg", "-n", "-F"], ["grep", "-n", "-F"]):
            words.pop(1)
        if any(not w or w.startswith("-") for w in words[2:]):
            raise ValueError("Unexpected flags or empty arguments")
        if len(words) == 2 and words[0] == "cat" and not words[1].startswith("-"):
            return "Read", {"file_path": words[1]}
        if len(words) in (3, 4) and words[0] in ("rg", "grep") and words[1] == "-F":
            return "Grep", dict(zip(("pattern", "path"), words[2:]))
        raise ValueError("Expected cat, ls, rg --files, rg -F or grep -F")
    return name, args


def parse_call(text):
    """Check syntax only. A parsed source still needs an exact match in the guide."""
    name, args = _parse(text)
    allowed = {"Read": {"file_path", "offset", "limit"},
               "Grep": {"pattern", "path", "output_mode", "glob", "head_limit", "-n"},
               "Glob": {"pattern"}}
    if name not in allowed or args.keys() - allowed[name]:
        raise ValueError("Unsupported tool or arguments")
    if name == "Read" and not args.get("file_path", "").strip():
        raise ValueError("Expected a file_path")
    if args.get("output_mode", "content") != "content" or args.get("-n", "true") != "true":
        raise ValueError("Only content with line numbers is supported")
    if any(not re.fullmatch("[1-9][0-9]{0,7}", args[k]) for k in ("limit", "offset", "head_limit") if k in args):
        raise ValueError("Expected positive line numbers")
    pattern = args.get("pattern", "")
    if name != "Read" and (not pattern.strip() or len(pattern) > MAX_CHARS // 2):
        raise ValueError("Expected a short, nonempty pattern")
    return name, args


def run_call(text, *, docs=None):
    """Return bounded rows or raise ValueError. No argument is used as a filesystem path."""
    name, args = parse_call(text)
    pattern = args.get("pattern", "")
    if docs is None:
        docs = _guide()
    if name == "Glob":
        rows = [{"source": s} for s in sorted(docs) if fnmatchcase(s, pattern)]
        return dict(tool=name, rows=rows[:MAX_ROWS], truncated=len(rows) > MAX_ROWS)
    source = args.get("file_path", "") if name == "Read" else args.get("path")
    if source is not None and source not in docs:
        raise ValueError("Expected an exact name from the guide")
    first = int(args.get("offset", 1))
    last = first + int(args.get("limit", 10**8))
    cap = min(MAX_ROWS, int(args.get("head_limit", MAX_ROWS)))
    result = dict(tool=name, rows=[], truncated=False)
    for path in [source] if source else sorted(docs):
        if "glob" in args and not fnmatchcase(path, args["glob"]):
            continue
        for line, raw in docs[path]:
            if not first <= line < last or pattern not in raw:
                continue
            if len(result["rows"]) == cap:
                result["truncated"] = True
                return result
            start = max(0, min(len(raw) - MAX_CHARS, raw.find(pattern) - MAX_CHARS // 2))
            result["truncated"] |= len(raw) > MAX_CHARS
            result["rows"].append(dict(source=path, line=line, text=safe(raw[start:start + MAX_CHARS])))
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(run_call(sys.stdin.read(MAX_INPUT + 1)), indent=2))
    except ValueError as exc:
        raise SystemExit(json.dumps({"error": str(exc)})) from None
