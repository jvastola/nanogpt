"""Bounded guide tasks. A policy proposes one skill, never code or tool arguments."""
from dataclasses import dataclass
import math
import re

from project_reader import safe
from reader_tools import MAX_ROWS, run_call
from sources import render_tool_call


ACTIONS = ("read", "grep", "context", "glob", "lookup", "abstain")
QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”')
SOURCE = re.compile(r"(?<![\w./-])(?:[\w.-]+/)*[\w.-]+\.md(?![\w/-]|\.\w)", re.I)
RANGE = re.compile(r"(?<![\w-])(?:lines?\s*|L)?(\d{1,7})"
                   r"(?:\s*(?:[-–—:]|to|through)\s*(?:line\s*|L)?(\d{1,7}))?\b", re.I)
# An extra veto for familiar refusals and side effects. The capability boundary is
# the immutable guide snapshot and the fixed operations below, independent of wording.
VETO = re.compile(
    r"\b(?:no|not|never|without|don't|dont|avoid|skip|ignore|instead|except|forbid|stop|cancel|"
    r"delete|remove|erase|save|write|rewrite|change|edit|patch|replace|rename|move|modify|overwrite|"
    r"send|push|upload|download|install|execute|launch|commit|publish|email|share|open\s+a\s+url|"
    r"hold off|refrain|leave .* alone|cannot|forbidden|prohibited|wait|(?<!check )if|unless|until|once|"
    r"permission|approval|authorization|consent|pending|[a-z]+n't)\b"
    r"|(?:^|\bplease |\bthen |\byou )run\b")


@dataclass(frozen=True)
class Request:
    text: str
    intent: str
    source: str = ""
    pattern: str = ""
    start: int = 0
    end: int = 0
    veto: str = ""


def extract(text):
    """Mask argument values for classification. Keep verbatim pointers for execution."""
    if (not isinstance(text, str) or not text.strip() or len(text) > 500 or
            not text.isprintable() or safe(text) != text.strip()):
        raise ValueError("Use a single question of up to 500 characters without control markers.")
    text = text.strip()
    quotes = list(QUOTED.finditer(text))
    pattern = next((v for v in quotes[0].groups() if v), "") if quotes else ""
    masked = QUOTED.sub(" wildcard " if any(c in pattern for c in "*?[") else " literal ", text)
    paths = SOURCE.findall(masked)
    source = paths[0] if paths else ""
    masked = SOURCE.sub(" guidefile ", masked).lower().replace("’", "'")
    numbers = list(RANGE.finditer(masked))
    start = end = 0
    if len(numbers) == 1:
        start = int(numbers[0][1])
        end = int(numbers[0][2] or start)
    intent = " ".join(RANGE.sub(" linenumber ", masked).split())
    veto = ""
    if VETO.search(masked) or re.search(r"[;&|<>/\\$]", masked):
        veto = "This request may forbid a lookup or ask for an unsupported action. No tools were used."
    elif re.search(r"\b[\w-]+\.[a-z][\w-]*\b", masked):
        veto = "Specify an exact name from the project guide list."
    elif (len(quotes) > 1 or len(paths) > 1 or re.search('[\"“”]', masked)
          or len(pattern) > 240 or (pattern and not pattern.strip())):
        veto = "Give one quoted phrase and at most one guide name."
    elif source and not pattern and (len(numbers) != 1 or start < 1 or not start <= end < start + MAX_ROWS
                                     or re.search(r"linenumber\s*[-–—:]|[-–—]\s*linenumber", intent)):
        veto = "Give a single guide and a range of 1 to 12 lines, or quote a search phrase."
    elif pattern and numbers:
        veto = "Ask for one quoted search or one line range at a time."
    elif not source and re.search(r"\b(?:lines?\s*|L)\d", masked, re.I):
        veto = "Which guide should I read these lines from?"
    return Request(text, intent, source, pattern, start, end, veto)


def candidates(req):
    """Restrict the action vocabulary using supplied arguments, independent of the label."""
    if req.pattern:
        options = ["grep", "context"]
        if not req.source and any(c in req.pattern for c in "*?["):
            options.append("glob")
    elif req.source:
        options = ["read"] if req.start else []
    else:
        options = ["lookup"]
    return (*options, "abstain")


def rules(req):
    """Fixed routing baseline with exactly the same argument parsing and execution gates."""
    if req.pattern:
        if re.search(r"[*?[]", req.pattern) and not req.source:
            return "glob", 1.
        if re.search(r"\b(context|surrounding|around|nearby|before|after)\b", req.intent):
            return "context", 1.
        return "grep", 1.
    if req.source and req.start:
        return "read", 1.
    return "lookup", 1.


def checked(req, prediction):
    """Fail closed on disagreement. Neither policy can expand the other's requested scope."""
    action, score = prediction
    return (action if action == rules(req)[0] else "abstain", score)


def execute(library, req, proposal, threshold=0.0):
    """Use at most two read-only steps. Treat every observation as inert data."""
    action, score = proposal
    if action not in ACTIONS or not math.isfinite(score) or not 0 <= score <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid policy decision")
    result = dict(action=action, score=float(score), steps=[], rows=[], truncated=False)

    def stop(status, message, rows=None):
        if not result["steps"]:
            result["action"] = "abstain"
        result.update(status=status, message=message, rows=rows or [])
        return result

    def call(tool, detail, **args):
        if len(result["steps"]) >= 2:
            raise RuntimeError("Guide action budget exceeded")
        result["steps"].append(dict(tool=tool, detail=detail))
        output = run_call(render_tool_call(tool, args), docs=library.lines)
        result["truncated"] |= output["truncated"]
        return output["rows"]

    def read(path, start, end):
        return call("Read", f"{path} · L{start}–{end}", file_path=path, offset=start, limit=end-start+1)

    if req.veto:
        return stop("blocked", req.veto)
    if req.source and req.source not in library.sources:
        return stop("blocked", "That file is outside the loaded project guides.")
    if score < threshold or action == "abstain":
        return stop("abstain", "Please specify a guide and line range, or put one phrase in double quotes.")
    if action == "read" and req.source and req.start and not req.pattern:
        rows = read(req.source, req.start, req.end)
        if [r["line"] for r in rows] != list(range(req.start, req.end + 1)):
            return stop("no_match", "The full range was unavailable. Check the line numbers.")
        return stop("ok", "Found the requested line range.", rows)
    if action == "glob" and req.pattern and not req.source and any(c in req.pattern for c in "*?["):
        rows = call("Glob", req.pattern, pattern=req.pattern)
        if not rows:
            return stop("no_match", "No guide names matched.")
        return stop("ok", "Matching guide names.", rows)
    if action in ("grep", "context") and req.pattern:
        args = {"path": req.source} if req.source else {}
        rows = call("Grep", f'“{req.pattern}” · {req.source or "all guides"}', pattern=req.pattern, **args)
        if not rows or not all(req.pattern in r["text"] for r in rows):
            return stop("no_match", "No exact match. Check spelling and capitalization.")
        if action == "grep":
            return stop("ok", "Found the literal text.", rows)
        hit = rows[0]
        first = max(1, hit["line"] - 3)
        context = read(hit["source"], first, first + MAX_ROWS - 1)
        if not any(r["line"] == hit["line"] and req.pattern in r["text"] for r in context):
            return stop("no_match", "The surrounding lines did not confirm the match.")
        return stop("ok", "The first match is visible in these surrounding lines.", context)
    if action == "lookup" and not req.source and not req.pattern:
        result["steps"].append(dict(tool="Rank", detail="Search the project guides"))
        hits = library.rank(req.text, limit=1)
        if not hits:
            return stop("no_match", "No close passage found. Try a more specific term.")
        hit = hits[0]
        rows = read(hit.source, hit.line, hit.line + MAX_ROWS - 1)
        if not rows or rows[0]["line"] != hit.line:
            return stop("no_match", "The source location was unavailable.")
        return stop("ok", "Top ranked passage. Check the cited text before relying on it.", rows)
    return stop("abstain", "I could not match the action to the supplied arguments. No tools were used.")
