"""Rank local passages and pack the selected evidence into a checkpoint-sized prompt."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import log
from pathlib import Path
import re

from prepare import ASSISTANT, END, RESERVED_TOKENS, SPECIAL_TOKENS, USER
from utility_search import _sections


ROOT = Path(__file__).resolve().parent
PASTE_LIMIT = 160_000
STOP = set("""a an and are as at be been both by can did do does each else for from get gets give had
has have how i if in into is it its many me much my of on or our should show that the their them then
there these this to use was were what when where which who why will with would you your""".split())


def words(text):
    for w in re.findall(r"[^\W_]+", text.casefold()):
        if w in STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        if len(w) > 7 and w.endswith("ation"):
            w = w[:-3] + "e"
        yield w


def safe(text):
    for marker in SPECIAL_TOKENS + RESERVED_TOKENS:
        text = text.replace(marker, " ")
    return text.strip()


def table_focus(text, terms):
    """Find a single unambiguous matching row in a Markdown table, if any."""
    if not text.startswith("|") or not terms:
        return None
    best, score = None, 0
    wanted = set(terms)
    for i, line in enumerate(text.splitlines()):
        if not line.endswith("|") or not line.startswith("|"):
            continue
        if i == 0 and re.search(r"\n\|\s*:?-+", text):
            continue
        key = line.split("|", 2)[1]
        hits = wanted.intersection(words(line))
        # Reward both the requested attribute and an explicit row identifier.
        value = len(hits) + int(terms[0] in hits) + bool(wanted.intersection(words(key)))
        if value >= score:
            best = i if value > score else None
            score = value
    return best if score >= 2 else None


@dataclass(frozen=True)
class Passage:
    source: str
    heading: str
    line: int
    end: int
    text: str


def passages(source, first, title, body):
    """Split at paragraph and sentence boundaries, preserving displayed line numbers."""
    # Keep each numbered step together and use the line offset before stripping whitespace.
    start = 0
    for match in re.finditer(r"\n(?:[ \t]*\n)+|\n(?=\d+\. )|\Z", body):
        para = body[start:match.start()]
        if "\n" not in para and re.fullmatch(r"#{1,6}\s+.*", para):
            first += match.group().count("\n")
            start = match.end()
            continue
        at = 0
        while at < len(para):
            n = len(para) - at
            if n > 520:
                prefix = para[at:at+520]
                stops = list(re.finditer(r"[.!?](?=\s)|\n", prefix))
                n = stops[-1].end() if stops and stops[-1].end() >= 160 else prefix.rfind(" ")
                if n < 160:
                    n = 520
            raw = para[at:at+n]
            piece = raw.strip()
            if piece:
                line = first + raw[:raw.index(piece)].count("\n")
                yield Passage(source, title, line, line + piece.count("\n"), piece)
            first += raw.count("\n")
            at += n
        first += match.group().count("\n")
        start = match.end()


class Library:
    """Small in-memory BM25 index. A pasted document replaces the guide for one request."""

    def __init__(self, sections, *, keep_lines=False):
        self.rows = []
        self.lines = {}
        self.df = Counter()
        self.sources = set()
        for source, first, title, body in sections:
            self.sources.add(source)
            if keep_lines:
                self.lines.setdefault(source, []).extend(enumerate(body.split("\n"), first))
            heading = set(words(title + " " + Path(source).stem))
            for p in passages(source, first, title, body):
                tokens = list(words(p.text))
                counts = Counter(tokens)
                self.rows.append((p, counts, heading, set(zip(tokens, tokens[1:]))))
                self.df.update(heading | counts.keys())
        self.average = max(1, sum(c.total() for _, c, _, _ in self.rows) / max(1, len(self.rows)))

    @classmethod
    def guide(cls, root=ROOT):
        return cls(_sections(root), keep_lines=True)

    def rank(self, question, source="", limit=5):
        terms = list(words(question))
        if not terms:
            return []
        wanted = set(terms)
        pairs = set(zip(terms, terms[1:]))
        weights = {w: log(1 + (len(self.rows) + 0.5) / (self.df[w] + 0.5)) for w in wanted}
        # Do not silently drop unfamiliar model numbers or part of a compound identifier.
        identifiers = {w for term in re.findall(r"\w+(?:[-_]\w+)+", question) for w in words(term)}
        if any(not self.df[w] and (w in identifiers or any(c.isdigit() for c in w)) for w in wanted):
            return []
        total = sum(weights.values())
        asks_for_value = re.match(r"\s*(which|how many|how much)\b", question, re.I)
        found = []
        for row, counts, heading, bigrams in self.rows:
            if source and row.source != source:
                continue
            body_hits = wanted & counts.keys()
            hits = body_hits | (wanted & heading)
            if not body_hits or len(hits) < min(2, len(wanted)):
                continue
            coverage = sum(weights[w] for w in hits) / total
            if coverage < 0.29:
                continue
            norm = 0.6 + 0.6 * counts.total() / self.average
            score = sum(weights[w] * (2.2 * counts[w] / (counts[w] + norm) + 0.52 * (w in heading))
                        for w in hits)
            score += sum(0.55 * (weights[a] + weights[b]) for a, b in pairs & bigrams)
            if asks_for_value and terms[0] in body_hits:
                score *= 1.2
                focus = table_focus(row.text, terms)
                if focus is not None and terms[0] in set(words(row.text.splitlines()[focus])):
                    score *= 1.6
            found.append((score * coverage, row))
        unique = {}
        for _, passage in sorted(found, key=lambda r: -r[0]):
            unique.setdefault((passage.source, passage.text), passage)
            if len(unique) >= limit:
                break
        return list(unique.values())


def excerpt(text, question):
    """Return a verbatim span. Preserve table headers, code and short passages."""
    if len(text) < 230 or "|" in text or text.startswith("```"):
        return text
    bounds = [0, *(m.end() for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z0-9])", text)), len(text)]
    if len(bounds) < 4:
        return text
    parts = [text[a:b] for a, b in zip(bounds, bounds[1:])]
    query = set(words(question))
    scores = [len(query.intersection(words(part))) for part in parts]
    best = max(range(len(parts)), key=scores.__getitem__)
    if not scores[best]:
        return text
    # Include the most relevant adjacent sentence to preserve local context.
    start = best - 1 if best and (best == len(parts) - 1 or scores[best-1] > scores[best+1]) else best
    return "".join(parts[start:start+2]).strip()


def pack(tok, question, hits, capacity, reserve):
    """Never roll off the question or silently clip a source to make it fit."""
    def encode(prompt):
        return len(tok.encode(prompt).ids)

    def render(evidence):
        return (f"{USER}\nUse only the excerpts. Cite their numbers. If unsupported, say unknown.\n"
                + "".join(evidence) + f"Question: {safe(question)}{END}\n{ASSISTANT}\n")

    overhead = encode(render([]))
    if overhead + reserve > capacity:
        raise ValueError("The question exceeds this window. Shorten it or reduce the reply budget.")
    evidence, matches = [], []
    for i, p in enumerate(hits, 1):
        candidate = f"[{i}] {safe(p.text)}\n"
        include = bool(safe(p.text)) and encode(render(evidence + [candidate])) + reserve <= capacity
        if include:
            evidence.append(candidate)
        matches.append(dict(**asdict(p), number=i, included=include, excerpt=excerpt(p.text, question),
                            focus=table_focus(p.text, list(words(question)))))
    prompt = render(evidence)
    used = encode(prompt)
    return dict(matches=matches, prompt=prompt, window=capacity, reserve=reserve, input_tokens=used,
                question_and_format=overhead, evidence_tokens=used - overhead, free=capacity - used - reserve)


def lookup(library, tok, capacity, *, question, reserve=48, source="", document=""):
    if not isinstance(question, str) or not 1 <= len(question) <= 1600 or not safe(question):
        raise ValueError("Enter a question of up to 1,600 characters.")
    if not isinstance(document, str) or len(document) > PASTE_LIMIT:
        raise ValueError(f"Paste up to {PASTE_LIMIT:,} characters.")
    if document and not document.strip():
        raise ValueError("Paste a nonempty document.")
    # Escaped JSON strings may contain lone surrogates that the tokenizer cannot encode.
    question.encode()
    document.encode()
    if type(reserve) is not int or not 8 <= reserve <= min(256, capacity // 2):
        raise ValueError("Reply budget must fit within half of this window, up to 256 tokens.")
    if not isinstance(source, str) or (source and (source not in library.sources or document)):
        raise ValueError("Choose a single indexed source or a pasted document.")
    if document:
        library = Library([("Pasted text", 1, "Pasted text", document.replace("\r\n", "\n"))])
    hits = library.rank(safe(question), source)
    return pack(tok, question.strip(), hits, capacity, reserve)


def draft_warning(draft, matches):
    """Reject common unsupported outputs. Passing these checks is not semantic verification."""
    text = draft["text"]
    if draft.get("stop") == "tool_call":
        return "The model requested a tool. Drafts are text-only, so no command ran. Read the cited source below."
    if draft.get("stop") == "think":
        return "The model started a reasoning block instead of a reply. Read the cited source below."
    if draft.get("stop") == "control":
        return "The model switched out of the reply format. Read the cited source below."
    if not text:
        return "The model ended its reply before writing any text. The source below is still available."
    if re.search(r"(.{2,48})\1{3,}", text, re.S):
        return "The model repeated a phrase."
    if draft["capped"]:
        return "The draft reached the reply limit before stopping."
    sources = {str(r["number"]): safe(r["text"]) for r in matches if r["included"]}
    cited = set(re.findall(r"\[([0-9]+)\]", text))
    if not cited or not cited <= sources.keys():
        return "The draft did not cite valid passages from the prompt."
    claim = re.sub(r"\[[0-9]+\]", "", text)
    if not any(c.isalnum() for c in claim):
        return "The model returned citations without an answer."
    pattern = r"(?<!\w)[+-]?(?:\d+(?:[,.]\d+)*|\.\d+)%?"
    values = set(re.findall(pattern, claim))
    evidence = {v for k in cited for v in re.findall(pattern, sources[k])}
    if not values <= evidence:
        return "A number in the draft is absent from the cited passages."
    return ""


def evaluate(library, tok, capacity, cases):
    result = Counter()
    details = []
    for case in cases:
        reply = lookup(library, tok, capacity, question=case["question"])
        hits = reply["matches"]
        if case["source"] is None:
            result["unknown"] += 1
            result["no_matches"] += int(not hits)
            details.append(dict(question=case["question"], returned=len(hits)))
        else:
            result["questions"] += 1
            valid = [r for r in hits if r["source"] == case["source"]
                     and case["contains"] in " ".join(r["text"].split())]
            result["top_one"] += int(bool(valid) and valid[0]["number"] == 1)
            result["first_excerpt"] += int(bool(valid) and valid[0]["number"] == 1 and
                                           case["contains"] in " ".join(valid[0]["excerpt"].split()))
            result["top_five"] += int(bool(valid))
            included = any(r["included"] for r in valid)
            result["packed"] += int(included)
            details.append(dict(question=case["question"], rank=valid[0]["number"] if valid else None,
                                packed=included))
    return dict(context=capacity, counts=dict(result), details=details)
