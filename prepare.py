"""Turn your LLM conversation history (and optionally your code) into a tokenized training set.

With no source flags, every local chat source found on this machine is used
(Claude Code incl. subagents, Codex, OpenCode, Antigravity). Add more with:

  --claude-code [DIR]     Claude Code transcripts (default ~/.claude/projects); repeatable
  --claude-jsonl GLOB     loose Claude Code-format .jsonl, e.g. "~/Downloads/session-export-*/*.jsonl"
  --codex [DIR]           Codex CLI/Desktop sessions (default ~/.codex/sessions); repeatable
                          Defaults include ~/chat-archive and ~/llm-chat-archive plus archived Codex sessions
  --opencode [DB]         OpenCode sessions (default ~/.local/share/opencode/opencode.db)
  --antigravity [DIR]     Antigravity conversations + plan/task/walkthrough docs (default ~/.gemini/antigravity)
  --chatgpt FILE          ChatGPT export conversations.json (Settings > Data controls > Export data)
  --claude-ai FILE        Claude.ai export conversations.json (Settings > Privacy > Export data)
  --text DIR              any folder of .txt / .md files
  --code REPO             a git repo; tracked source files go into a separate "code" stream
  --tools                 also keep tool calls + output (Claude Code, Codex): the model learns to act, not just talk

Output (in --out, default data/, gitignored):
  {train,val}_{chat,code}.bin   uint16 token ids per stream (train.py mixes them with --mix)
  tokenizer.json                byte-level BPE trained on your corpus (v2 by default, see V2_SPLIT)
  sample_{chat,code}.txt        first ~20 KB of each stream, to eyeball what the model sees
  meta.json                     stats
"""

from __future__ import annotations

import argparse
import hashlib
import json
import glob
import os
import random
import re
import tomllib
import unicodedata
from fractions import Fraction
from itertools import chain
from pathlib import Path

import numpy as np

import sources as S

USER, ASSISTANT, END, EOT, FILE = "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>", "<|file|>"
THINK, END_THINK = "<|think|>", "<|/think|>"
ULTRA = "<|ultra|>"  # the thinking-trace voice; created by sft.py --target ultra
TOOL_CALL, END_TOOL_CALL, TOOL = "<|tool_call|>", "<|/tool_call|>", "<|tool|>"  # --tools: calls + their output
COMMIT = "<|commit|>"  # --history: <|commit|>repo\nmessage\n<|file|>\ndiff<|endoftext|>
N_RESERVED = 32  # <|reserved_N|> slots so future speakers/markers don't need a vocab resize
# Order matters: IDs 0-6 are the same as tokenizer v1, so v1 data and checkpoints stay readable.
SPECIAL_TOKENS = [EOT, USER, ASSISTANT, END, FILE, THINK, END_THINK, ULTRA, TOOL_CALL, END_TOOL_CALL, TOOL, COMMIT]
RESERVED_TOKENS = [f"<|reserved_{i}|>" for i in range(N_RESERVED)]

# Tokenizer v2 pre-split, put together from current open tokenizers (see tokenizer_bench.py):
#  - words split on case changes like gpt-oss/o200k: ExampleProject -> Example|Project, getHTTPResponse ->
#    get|HTTP|Response; a leading space or _ or . stays attached: _player, .position
#  - every digit is its own token like Qwen3 (Llama 3 / DeepSeek use 1-3 digit groups); numbers stay learnable
#  - punctuation runs, newline runs and indentation runs are separate pieces (indent = spaces before a word)
# NFC-normalized first, as Qwen does, so the same accented text always encodes the same way.
V2_SPLIT = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TOOL_ROLES = ("tool_call", "tool_result")
# Conversations a harness generated about other conversations: Codex's action reviewer re-reads a whole
# earlier session, so keeping these duplicates it.
HARNESS_CONVERSATIONS = ("The following is the Codex agent history whose request action you are assessing",)

CHAT_ARCHIVES = ("~/chat-archive", "~/llm-chat-archive")
DEFAULTS = {
    "claude_code": "~/.claude/projects",
    "codex": "~/.codex/sessions",
    "opencode": "~/.local/share/opencode/opencode.db",
    "antigravity": "~/.gemini/antigravity",
}

# ---------------------------------------------------------------- cleaning

_SYSTEM_TAGS = re.compile(
    r"<(system-reminder|local-command-stdout|local-command-caveat|command-name|command-message|command-args|"
    r"pasted_content[^>]*|environment_context|user_instructions|turn_aborted|permissions[^>]*|"
    r"ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|EPHEMERAL_MESSAGE|"
    r"recommended_plugins|task-notification|codex_delegation|goal_context)>.*?</\1>",  # found by score_data.py
    re.S,
)
_REDACTIONS = [
    (re.compile(r"\b(sk-(?:ant-)?[A-Za-z0-9_\-]{20,})"), "<API_KEY>"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{30,})"), "<GITHUB_TOKEN>"),
    (re.compile(r"\b(AKIA[0-9A-Z]{16})\b"), "<AWS_KEY>"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), "<GOOGLE_KEY>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"), "<JWT>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), "<PRIVATE_KEY>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "<EMAIL>"),
]


def redact(text: str) -> str:
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    for tok in SPECIAL_TOKENS + RESERVED_TOKENS:  # never let data contain our control tokens literally
        text = text.replace(tok, "")
    return text


def clean(text: str, max_chars: int) -> str:
    text = redact(_SYSTEM_TAGS.sub("", text))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n[...]"
    return text


def clip_middle(text: str, max_chars: int) -> str:
    """Keep the start and end of long tool output: errors and summaries tend to be at the end."""
    if not max_chars or len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    return f"{text[:head].rstrip()}\n[... {len(text) - max_chars} chars ...]\n{text[-tail:].lstrip()}"


# Legacy shards and SFT files can still contain clip_middle's marker inside a command.
# Match the exact marker so normal code such as array[...] remains valid.
CLIP_MARKER = re.compile(r"\[\.\.\. \d+ chars \.\.\.\]")


def clean_turn(role: str, text: str, max_chars: int, max_tool_chars: int) -> str:
    if role == "tool_call":
        # Blank and repeated lines may be significant in code, patches, and shell input.
        return redact(_SYSTEM_TAGS.sub("", text))
    if role == "tool_result":
        text = redact(_SYSTEM_TAGS.sub("", text))
        return clip_middle(re.sub(r"\n{3,}", "\n\n", text).strip(), max_tool_chars)
    return clean(text, max_chars)


_HEADING = re.compile(r"\*\*(.{1,120}?)\*\*")


def _norm(line: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", line.lower()))


def collapse_runs(text: str) -> str:
    """Collapse a run of identical lines (blank lines between them don't break the run) to one line."""
    out: list[str] = []
    last = None
    for line in text.split("\n"):
        key = line.strip()
        if key and key == last:
            while out and not out[-1].strip():  # drop the blank lines that separated the repeats
                out.pop()
            continue
        if key:
            last = key
        out.append(line)
    return "\n".join(out)


def drop_repeats(turns: list[S.Turn]) -> list[S.Turn]:
    """Remove the repetition sources measured in the data, per conversation:
    - Codex/Claude reasoning summaries are mostly bold headings ("**Planning changes**"), and
      the same heading recurs step after step: keep each heading the first time it appears in the
      conversation, drop the later copies (heading-only lines only; prose is untouched).
    - outside tool calls, a line repeated back to back (log spam, stuck output) becomes one line.
    A thinking turn left empty is dropped."""
    seen: set[str] = set()
    out: list[S.Turn] = []
    for role, text in turns:
        if role == "thinking":
            kept = []
            for line in text.split("\n"):
                m = _HEADING.fullmatch(line.strip())
                if m:
                    key = _norm(m.group(1))
                    if key in seen:
                        continue
                    seen.add(key)
                kept.append(line)
            text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
        if role != "tool_call":
            text = collapse_runs(text)
        if text.strip():
            out.append((role, text))
    return out


def merge_turns(turns: list[S.Turn]) -> list[S.Turn]:
    """Drop empties and merge consecutive same-role turns (each tool call and result stays separate)."""
    out: list[S.Turn] = []
    for role, text in turns:
        if not text:
            continue
        if out and out[-1][0] == role and role not in TOOL_ROLES:
            out[-1] = (role, out[-1][1] + "\n\n" + text)
        else:
            out.append((role, text))
    return out


def format_conversation(turns: list[S.Turn]) -> str:
    """<|user|>\n...<|end|>\n<|assistant|>\n<|think|>\n...<|/think|>\n...<|end|>\n ... <|endoftext|>

    An assistant block holds, in order, any of: thinking, reply text, tool calls. A thinking turn starts a new
    block unless the open one is still empty. Tool output closes the block and gets its own <|tool|> block, and
    the assistant continues in a new block after it:

    <|assistant|>\n<|think|>\n...<|/think|>\nlet me check\n<|tool_call|>Bash\ncommand: ls<|/tool_call|><|end|>
    <|tool|>\nREADME.md<|end|>
    <|assistant|>\n...<|end|>
    """
    out: list[str] = []
    parts: list[str] | None = None  # the open assistant block

    def close():
        nonlocal parts
        if parts is not None:
            out.append(f"{ASSISTANT}\n" + "\n".join(parts) + f"{END}\n")
            parts = None

    for role, text in turns:
        if role == "user":
            close()
            out.append(f"{USER}\n{text}{END}\n")
        elif role == "tool_result":
            close()
            out.append(f"{TOOL}\n{text}{END}\n")
        else:
            if parts is None or (role == "thinking" and parts):
                close()
                parts = []
            if role == "thinking":
                parts.append(f"{THINK}\n{text}{END_THINK}")
            elif role == "tool_call":
                parts.append(f"{TOOL_CALL}{text}{END_TOOL_CALL}")
            else:
                parts.append(text)
    close()
    return "".join(out) + EOT


def format_commit(repo_name: str, msg: str, diff: str) -> str:
    """Message first, then the change: the model learns to go from intent to diff (and back)."""
    return f"{COMMIT}{repo_name}\n{redact(msg)}\n{FILE}\n{redact(diff)}{EOT}"


def parse_stream_arg(value: str, default: str) -> tuple[str, str]:
    """"lean=~/corpora/lean4" -> ("lean", path); a bare path -> (default, path)."""
    name, sep, path = value.partition("=")
    if sep and "/" not in name and name:
        return name, path
    return default, value


def cap_docs(docs: list[str], max_chars: int, seed: int) -> list[str]:
    """Random subset of docs totalling at most max_chars (0 = no cap)."""
    if not max_chars or sum(map(len, docs)) <= max_chars:
        return docs
    rng = random.Random(seed)
    out, n = [], 0
    for d in rng.sample(docs, len(docs)):
        if n + len(d) > max_chars:
            continue
        out.append(d)
        n += len(d)
    return out


_LICENSE_HEADER = re.compile(
    r"\A(?:\s*/\*.*?\*/)+|\A\s*(?:(?://|#(?=\s))[^\n]*\n)+",  # leading /* blocks */ (Godot: one per line) or // / '# ' lines (not #include)
    re.S)
_LICENSE_WORDS = re.compile(r"copyright|license|SPDX|permission is hereby granted", re.I)


def strip_license_header(text: str) -> str:
    """Drop a leading comment block that is a license/copyright notice (Godot's 30-line header is in
    every file and was most of the code stream's memorized tokens). Shebangs and docstrings stay."""
    if text.startswith("#!"):
        return text
    m = _LICENSE_HEADER.match(text)
    if m and _LICENSE_WORDS.search(m.group(0)):
        return text[m.end():].lstrip("\n")
    return text


def format_code_file(repo_name: str, rel: str, text: str) -> str:
    return f"{FILE}{repo_name}/{rel}\n{redact(strip_license_header(text))}{EOT}"


# ---------------------------------------------------------------- collect


def _code_task(arg: str, max_file_bytes: int, max_repo_chars: int, seed: int):
    stream, repo = parse_stream_arg(arg, "code")
    name = Path(os.path.expanduser(repo)).resolve().name
    files = S.load_code_repo(repo, max_bytes=max_file_bytes)
    docs = cap_docs([format_code_file(name, rel, text) for rel, text in files], max_repo_chars, seed)
    return stream, f"{stream}:{name}", docs


def _history_task(arg: str, max_commits: int, max_diff_chars: int):
    stream, repo = parse_stream_arg(arg, "history")
    name = Path(os.path.expanduser(repo)).resolve().name
    commits = S.load_git_history(repo, max_commits, max_diff_chars)
    return stream, f"{stream}:{name}:commits", [format_commit(name, m, d) for m, d in commits]


def collect(args) -> tuple[dict[str, list[str]], dict]:
    """Chat sources (in slices), repos and histories all run as parallel jobs (--jobs).
    --add-docs merges streams another machine collected with --collect-only."""
    from concurrent.futures import ProcessPoolExecutor

    tasks = [(_code_task, (a, args.max_file_bytes, args.max_repo_chars, args.seed)) for a in args.code or []]
    tasks += [(_history_task, (a, args.history_commits, args.max_diff_chars)) for a in args.history or []]
    groups: dict[str, list[str]] = {"chat": [], "code": []}
    stats: dict = {}
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        chat_futures = [pool.submit(f, *a) for f, a in chat_tasks(args)]  # chat first: it's the long pole
        futures = [pool.submit(f, *a) for f, a in tasks]
        chat, chat_stats = collect_chat_results(chat_futures, args)
        print(f"  chat: {len(chat):,} docs, {sum(map(len, chat)) / 1e6:.1f}M chars", flush=True)
        groups["chat"] = chat
        stats.update(chat_stats)
        for fut in futures:  # submission order, so the result doesn't depend on which job finished first
            stream, key, docs = fut.result()
            stats[key] = len(docs)
            groups.setdefault(stream, []).extend(docs)
            print(f"  {key}: {len(docs):,} docs, {sum(map(len, docs)) / 1e6:.1f}M chars", flush=True)
    for d in args.add_docs or []:
        extra = json.load(open(os.path.join(d, "stats.json")))
        stats.update({f"{k} (from {os.path.basename(d.rstrip('/'))})": v for k, v in extra.items()})
        for path in sorted(Path(d).glob("*.jsonl")):
            docs = [json.loads(l) for l in open(path)]
            groups.setdefault(path.stem, []).extend(docs)
            print(f"  + {path.stem} from {d}: {len(docs):,} docs", flush=True)
    # A clipped action cannot be reconstructed from its result. Reject stale collected
    # documents before writing either shards or tokens, including --add-docs inputs.
    for doc in groups["chat"]:
        for block in doc.split(TOOL_CALL)[1:]:
            call, end, _ = block.partition(END_TOOL_CALL)
            if not end or CLIP_MARKER.search(call):
                raise SystemExit("Incomplete tool call in chat data. Rebuild the chat shards from the original sources.")
    stats["chat_documents"] = len(groups["chat"])
    stats["code_files"] = len(groups["code"])
    return groups, stats


def format_chat(convs: list[list[S.Turn]], opts: dict) -> tuple[list[str], int]:
    """Clean and format conversations into documents; returns (docs, harness conversations dropped)."""
    docs, dropped = [], 0
    for turns in convs:
        first_user = next((t for r, t in turns if r == "user" and t.strip()), "")
        if first_user.lstrip().startswith(HARNESS_CONVERSATIONS):
            dropped += 1
            continue
        if opts["no_thinking"]:
            turns = [t for t in turns if t[0] != "thinking"]
        turns = [(r, clean_turn(r, t, opts["max_chars"], opts["max_tool_chars"])) for r, t in turns]
        if not opts["keep_repeats"]:
            turns = drop_repeats(turns)
        turns = merge_turns(turns)
        if sum(r == "user" for r, _ in turns) and sum(r != "user" for r, _ in turns):
            docs.append(format_conversation(turns))
    return docs, dropped


def _chat_task(source: str, kind: str, arg, tools: bool, opts: dict):
    """Load one slice of one chat source and format it, in a worker process (only docs come back)."""
    if kind == "claude_code_files":
        convs = [S.load_claude_code_file(p, allow_sidechain=sub, tools=tools) for p, sub in arg]
    elif kind == "codex_files":
        convs = S.load_codex(tools=tools, paths=arg)
    elif kind == "claude_jsonl":
        convs = S.load_claude_jsonl_glob(arg, tools=tools)
    elif kind == "opencode":
        convs = S.load_opencode(arg)
    elif kind == "antigravity":
        convs = S.load_antigravity(arg)
    elif kind == "chatgpt":
        convs = S.load_chatgpt(arg)
    elif kind == "claude_ai":
        convs = S.load_claude_ai(arg)
    else:
        raise ValueError(kind)
    docs, dropped = format_chat(convs, opts)
    return source, len(convs), docs, dropped


def _chunks(items: list, n: int) -> list[list]:
    return [items[i : i + n] for i in range(0, len(items), n)] if items else []


def chat_tasks(args) -> list[tuple]:
    """Chat sources split into slices that can run in parallel."""
    opts = {"no_thinking": args.no_thinking, "max_chars": args.max_chars, "max_tool_chars": args.max_tool_chars,
            "keep_repeats": args.keep_repeats}
    t = []
    # --claude-code / --codex repeat (live dirs + ~/llm-chat-archive/*): a session file seen in an earlier dir is
    # skipped, so archives that overlap the live folders don't double-count conversations
    seen = set()
    def fresh(paths, key):
        out = [p for p in paths if os.path.basename(key(p)) not in seen]
        seen.update(os.path.basename(key(p)) for p in out)
        return out
    for d in args.claude_code or []:
        files = fresh(S.claude_code_files(d, subagents=not args.no_subagents), key=lambda f: f[0])
        for part in _chunks(files, 40):
            t.append(("claude_code", "claude_code_files", part))
    for g in args.claude_jsonl or []:
        t.append(("claude_jsonl", "claude_jsonl", g))
    for d in args.codex or []:
        for part in _chunks(fresh(S.codex_files(d), key=lambda f: f), 40):
            t.append(("codex", "codex_files", part))
    if args.opencode:
        t.append(("opencode", "opencode", args.opencode))
    if args.antigravity:
        t.append(("antigravity", "antigravity", args.antigravity))
    for f in args.chatgpt or []:
        t.append(("chatgpt", "chatgpt", f))
    for f in args.claude_ai or []:
        t.append(("claude_ai", "claude_ai", f))
    return [(_chat_task, (src, kind, arg, args.tools, opts)) for src, kind, arg in t]


def collect_chat_results(futures, args) -> tuple[list[str], dict]:
    stats: dict[str, int] = {}
    chat, seen = [], set()

    def keep(doc):
        h = hashlib.sha1(doc.encode()).hexdigest()
        if h not in seen:  # resumed/forked/exported sessions duplicate whole transcripts
            seen.add(h)
            chat.append(doc)

    for fut in futures:  # submission order: same result however the jobs were scheduled
        source, n, docs, dropped = fut.result()
        stats[source] = stats.get(source, 0) + n
        if dropped:
            stats["dropped_harness_conversations"] = stats.get("dropped_harness_conversations", 0) + dropped
        for d in docs:
            keep(d)
    texts = list(S.load_antigravity_docs(args.antigravity)) if args.antigravity else []
    stats["antigravity_docs"] = len(texts)
    for d in args.text or []:
        texts += S.load_text_dir(d)
    for t in texts:
        t = clean(t, 0)
        if t:
            keep(t + EOT)
    return chat, stats


# ---------------------------------------------------------------- tokenize


def tokenizer_weights(names, spec: str | None = None) -> dict[str, float]:
    """Equal character shares by default. Explicit mixes must account for every stream."""
    names = sorted(names)
    if not names:
        raise ValueError("No training streams available for the tokenizer")
    if spec is None:
        return {name: 1 / len(names) for name in names}
    if spec.startswith("@"):
        with open(spec[1:], "rb") as f:
            spec = tomllib.load(f)["base"]["target"]
    weights = {}
    for item in spec.split(","):
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or key in weights:
            raise ValueError(f"Malformed or duplicate tokenizer weight: {item!r}")
        weights[key] = float(raw)
    if set(weights) != set(names):
        raise ValueError(f"Tokenizer mix must name each stream exactly once: {names}. Use 0 to exclude.")
    total = sum(weights.values())
    if not np.isfinite(total) or total <= 0 or min(weights.values()) < 0:
        raise ValueError("Tokenizer weights must be finite, nonnegative and have a positive sum")
    return {name: weights[name] / total for name in names}


def tokenizer_samples(streams, max_chars: int, weights: dict[str, float]) -> dict[str, list[str]]:
    """Take a strict character budget from shuffled text iterators, without replacement.

    Redistribute exhausted streams' quotas proportionally. Keep the unused tail of a partial
    chunk in case that stream is allocated more text in the next round.
    """
    if max_chars < 1:
        raise ValueError("Tokenizer character budget must be positive")
    active = {g: iter(streams[g]) for g in sorted(weights) if weights[g] > 0}
    result = {g: [] for g in weights}
    remaining = max_chars
    while active and remaining:
        shares = {g: Fraction(str(weights[g])) for g in active}
        total = sum(shares.values())
        exact = {g: remaining * w / total for g, w in shares.items()}
        quota = {g: int(v) for g, v in exact.items()}
        # Largest remainders, with stream name as deterministic tie-break.
        for g in sorted(active, key=lambda k: quota[k] - exact[k])[:remaining - sum(quota.values())]:
            quota[g] += 1
        for g, need in quota.items():
            while need:
                doc = next(active[g], None)
                if doc is None:
                    del active[g]
                    break
                if not doc:
                    continue
                if len(doc) > need:
                    active[g] = chain((doc[need:],), active[g])
                    doc = doc[:need]
                result[g].append(doc)
                need -= len(doc)
                remaining -= len(doc)
    return result


def _shuffled_text(docs, seed: int, stream: str, chunk: int = 16384):
    # A multi-megabyte session should not monopolize a small sample. Shuffle spans, preserving
    # document boundaries. These cuts affect only BPE fitting, never the emitted model sequences.
    spans = [(i, pos) for i, d in enumerate(docs) for pos in range(0, len(d), chunk)]
    random.Random(f"{seed}:{stream}").shuffle(spans)
    for i, pos in spans:
        yield docs[i][pos:pos + chunk]


def tokenizer_sample(groups: dict[str, list[str]], max_chars: int, seed: int,
                     mix: str | None = None, report: dict | None = None) -> list[str]:
    streams = {g: _shuffled_text(docs, seed, g) for g, docs in groups.items() if docs}
    weights = tokenizer_weights(streams, mix)
    samples = tokenizer_samples(streams, max_chars, weights)
    if report is not None:
        report.update(seed=seed, max_chars=max_chars, weights=weights,
                      chars={g: sum(map(len, docs)) for g, docs in samples.items()})
    return list(chain.from_iterable(samples.values()))


def new_tokenizer(version: str = "v2", vocab_size: int = 8192):
    """An untrained BPE tokenizer plus its trainer. v1: plain byte-level BPE (GPT-2 style pre-split).
    v2: NFC + the V2_SPLIT pre-split above + 32 reserved special tokens."""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    specials = list(SPECIAL_TOKENS)
    if version == "v1":
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    else:
        tok.normalizer = normalizers.NFC()
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(V2_SPLIT), behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        specials += RESERVED_TOKENS
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=specials, show_progress=True,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    return tok, trainer


def train_tokenizer(groups: dict[str, list[str]], vocab_size: int, max_chars: int, seed: int,
                    version: str = "v2", mix: str | None = None, report: dict | None = None):
    tok, trainer = new_tokenizer(version, vocab_size)
    tok.train_from_iterator(tokenizer_sample(groups, max_chars, seed, mix, report), trainer=trainer)
    return tok


def write_tokens(tok, docs: list[str], path: str, chunk: int = 512) -> int:
    """Encode in chunks and append to disk so big code corpora don't need a giant Python list."""
    n = 0
    with open(path, "wb") as f:
        for i in range(0, len(docs), chunk):
            arrs = [np.asarray(e.ids, dtype=np.uint16) for e in tok.encode_batch(docs[i : i + chunk])]
            if arrs:
                a = np.concatenate(arrs)
                f.write(a.tobytes())
                n += len(a)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--claude-code", nargs="?", action="append", const=DEFAULTS["claude_code"], metavar="DIR")
    ap.add_argument("--no-subagents", action="store_true", help="skip Claude Code subagent transcripts")
    ap.add_argument("--no-thinking", action="store_true", help="drop model thinking/reasoning text")
    ap.add_argument("--keep-repeats", action="store_true",
                    help="don't drop repeated reasoning headings / back-to-back duplicate lines (see drop_repeats)")
    ap.add_argument("--tools", action="store_true",
                    help="keep tool calls and their output (Claude Code + Codex) as <|tool_call|> / <|tool|> blocks")
    ap.add_argument("--max-tool-chars", type=int, default=1200,
                    help="clip tool results only (head + tail, 0 disables). Tool calls stay complete.")
    ap.add_argument("--tokenizer", choices=("v1", "v2"), default="v2", help="v1 = original byte-level BPE")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4, help="parallel repo/history jobs")
    ap.add_argument("--no-chat", action="store_true", help="no chat sources (e.g. collecting public repos on another Mac)")
    ap.add_argument("--collect-only", metavar="DIR",
                    help="write collected docs as DIR/<stream>.jsonl + stats.json and stop (no tokenizer/encoding)")
    ap.add_argument("--add-docs", action="append", metavar="DIR", help="merge streams from a --collect-only DIR")
    ap.add_argument("--claude-jsonl", action="append", metavar="GLOB")
    ap.add_argument("--codex", nargs="?", action="append", const=DEFAULTS["codex"], metavar="DIR")
    ap.add_argument("--opencode", nargs="?", const=DEFAULTS["opencode"], metavar="DB")
    ap.add_argument("--antigravity", nargs="?", const=DEFAULTS["antigravity"], metavar="DIR")
    ap.add_argument("--chatgpt", action="append", metavar="FILE")
    ap.add_argument("--claude-ai", action="append", metavar="FILE")
    ap.add_argument("--text", action="append", metavar="DIR")
    ap.add_argument("--code", action="append", metavar="[STREAM=]REPO",
                    help="git repo's source files; STREAM names a separate stream (default: code), e.g. lean=~/corpora/lean4")
    ap.add_argument("--history", action="append", metavar="[STREAM=]REPO",
                    help="git log as <|commit|> message + diff docs (default stream: history)")
    ap.add_argument("--history-commits", type=int, default=3000)
    ap.add_argument("--max-diff-chars", type=int, default=3000, help="clip each commit's diff (keeps head + tail)")
    ap.add_argument("--max-repo-chars", type=int, default=40_000_000, help="random file subset per --code repo (0 = all)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-chars", type=int, default=4000, help="truncate non-tool chat messages (pasted logs etc.)")
    ap.add_argument("--max-file-bytes", type=int, default=256_000, help="skip code files larger than this")
    ap.add_argument("--tokenizer-chars", type=int, default=80_000_000, help="text budget for training the BPE")
    ap.add_argument("--tokenizer-mix", help="BPE training character shares, e.g. chat=0.7,code=0.3 or "
                    "@mixes.toml for [base].target. Defaults to equal shares per nonempty train stream.")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    chat_flags = ("claude_code", "claude_jsonl", "codex", "opencode", "antigravity", "chatgpt", "claude_ai", "text")
    if not args.no_chat and not any(getattr(args, k) for k in chat_flags):
        for k, v in DEFAULTS.items():
            setattr(args, k, [v] if k in ("claude_code", "codex") else v)
        # Include older transcripts saved in chat archives.
        args.codex.append("~/.codex/archived_sessions")
        for root in CHAT_ARCHIVES:
            args.claude_code += sorted(glob.glob(os.path.expanduser(root + "/*/claude-projects")))
            args.codex += sorted(glob.glob(os.path.expanduser(root + "/*/codex-sessions")))
        print("no chat source given; using all local sources: " + ", ".join(DEFAULTS) + " and archives")

    groups, stats = collect(args)
    if not any(groups.values()):
        raise SystemExit("nothing found")
    if args.collect_only:
        os.makedirs(args.collect_only, exist_ok=True)
        for name, docs in groups.items():
            if docs:
                with open(os.path.join(args.collect_only, f"{name}.jsonl"), "w") as f:
                    for doc in docs:
                        f.write(json.dumps(doc) + "\n")
        json.dump(stats, open(os.path.join(args.collect_only, "stats.json"), "w"), indent=2)
        print(f"collected -> {args.collect_only}: " + ", ".join(f"{k} {len(v):,}" for k, v in groups.items() if v))
        return
    for name, docs in groups.items():
        print(f"{name}: {len(docs)} documents, {sum(map(len, docs)) / 1e6:.1f}M chars")

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    splits = {}
    for name, docs in groups.items():
        if not docs:
            continue
        rng.shuffle(docs)
        n_val = max(1, int(len(docs) * args.val_frac))
        splits[name] = {"val": docs[:n_val], "train": docs[n_val:]}

    # --add-docs and overlapping code repositories may repeat a held-out document in train.
    # Exclude exact matches across all streams, respecting the v2 tokenizer's normalization.
    def fingerprint(doc):
        text = unicodedata.normalize("NFC", doc) if args.tokenizer == "v2" else doc
        return hashlib.sha256(text.encode()).digest()

    heldout = {fingerprint(d) for sp in splits.values() for d in sp["val"]}
    stats["excluded_train_docs"] = {}
    for name, sp in splits.items():
        n = len(sp["train"])
        sp["train"] = [d for d in sp["train"] if fingerprint(d) not in heldout]
        stats["excluded_train_docs"][name] = n - len(sp["train"])
        if not sp["train"]:
            raise SystemExit(f"No disjoint training documents for stream {name}. Add more distinct documents.")
        with open(os.path.join(args.out, f"sample_{name}.txt"), "w") as f:
            remaining = 20_000
            for doc in sp["train"]:
                f.write(doc[:remaining])
                remaining -= len(doc)
                if remaining <= 0:
                    break

    train_docs = {k: sp["train"] for k, sp in splits.items()}
    stats["tokenizer_sample"] = {}
    tok = train_tokenizer(train_docs, args.vocab_size, args.tokenizer_chars, args.seed, args.tokenizer,
                          args.tokenizer_mix, stats["tokenizer_sample"])
    tok.save(os.path.join(args.out, "tokenizer.json"))
    assert tok.get_vocab_size() <= 65535

    stats["groups"] = {}
    for name, sp in splits.items():
        g = {}
        for split, docs in sp.items():
            g[f"{split}_tokens"] = write_tokens(tok, docs, os.path.join(args.out, f"{split}_{name}.bin"))
        stats["groups"][name] = g
        print(f"{name}: train {g['train_tokens']:,} tokens, val {g['val_tokens']:,} tokens")
    stats["vocab_size"] = tok.get_vocab_size()
    stats["tokenizer"] = args.tokenizer
    stats["tools"] = args.tools
    json.dump(stats, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- per-token roles (loss weighting, metrics)

ROLE_NAMES = ("other", "user", "assistant", "tool_call", "tool_result")


def role_ids(ids: np.ndarray, tok) -> np.ndarray:
    """Role of every token in a stream, from the control tokens before it (vectorized forward-fill):
    0 other/doc/code, 1 user, 2 assistant text + thinking, 3 tool call, 4 tool output."""
    marks = {USER: 1, ASSISTANT: 2, THINK: 2, END_THINK: 2, TOOL_CALL: 3, END_TOOL_CALL: 2, TOOL: 4,
             END: 0, EOT: 0, FILE: 0, COMMIT: 0}
    lut = np.full(65536, -1, dtype=np.int16)
    for t, r in marks.items():
        i = tok.token_to_id(t)
        if i is not None:
            lut[i] = r
    m = lut[np.asarray(ids)]
    pos = np.where(m >= 0, np.arange(len(m)), -1)
    np.maximum.accumulate(pos, out=pos)
    roles = np.where(pos >= 0, m[np.maximum(pos, 0)], 0).astype(np.uint8)
    roles[m >= 0] = 0  # the control tokens themselves count as "other"
    return roles
