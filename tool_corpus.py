"""Inventory training calls without exporting or executing commands, results or user text."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from tokenizers import Tokenizer

import prepare as P
from posttrain.build_sft import parse_call as unpack
from reader_tools import parse_call


# Names outside this vocabulary get stable, local, encounter-order aliases.
TOOLS = set("""
exec_command exec Bash apply_patch Read Edit write_stdin PowerShell wait Write js Grep
update_plan shell_command send_message TaskUpdate run view_image Monitor Agent spawn_agent
ToolSearch TaskCreate AskUserQuestion SendUserFile sleep SubagentHandback SendMessage Glob
list_agents TaskStop WebSearch wait_agent WebFetch MultiEdit Task TaskOutput NotebookEdit
TodoWrite Skill ExitPlanMode EnterPlanMode close_agent followup_task request_user_input
""".split())
KEYS = set("""
cmd command input args code description workdir working_directory timeout timeout_ms
max_output_tokens yield_time_ms sandbox_permissions path file_path pattern glob type
output_mode offset limit old_string new_string replace_all content session_id chars
plan message prompt query url command_id agent_type title head_limit
""".split())
SIGNALS = {
    "search": ("rg", "grep", "egrep", "fgrep", "select-string"),
    "read": ("cat", "sed", "head", "tail", "less", "get-content"),
    "list": ("ls", "find", "fd", "tree", "get-childitem"),
    "git": ("git",),
    "build_test": ("cargo", "pytest", "make", "cmake", "xcodebuild", "godot", "npm"),
    "edit": ("apply_patch",),
    "poll": ("write_stdin",),
}
WORDS = {word: group for group, words in SIGNALS.items() for word in words}
WORD = re.compile(r"(?<![\w-])(" + "|".join(WORDS) + r")(?=\s|$|\()", re.I | re.ASCII)
DIRECT = {"Read": "read", "Grep": "search", "Glob": "list", "write_stdin": "poll",
          "apply_patch": "edit", "Edit": "edit", "Write": "edit", "MultiEdit": "edit"}
WIDTHS = (256, 512, 1024, 2048, 4096)


def describe(text, aliases):
    """Only fixed labels can leave this function. Word matches include quoted examples."""
    call = unpack(text)["function"]
    name, args = call["name"], call["arguments"]
    if name not in TOOLS:
        prefix = "mcp" if name.startswith("mcp__") else "other"
        name = aliases.setdefault(name, f"{prefix}_{len(aliases) + 1:03}")
    signals = {DIRECT[name]} if name in DIRECT else set()
    if name in {"exec", "exec_command", "Bash", "shell_command", "PowerShell"}:
        command = args.get("cmd") or args.get("command") or args.get("input", "")
        signals.update(WORDS[m[1].lower()] for m in WORD.finditer(command))
    try:
        syntax, _ = parse_call(text)
    except ValueError:
        syntax = None
    fields = KEYS.intersection(args)
    if name == "Grep":
        fields.update(re.findall(r"^(-[niABC]): ", text, re.M))
    return name, sorted(fields), sorted(signals), syntax


@dataclass
class Block:
    role: str
    start: int
    end: int | None = None
    calls: list = field(default_factory=list)
    broken: bool = False


def documents(ids, tok, counts, chunk=1 << 20):
    """Token boundaries, carrying incomplete blocks and parallel calls across chunks."""
    tags = {tok.token_to_id(tag): tag for tag in
            (P.USER, P.ASSISTANT, P.TOOL, P.END, P.EOT, P.THINK, P.END_THINK,
             P.TOOL_CALL, P.END_TOOL_CALL)}
    if None in tags or len(tags) != 9:
        raise ValueError("Expected distinct training role markers")
    mask = np.zeros(65536, dtype=bool)
    mask[list(tags)] = True
    doc, block, opening, thinking = [], None, None, False
    for start in range(0, len(ids), chunk):
        part = ids[start:start + chunk]
        for i in np.flatnonzero(mask[part]).tolist():
            tag, pos = tags[part[i]], start + i
            if tag in (P.USER, P.ASSISTANT, P.TOOL, P.END, P.EOT):
                if block is not None:
                    if tag == P.END:
                        block.end = pos
                    block.broken |= opening is not None or thinking or tag != P.END
                    counts["broken_blocks"] += int(block.broken)
                elif tag == P.END:
                    counts["orphan_ends"] += 1
                block, opening, thinking = None, None, False
                if tag == P.EOT:
                    yield doc
                    doc = []
                elif tag != P.END:
                    block = Block(tag, pos)
                    doc.append(block)
                    counts["result_blocks"] += int(tag == P.TOOL)
            elif tag in (P.THINK, P.END_THINK):
                if block is not None:
                    block.broken |= block.role != P.ASSISTANT or thinking == (tag == P.THINK) or opening is not None
                    thinking = tag == P.THINK
                    opening = None
            else:
                counts["starts" if tag == P.TOOL_CALL else "ends"] += 1
                if block is None or block.role != P.ASSISTANT or thinking:
                    counts["out_of_role"] += 1
                    if block is not None:
                        block.broken = True
                elif tag == P.TOOL_CALL:
                    block.broken |= opening is not None
                    opening = pos
                elif opening is None:
                    block.broken = True
                else:
                    block.calls.append((opening, pos))
                    opening = None
    if doc:
        counts["missing_eot"] += 1
        if block is not None:
            block.broken = True
            counts["broken_blocks"] += 1
        yield doc


def adjacent(doc, i, decode):
    """No call IDs survive preparation. Never pair parallel calls by ordering."""
    block = doc[i]
    if block.broken:
        return "malformed", None, None
    if len(block.calls) > 1:
        return "parallel", None, None
    if i + 1 >= len(doc) or doc[i + 1].role != P.TOOL:
        return "missing", None, None
    result = doc[i + 1]
    following = doc[i + 2] if i + 2 < len(doc) else None
    if following and following.role == P.TOOL:
        return "multiple_results", None, None
    if result.broken:
        return "malformed", None, None
    text = decode(result.start + 1, result.end)
    if not text.strip():
        return "empty", None, None
    if not following or following.role != P.ASSISTANT or following.broken:
        following = None
    return ("clipped" if P.CLIP_MARKER.search(text) else "single"), result, following


def replay(run, ids, tokenizer_bytes):
    """Replay train.Batches.get's unaligned shuffle using lengths alone. No validation reads."""
    args, sig, mix = run["args"], run["data_signature"], run["mix"]
    unsupported = ("resume", "branch_from", "doc_aligned", "agent_windows", "chat_aligned",
                   "role_weights", "train_cap", "doremi_ref")
    if (run["start_iter"] or args["sampling"] != "shuffle" or any(args.get(k) for k in unsupported)
            or "chat" not in mix or run["numpy"] != np.__version__):
        raise ValueError("Need a fresh fixed-mix plain shuffle run with matching NumPy")
    width, batch = args["block_size"], args["batch_size"]
    steps, tail = divmod(run["segment_tokens"], width * batch)
    size, _, length = sig["files"]["train/chat"]
    if (tail or size != ids.nbytes or length != len(ids)
            or hashlib.sha256(tokenizer_bytes).hexdigest() != sig["tokenizer"]):
        raise ValueError("Check training token count, chat size and tokenizer")
    sizes = {g: (sig["files"]["train/" + g][2] - 1) // width for g in mix}
    picked = np.zeros(sizes["chat"], dtype=bool)
    orders, draws = {}, dict.fromkeys(mix, 0)
    rng = np.random.default_rng(args["seed"])
    for _ in range(steps):
        for g in rng.choice(list(mix), size=batch, p=list(mix.values())).tolist():
            index = draws[g] // width % sizes[g]
            if index == 0:
                orders[g] = rng.permutation(sizes[g])
            if g == "chat":
                picked[orders[g][index]] = True
            draws[g] += width
    if draws != run["tokens_drawn"]:
        raise ValueError("Replayed stream draws differ from the training record")
    return width, picked


def covered(selection, start, end):
    """Inclusive target span. A row starting at token i predicts i+1 through i+width."""
    width, picked = selection
    index = (start - 1) // width
    return 0 <= index < len(picked) and bool(picked[index]) and end <= (index + 1) * width


def inventory(ids, tok, *, selection=None, ledger=None, contains=None, chunk=1 << 20):
    """Emit a grep-friendly row per closed assistant call. Never write free-form fields."""
    boundaries, totals, statuses, signals, grammar = (Counter() for _ in range(5))
    tools, keys, fits = (defaultdict(Counter) for _ in range(3))
    aliases, sampled_blocks = {}, set()

    def decode(start, stop):
        return tok.decode(ids[start:stop].tolist(), skip_special_tokens=False)

    for number, doc in enumerate(documents(ids, tok, boundaries, chunk), 1):
        boundaries["documents"] += 1
        for i, block in enumerate(doc):
            if not block.calls:
                continue
            status, result, following = adjacent(doc, i, decode)
            for start, end in block.calls:
                boundaries["closed_calls"] += 1
                text = decode(start + 1, end)
                name, fields, hints, syntax = describe(text, aliases)
                if contains is not None and contains not in text:
                    continue
                row = dict(doc=number, block=i, tool=name, keys=fields, signals=hints,
                           result=status, tokens=end - start + 1, syntax=syntax)
                keys[name].update(fields)
                statuses[status] += 1
                signals.update(hints)
                if syntax:
                    grammar[syntax] += 1
                spans = {"call": end}
                if result:
                    spans["pair"] = result.end
                    row["pair_tokens"] = result.end - start + 1
                if following:
                    spans["continuation"] = following.end
                    row["next"] = "call" if following.calls else "assistant"
                counts = Counter(calls=1, tokens=row["tokens"])
                if set(hints).intersection(("search", "list", "read")):
                    counts["lookup_hint"] += 1
                if row.get("next") == "call":
                    counts["next_call"] += 1
                for label, last in spans.items():
                    if label != "call":
                        counts[label] += 1
                    for width in WIDTHS:
                        fits[width][label] += int(last - start + 1 <= width)
                    if selection:
                        row["sampled_" + label] = covered(selection, start, last)
                        counts["sampled_" + label] += int(row["sampled_" + label])
                if row.get("sampled_continuation"):
                    sampled_blocks.add((start - 1) // selection[0])
                    if following.calls:
                        counts["sampled_next_call"] += 1
                totals.update(counts)
                tools[name].update(counts)
                if ledger:
                    ledger.write(json.dumps(row, separators=(",", ":")) + "\n")
    return dict(chat_tokens=len(ids), filtered=contains is not None, boundaries=boundaries,
                totals=totals, results=statuses, signals=signals, reader_syntax=grammar,
                fits=fits, sampled_width=selection[0] if selection else None,
                distinct_continuation_blocks=len(sampled_blocks) if selection else None,
                tools={k: dict(**tools[k], keys=keys[k]) for k in
                       sorted(tools, key=lambda k: -tools[k]["calls"])})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, help="Optional plain shuffled training run.json")
    p.add_argument("--out", type=Path, help="New local directory for summary.json and calls.jsonl")
    p.add_argument("--contains", help="Case-sensitive literal inside the original call only")
    args = p.parse_args()
    ids = np.memmap(args.data / "train_chat.bin", dtype=np.uint16, mode="r")
    raw = (args.data / "tokenizer.json").read_bytes()
    tok = Tokenizer.from_str(raw.decode())
    run = json.loads(args.run.read_text()) if args.run else None
    selection = replay(run, ids, raw) if run else None

    def scan(ledger=None):
        report = inventory(ids, tok, selection=selection, ledger=ledger, contains=args.contains)
        if run:
            original_time = run["data_signature"]["files"]["train/chat"][1]
            report["replay"] = dict(chat_mtime_matches=Path(ids.filename).stat().st_mtime_ns == original_time,
                                    chat_draws=run["tokens_drawn"]["chat"],
                                    distinct_blocks=int(selection[1].sum()))
        return report

    if args.out:
        if args.out.exists():
            p.error("Choose a new --out directory to keep prior results intact")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            folder = Path(tmp)
            with (folder / "calls.jsonl").open("w") as ledger:
                report = scan(ledger)
            (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            folder.rename(args.out)
    else:
        report = scan()
    print(json.dumps({**report, "tools": {k: v["calls"] for k, v in report["tools"].items()}}, indent=2))


if __name__ == "__main__":
    main()
