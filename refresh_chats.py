"""Refresh the v3 chat stream from two Macs and a staged PC chat export.

The two phases keep the raw sources on their original disks. Only formatted
shards and the token files need to travel to the machine that trains the model.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import unicodedata

import numpy as np
from tokenizers import Tokenizer

import prepare as P
import sources as S

OPTS = dict(no_thinking=False, max_chars=4000, max_tool_chars=1200, keep_repeats=False)
BLOB = re.compile(r"[A-Za-z0-9+/=_-]{512,}")
EXTRA = re.compile(
    r"(?i)\b(?:github_pat_[a-z0-9_]{30,}|xox[baprs]-[a-z0-9-]{15,}|"
    r"Bearer[ \t]+[a-z0-9.~_+/=-]{16,}|(?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"password|client[_-]?secret)['\"]?\s*[:=]\s*['\"]?[a-z0-9_./+=~-]{12,})"
)
USER_TEXT = re.compile(re.escape(P.USER) + r"(.*?)" + re.escape(P.END), re.S)
CALL = re.compile(re.escape(P.TOOL_CALL) + r"(.*?)" + re.escape(P.END_TOOL_CALL), re.S)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_label(source):
    # Only collector-defined labels are public in aggregate reports and the private manifest.
    if re.fullmatch(r"(?:(?:mac|air)(?:_archive)?|mirror|pc)_(?:claude|codex)|pc_gemini|claude_export", source):
        return source
    return digest(source)


def complete(doc):
    return (doc.endswith(P.EOT) and doc.count(P.EOT) == 1
            and doc.count(P.TOOL_CALL) == doc.count(P.END_TOOL_CALL) == len(CALL.findall(doc))
            and not any(P.CLIP_MARKER.search(m[1]) for m in CALL.finditer(doc)))


def select(home, air, pc):
    """Identify sessions independently of mirror directory and compression."""
    choices = defaultdict(list)
    stats = Counter()
    library = air / "chat-sources.noindex"

    def add(kind, label, p, sub=False):
        if p.is_symlink() or not p.is_file() or p.name.startswith("._"):
            return
        name = p.name.removesuffix(".zst").removesuffix(".jsonl")
        parent = p.parent.parent.name if sub else name
        if kind == "codex" and re.search(r"-[a-fA-F0-9-]{36}$", name):
            name = parent = name[-36:]
        key = (kind, parent, name)
        st = p.stat()
        stats[label] += 1
        # Normal rollouts may have continued after the compressed snapshot.
        priority = (p.suffix != ".zst", st.st_size, not label.startswith("mirror"), st.st_mtime_ns)
        choices[key].append((priority, (kind, label, p, sub, digest(kind + "/" + parent))))

    def claude(label, root):
        for f, sub in S.claude_code_files(str(root)):
            add("claude", label, Path(f), sub)

    def codex(label, root):
        for p in sorted(root.rglob("*.jsonl*")):
            if p.name.endswith((".jsonl", ".jsonl.zst")):
                add("codex", label, p)

    for tag, root in (("mac", home), ("air", air)):
        claude(tag + "_claude", root / ".claude/projects")
        for sub in ("sessions", "archived_sessions"):
            codex(tag + "_codex", root / ".codex" / sub)
        for archive in P.CHAT_ARCHIVES:
            for saved in sorted((root / Path(archive).name).glob("*")):
                claude(tag + "_archive_claude", saved / "claude-projects")
                codex(tag + "_archive_codex", saved / "codex-sessions")
    for root in (library, *sorted((library / "archive").glob("*"))):
        claude("mirror_claude", root / "claude-projects")
        codex("mirror_codex", root / "codex-sessions")
    for root in (home / "Downloads", library / "session-exports"):
        for f in sorted(root.glob("session-export-*/**/*.jsonl")):
            add("claude", "claude_export", f, f.parent.name == "subagents")
    claude("pc_claude", pc / "Claude-Code/projects")
    codex("pc_codex", pc / "Codex/sessions")
    tasks = [max(group, key=lambda x: x[0])[1] for group in choices.values()]
    print("Source files", dict(stats), flush=True)
    print("Chosen sessions", dict(Counter(t[1] for t in tasks)), flush=True)
    return tasks, stats


@contextmanager
def plain(path):
    if path.suffix != ".zst":
        yield path
        return
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as f:
        subprocess.run(["zstd", "-qdc", "--memory=256MB", str(path)], check=True, stdout=f)
        yield Path(f.name)


def record(turns, source, family, work, parents=(), session=None):
    # Eliminate long inline media, then apply the project's role-aware cleanup.
    if not turns:
        return "empty"
    filtered = []
    for role, text in turns:
        if role == "user" and text.lstrip().startswith(("<app-context>", "<subagent_notification>")):
            continue
        filtered.append((role, EXTRA.sub("<REDACTED>", BLOB.sub("<BLOB>", text))))
    docs, harness = P.format_chat([filtered], OPTS)
    if not docs:
        return "harness" if harness else "no_dialogue"
    doc = docs[0]
    if not complete(doc):
        return "incomplete_call"
    record = dict(source=source, family=family, parents=parents, session=session, doc=doc)
    # One private intermediate per session. No raw paths or prompts in logs.
    key = digest(source + family + (session or "") + digest(doc))
    with (work / (key + ".json")).open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False)
    return "usable"


def collect_one(job):
    work, (kind, label, src, sub, family) = job
    parents = []
    with plain(src) as path:
        if kind == "claude":
            turns = S.load_claude_code_file(str(path), allow_sidechain=sub, tools=True)
        else:
            first = next(S._jsonl(str(path)), {}) or {}
            if first.get("type") == "session_meta":
                meta = first.get("payload") or {}
                origin = meta.get("source")
                spawn = origin.get("subagent") if isinstance(origin, dict) else None
                spawn = spawn.get("thread_spawn") if isinstance(spawn, dict) else None
                for parent in (meta.get("forked_from_id"),
                               spawn.get("parent_thread_id") if isinstance(spawn, dict) else None):
                    if isinstance(parent, str):
                        parents.append(digest("codex/" + parent))
            turns = S.load_codex(paths=[str(path)], tools=True)[0]
    # A Claude subagent shares the parent's split family but has its own session.
    session = digest(family + "/" + src.stem) if sub else family
    return label, record(turns, label, family, work, parents, session)


def collect(args):
    tasks, inventory = select(args.home, args.air_home, args.pc)
    out = args.work
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for i, (label, state) in enumerate(pool.map(collect_one, ((out, t) for t in tasks)), 1):
            counts[label][state] += 1
            if i % 100 == 0:
                print("Processed", i, "/", len(tasks), flush=True)
    for turns in S.load_antigravity(str(args.pc / "Gemini-Antigravity")):
        # This loader does not expose a stable session id. Enumeration order changes on import.
        state = record(turns, "pc_gemini", digest("pc_gemini/" + json.dumps(turns)), out)
        counts["pc_gemini"][state] += 1
    report = dict(files=inventory, sessions=counts, collapsed_copies=sum(inventory.values()) - len(tasks))
    (out / "counts.txt").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


def clean_legacy(doc):
    # v3 used role-aware redaction but predated the additional secret patterns.
    return EXTRA.sub("<REDACTED>", BLOB.sub("<BLOB>", doc))


def first_prompt(doc):
    match = USER_TEXT.search(doc)
    key = "prompt/" + " ".join(match[1].split()) if match else "plain/" + doc
    return digest(unicodedata.normalize("NFC", key))


def previous(base, tok):
    # Recover *actual* validation membership, independent of shard order. Verify
    # that membership by encoding the small validation slice with the v3 tokenizer.
    docs = [json.loads(line) for line in (base / "chat.jsonl").open()]
    random.Random(1337).shuffle(docs)
    val = np.fromfile(base / "val_chat.bin", dtype=np.uint16)
    cuts = np.flatnonzero(val == tok.token_to_id(P.EOT)) + 1
    start = 0
    for i, end in enumerate(cuts):
        if not np.array_equal(val[start:end], tok.encode(docs[i]).ids):
            raise ValueError("Base shard does not reproduce the v3 validation set")
        start = end
    if not len(cuts) or start != len(val):
        raise ValueError("Incomplete base validation stream")
    return [clean_legacy(doc) for doc in docs], len(cuts)


class Families:
    def __init__(self):
        self.parent = {}

    def root(self, x):
        link = self.parent
        while x in link:
            if link[x] in link:
                link[x] = link[link[x]]
            x = link[x]
        return x

    def join(self, x, y):
        x, y = self.root(x), self.root(y)
        if x != y:
            self.parent[max(x, y)] = min(x, y)


def repair_matches(old, fresh):
    """Identify a legacy clipped action transcript without trusting the opener alone.

    Require the same user sequence, no missing actions and substantial aligned evidence
    outside action payloads. Minor changes to output clipping or redaction are expected.
    Never apply this heuristic to a complete historical document.
    """
    if complete(old) or not complete(fresh) or old.count(P.TOOL_CALL) > fresh.count(P.TOOL_CALL):
        return False
    prompts = USER_TEXT.findall(old)
    if not prompts or prompts != USER_TEXT.findall(fresh)[:len(prompts)]:
        return False

    def evidence(doc):
        blocks = (s.strip() for s in CALL.sub("", doc).split(P.END))
        return [digest(b) for b in blocks if len(b) >= 32 and b.startswith((P.ASSISTANT, P.TOOL))]

    before, after = evidence(old), evidence(fresh)
    if len(after) < len(before) or len(set(before)) < 2:
        return False
    matches = [x for x, y in zip(before, after) if x == y]
    return (len(set(matches)) >= 2 and before[-1] == after[len(before) - 1]
            and 10 * len(matches) >= 9 * len(before))


def split_records(records, old, nval, *, provenance=None):
    """Ancestry, exact content and openers constrain splits. Only stronger evidence can replace text."""
    if not 0 <= nval <= len(old):
        raise ValueError("Invalid prior validation size")
    groups, counts = Families(), Counter()
    kept = {}
    by_prompt = defaultdict(list)
    if provenance is None:
        provenance = {}
    for record in records:
        doc, family = record["doc"], record["family"]
        if not complete(doc):
            raise ValueError("Incomplete fresh session")
        prompt = first_prompt(doc)
        groups.join(prompt, family)
        for parent in record["parents"]:
            groups.join(family, parent)
        key = digest(doc)
        if key in kept:
            counts["duplicate_formatted"] += 1
        else:
            source = source_label(record["source"])
            kept[key] = (source, prompt, doc)
            by_prompt[prompt].append(key)
            provenance[key] = dict(source=source,
                                   session_id=digest(record["session"]) if record.get("session") else None,
                                   family_id=digest(family), parent_ids=list(map(digest, record["parents"])),
                                   previous=[])
    counts["shared_fresh_openers"] = sum(len(keys) > 1 for keys in by_prompt.values())
    old_prompts = []
    for i, doc in enumerate(old):
        prompt = first_prompt(doc)
        old_prompts.append(prompt)
        key = digest(doc)
        prior = dict(document_sha256=key, split="val" if i < nval else "train")
        candidates = by_prompt.get(prompt, ())
        match = None
        if key in candidates:
            match, reason = key, "exact"
        elif candidates:
            if complete(doc):
                # Retiring an older prefix loses no completed turn. Distinct answers to
                # a generic opener remain separate, even if one looks more useful.
                prefix = doc.removesuffix(P.EOT)
                matches = [k for k in candidates if prefix and kept[k][2].startswith(prefix)]
                reason = "extension"
            else:
                matches = [k for k in candidates if repair_matches(doc, kept[k][2])]
                reason = "repair"
            if len(matches) == 1:
                match = matches[0]
        if match is not None:
            provenance[match]["previous"].append(dict(prior, match=reason))
            counts["previous_" + reason] += 1
            counts["previous_replaced"] += 1
            if i < nval:
                counts["previous_val_rebuilt"] += 1
            continue
        if not complete(doc):
            if i < nval:
                raise ValueError("Missing or ambiguous repair for a clipped validation session")
            counts["previous_incomplete_unmatched"] += 1
            continue
        # Retain older sources outside this refresh (OpenCode, docs and Gemini).
        if candidates:
            counts["previous_ambiguous_preserved"] += 1
        kept.setdefault(key, ("prior_chat", prompt, doc))
        info = provenance.setdefault(key, dict(source="prior_chat", session_id=None, family_id=None,
                                                parent_ids=[], previous=[]))
        info["previous"].append(dict(prior, match="preserved"))
        counts["previous_preserved"] += 1
    fresh = defaultdict(set)
    old_roots = {groups.root(p) for p in old_prompts}
    val = {groups.root(p) for p in old_prompts[:nval]}
    for source, prompt, doc in kept.values():
        root = groups.root(prompt)
        if root not in old_roots:
            fresh[source].add(root)
    rng = random.Random(1337)
    for source, keys in sorted(fresh.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        val.update(keys[:round(len(keys) * 0.05)])
    splits = {"train": [], "val": []}
    sources = {name: Counter() for name in splits}
    for key, (source, prompt, doc) in kept.items():
        root = groups.root(prompt)
        split = "val" if root in val else "train"
        provenance[key]["split_group"] = digest("split/" + root)
        if split == "val" and any(p["split"] == "train" for p in provenance[key]["previous"]):
            counts["previous_train_grouped_into_val"] += 1
        sources[split][source] += 1
        splits[split].append(doc)
    for docs in splits.values():
        rng.shuffle(docs)
    counts["previous_val_documents"] = nval
    counts["validation_families"] = len(val)
    counts["families"] = len({groups.root(p) for _, p, _ in kept.values()})
    return splits, {"merge": dict(counts), "source_docs": sources}


def write_split(tok, docs, dest, split, *, manifest, provenance, source_tokens):
    """Bound temporary encoding allocations for long tool-heavy transcripts."""
    path = dest / "data" / f"{split}_chat.bin"
    tokens = 0
    with path.open("xb") as f, (dest / "chat" / f"{split}.jsonl").open("x") as shard:
        for i in range(0, len(docs), 8):
            batch = docs[i:i + 8]
            for doc in batch:
                if not complete(doc):
                    raise ValueError("Incomplete action in merged chat")
                shard.write(json.dumps(doc, ensure_ascii=False) + "\n")
            for j, enc in enumerate(tok.encode_batch(batch)):
                ids = np.asarray(enc.ids, dtype=np.uint16)
                if ids[-1] != 0 or np.count_nonzero(ids == 0) != 1:
                    raise ValueError("Incorrect conversation boundary")
                key = digest(batch[j])
                entry = dict(provenance[key], document_sha256=key, split=split, index=i + j,
                             offset_tokens=tokens, tokens=len(ids))
                manifest.write(json.dumps(entry) + "\n")
                source_tokens[entry["source"]] += len(ids)
                ids.tofile(f)
                tokens += len(ids)
            if i % 200 == 0:
                print(split, i + len(batch), "/", len(docs), tokens, flush=True)
    return tokens


def build(args):
    import shutil
    from verify_training_data import verify

    base, work, out = args.base, args.work, args.out
    report = json.loads((work / "counts.txt").read_text())
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    if tok.get_vocab_size() > 65535 or tok.token_to_id(P.EOT) != 0:
        raise ValueError("Expected a uint16 tokenizer with EOT at zero")
    old, nval = previous(base, tok)
    records = (json.loads(p.read_bytes()) for p in sorted(work.glob("*.json")))
    provenance = {}
    splits, details = split_records(records, old, nval, provenance=provenance)
    del old
    report.update(details)
    print(json.dumps(details), flush=True)
    for source in ("pc_claude", "pc_codex", "mac_claude", "mac_codex"):
        if not sum(counts[source] for counts in report["source_docs"].values()):
            raise ValueError("No records from " + source)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    data = out / "data"
    data.mkdir()
    (out / "chat").mkdir()
    shutil.copyfile(base / "tokenizer.json", data / "tokenizer.json")
    meta = json.loads((base / "meta.json").read_bytes())
    meta = {k: meta[k] for k in ("groups", "vocab_size", "tokenizer", "code_files")}
    meta.update(tools=True, chat_documents=sum(map(len, splits.values())))
    report["source_tokens"] = {}
    with open(out / "provenance.jsonl", "x", opener=lambda p, flags: os.open(p, flags, 0o600)) as manifest:
        for split, docs in splits.items():
            source_tokens = Counter()
            meta["groups"]["chat"][split + "_tokens"] = write_split(
                tok, docs, out, split, manifest=manifest, provenance=provenance, source_tokens=source_tokens)
            report["source_tokens"][split] = source_tokens
            for name in meta["groups"].keys() - {"chat"}:
                f = f"{split}_{name}.bin"
                shutil.copyfile(base / f, data / f)
    (data / "meta.json").write_text(json.dumps(meta, indent=2))
    report["verification"] = verify(data, base, rebuilt_chat=True)
    report["chat_tokens"] = meta["groups"]["chat"]
    (out / "counts.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["verification"]), meta["groups"]["chat"])


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="phase", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--home", type=Path, default=Path.home())
    c.add_argument("--air-home", type=Path, required=True)
    c.add_argument("--pc", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--jobs", type=int, default=4)
    b = sub.add_parser("build")
    b.add_argument("--base", type=Path, required=True)
    b.add_argument("--work", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.phase == "collect":
        collect(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
