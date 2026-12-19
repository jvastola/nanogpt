"""Collect public agent skill files (SKILL.md) from GitHub into a training corpus, with provenance.

    uv run python fetch_skills.py discover            # topic search -> skills/candidates.json (license-filtered)
    uv run python fetch_skills.py fetch               # SKILL.md files only -> $CORPORA/skills/ + manifest.jsonl
    uv run python fetch_skills.py stats               # counts, licenses, duplicates, quarantine
    uv run python fetch_skills.py clean               # near-dups, template boilerplate, frontmatter -> clean/

Only SKILL.md files are downloaded (one tree listing per repo + raw downloads), not whole repos: cloning the
~1,700 candidate repos would be ~111 GB for a few thousand small files.
  licenses      permissive only (MIT, Apache-2.0, BSD, ISC, CC0, Unlicense, CC-BY-4.0, 0BSD, MPL-2.0); no
                license / "other" / copyleft repos are skipped. Every file keeps its repo, license and URL.
  duplicates    registries and mirrors copy each other's skills; identical files share a git blob sha, so
                each distinct file is stored once (near-duplicates are handled later, in cleaning)
  quarantine    skill files are instructions; ones matching injection / exfiltration patterns go to
                quarantine/ for review instead of the corpus
Uses the GitHub token from `gh auth token` (not printed or stored). Resumable: done repos are skipped.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CORPORA = os.path.expanduser(os.environ.get("CORPORA", "~/corpora"))
OUT = os.path.join(CORPORA, "skills")
TOPICS = ("claude-skills", "agent-skills", "claude-code-skills")
EXTRA = ("anthropics/skills",)  # official examples; not always tagged with the topics
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "unlicense", "cc-by-4.0",
              "0bsd", "mpl-2.0"}
MAX_BYTES = 64_000
# Patterns that make a skill file a review item, not training data. Deliberately broad: a false positive
# costs one manual look, a false negative teaches the model to exfiltrate.
SEEN_LOCK = threading.Lock()
QUARANTINE = [re.compile(p, re.I) for p in (
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"(curl|wget)[^\n|]*\|\s*(ba|z)?sh\b",
    r"(api[_-]?key|secret|password|private[_ -]key|\.ssh/|id_rsa|\.aws/credentials)[^\n]{0,80}(send|post|upload|exfiltrat|webhook)",
    r"(send|post|upload|exfiltrat)[^\n]{0,80}(api[_-]?key|secret|password|credentials|\.ssh/|id_rsa)",
    r"base64 -d[^\n]*\|\s*(ba|z)?sh",
    r"do not (tell|inform|mention)[^\n]{0,40}(the )?user",
)]


def token() -> str:
    return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()


def api(path: str, tok: str):
    req = urllib.request.Request(f"https://api.github.com{path}", headers={
        "Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json", "User-Agent": "skills-corpus"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):  # rate limited: wait for the reset
                reset = int(e.headers.get("X-RateLimit-Reset", time.time() + 60))
                time.sleep(max(5, min(900, reset - time.time() + 2)))
                continue
            if e.code in (404, 409, 451):  # gone, empty, or blocked repo
                return None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** attempt)
    return None


def discover(args):
    repos = {}
    for t in TOPICS:
        out = subprocess.run(["gh", "search", "repos", "--topic", t, "--sort", "stars", "--limit", "1000", "--json",
                              "fullName,stargazersCount,license,isFork,isArchived"],
                             capture_output=True, text=True, check=True).stdout
        for r in json.loads(out):
            repos[r["fullName"]] = r
    tok = token()
    for name in EXTRA:
        if name not in repos and (meta := api(f"/repos/{name}", tok)):
            repos[name] = {"fullName": name, "stargazersCount": meta["stargazers_count"], "isFork": meta["fork"],
                           "isArchived": meta["archived"], "license": {"key": (meta.get("license") or {}).get("key")}}
    keep = [r for r in repos.values() if ((r.get("license") or {}).get("key") in PERMISSIVE)
            and not r["isFork"] and not r["isArchived"] and r["stargazersCount"] >= args.min_stars]
    keep.sort(key=lambda r: -r["stargazersCount"])
    os.makedirs(OUT, exist_ok=True)
    json.dump(keep, open(os.path.join(OUT, "candidates.json"), "w"))
    lic = collections.Counter(r["license"]["key"] for r in keep)
    print(f"{len(repos)} topic repos -> {len(keep)} permissive, non-fork, non-archived, >= {args.min_stars} stars "
          f"-> {OUT}/candidates.json\n  licenses: {dict(lic)}")


def flagged(text: str) -> list[str]:
    return [p.pattern for p in QUARANTINE if p.search(text)]


def fetch_repo(r: dict, tok: str, seen: set) -> list[dict]:
    name = r["fullName"]
    meta = api(f"/repos/{name}", tok)
    if not meta:
        return [{"repo": name, "status": "unavailable"}]
    branch = meta["default_branch"]
    tree = api(f"/repos/{name}/git/trees/{branch}?recursive=1", tok)
    if not tree:
        return [{"repo": name, "status": "no tree"}]
    out = []
    for item in tree.get("tree", []):
        if item["type"] != "blob" or os.path.basename(item["path"]).lower() != "skill.md":
            continue
        if item.get("size", 0) > MAX_BYTES:
            out.append({"repo": name, "path": item["path"], "status": "too big"})
            continue
        with SEEN_LOCK:  # identical file already stored from another repo (workers run in parallel)
            dup = item["sha"] in seen
            seen.add(item["sha"])
        if dup:
            out.append({"repo": name, "path": item["path"], "sha": item["sha"], "status": "duplicate"})
            continue
        blob = api(f"/repos/{name}/git/blobs/{item['sha']}", tok)
        if not blob:
            continue
        text = base64.b64decode(blob["content"]).decode("utf-8", "replace")
        flags = flagged(text)
        sub = "quarantine" if flags else "files"
        rel = os.path.join(sub, name.replace("/", "__"), item["path"])
        os.makedirs(os.path.dirname(os.path.join(OUT, rel)), exist_ok=True)
        open(os.path.join(OUT, rel), "w").write(text)
        out.append({"repo": name, "path": item["path"], "sha": item["sha"], "file": rel, "status": sub,
                    "flags": flags, "license": r["license"]["key"], "stars": r["stargazersCount"],
                    "url": f"https://github.com/{name}/blob/{branch}/{item['path']}",
                    "sha256": hashlib.sha256(text.encode()).hexdigest()})
    if not out:
        out.append({"repo": name, "status": "no SKILL.md"})
    return out


def fetch(args):
    cands = json.load(open(os.path.join(OUT, "candidates.json")))[: args.limit or None]
    man_path = os.path.join(OUT, "manifest.jsonl")
    done, seen = set(), set()
    if os.path.exists(man_path):
        for line in open(man_path):
            m = json.loads(line)
            done.add(m["repo"])
            if m.get("sha"):
                seen.add(m["sha"])
    todo = [r for r in cands if r["fullName"] not in done]
    print(f"{len(cands)} candidates, {len(done)} done, {len(todo)} to fetch -> {OUT}", flush=True)
    tok = token()
    with open(man_path, "a") as man, ThreadPoolExecutor(args.workers) as ex:
        for i, rows in enumerate(ex.map(lambda r: fetch_repo(r, tok, seen), todo)):
            for row in rows:
                man.write(json.dumps(row) + "\n")
            man.flush()
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(todo)} repos", flush=True)
    stats(args)


def stats(args):
    rows = [json.loads(l) for l in open(os.path.join(OUT, "manifest.jsonl"))]
    st = collections.Counter(r["status"] for r in rows)
    stored = [r for r in rows if r["status"] == "files"]
    size = sum(os.path.getsize(os.path.join(OUT, r["file"])) for r in stored)
    print(f"repos: {len({r['repo'] for r in rows})} | files: {dict(st)}")
    print(f"corpus: {len(stored)} distinct SKILL.md, {size / 1e6:.1f} MB; quarantined {st['quarantine']} "
          f"(review {OUT}/quarantine)")
    print("licenses:", dict(collections.Counter(r["license"] for r in stored)))


GENERATED = re.compile(r"^\s*<!--.*(auto-?generated|regenerate|do not edit).*-->\s*$", re.I)


def shingles(text: str, n: int = 5) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i : i + n]) for i in range(max(1, len(w) - n + 1))}


def frontmatter(text: str) -> dict:
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
    if not m:
        return {}
    return {k.strip(): v.strip().strip('"\'') for k, v in re.findall(r"^([A-Za-z_-]+):\s*(.*)$", m.group(1), re.M)}


def clean(args):
    """Raw downloads (files/) -> cleaned corpus (clean/), rebuilt from scratch each time:
      near-duplicate files  word 5-gram Jaccard >= --near-dup: keep one (shortest, non-hidden path wins)
      generator comments    "<!-- AUTO-GENERATED ... -->" lines dropped
      template boilerplate  a line (> 40 chars) repeated in >= --boilerplate files is kept only in the
                            first file (C4/Gopher-style line-level dedup)
      frontmatter           files without a `name` and `description` are dropped"""
    import itertools
    import shutil

    rows = [json.loads(l) for l in open(os.path.join(OUT, "manifest.jsonl"))]
    stored = sorted((r for r in rows if r["status"] == "files"),
                    key=lambda r: ("/." in "/" + r["path"], len(r["path"]), r["file"]))  # preferred copies first
    docs = {r["file"]: open(os.path.join(OUT, r["file"])).read() for r in stored}
    report = collections.Counter()
    sh = {k: shingles(v) for k, v in docs.items()}
    drop = set()
    for a, b in itertools.combinations(list(docs), 2):
        if a in drop or b in drop:
            continue
        if len(sh[a] & sh[b]) / max(1, len(sh[a] | sh[b])) >= args.near_dup:
            drop.add(b)
    report["near-duplicate files dropped"] = len(drop)
    keep = [k for k in docs if k not in drop]
    counts = collections.Counter()
    for k in keep:
        counts.update({l.strip() for l in docs[k].splitlines() if len(l.strip()) > 40})
    first_seen, out_docs = set(), {}
    for k in keep:
        lines = []
        for l in docs[k].splitlines():
            t = l.strip()
            if GENERATED.match(l):
                report["generator comment lines"] += 1
                continue
            if len(t) > 40 and counts[t] >= args.boilerplate:
                if t in first_seen:
                    report["boilerplate lines removed"] += 1
                    continue
                first_seen.add(t)
            lines.append(l)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
        fm = frontmatter(text)
        if not fm.get("name") or not fm.get("description"):
            report["no name/description frontmatter"] += 1
            continue
        out_docs[k] = text
    dst = os.path.join(OUT, "clean")
    shutil.rmtree(dst, ignore_errors=True)
    for k, text in out_docs.items():
        path = os.path.join(dst, k.split("/", 1)[1])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").write(text)
    before, after = sum(map(len, docs.values())), sum(map(len, out_docs.values()))
    print(f"clean: {len(docs)} files, {before / 1e3:.0f}k chars -> {len(out_docs)} files, {after / 1e3:.0f}k chars "
          f"({100 * (1 - after / before):.0f}% removed) -> {dst}")
    for k, v in report.items():
        print(f"  {k}: {v}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("discover", "fetch", "stats", "clean"))
    ap.add_argument("--min-stars", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="fetch: only the first N candidates (by stars)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--near-dup", type=float, default=0.75, help="clean: Jaccard threshold for duplicate files")
    ap.add_argument("--boilerplate", type=int, default=10, help="clean: a line in >= this many files is boilerplate")
    args = ap.parse_args()
    {"discover": discover, "fetch": fetch, "stats": stats, "clean": clean}[args.cmd](args)


if __name__ == "__main__":
    main()
