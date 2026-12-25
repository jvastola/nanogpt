"""Build and search the offline Nanochat guide using Python's SQLite FTS5."""

import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path


def _sections(root):
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "*.md"], cwd=root)
    docs = {Path(s) for s in tracked.decode().split("\0") if s}
    # Include the standalone machine guide even before it is staged.
    docs.add(Path("machine/README.md"))
    for rel in sorted(docs):
        if rel.parent not in (Path("."), Path("recipebook")) and rel != Path("machine/README.md"):
            continue
        path = root / rel
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            continue
        text = re.sub(r"(?<![\w:/])~?/[\w.~/\-*]+", "[local path]", path.read_text(encoding="utf-8"))
        lines = text.splitlines()
        first, title, fence = 0, path.stem, False
        for i, line in enumerate(lines):
            if line.lstrip().startswith("```"):
                fence = not fence
            if not fence and (heading := re.match(r"^#{1,6}\s+(.+)", line)):
                if i > first:
                    yield str(rel), first + 1, title, "\n".join(lines[first:i])
                first, title = i, heading[1]
        if lines:
            yield str(rel), first + 1, title, "\n".join(lines[first:])


def build_index(root: Path, db: Path) -> int:
    """Create a new index from the checkout. Git is only used at build time."""
    rows = list(_sections(root))
    db.touch(mode=0o600, exist_ok=False)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE VIRTUAL TABLE guide USING fts5(path UNINDEXED, line UNINDEXED, title, body)")
        conn.executemany("INSERT INTO guide VALUES(?,?,?,?)", rows)
    return len(rows)


def search(db: Path, query: str, limit=5):
    """Literal words only. Return source, line number, heading and matching passage."""
    words = dict.fromkeys(re.findall(r"[^\W_]+", query))
    terms = [f'"{w}"' for w in list(words)[:24]]
    if not terms:
        return []
    sql = """SELECT path, line, title, snippet(guide, 3, '', '', ' … ', 32)
             FROM guide WHERE guide MATCH ?
             ORDER BY bm25(guide, 0, 0, 4, 1), rowid LIMIT ?"""
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for operator in (" AND ", " OR "):
            rows = conn.execute(sql, (operator.join(terms), limit)).fetchall()
            if rows:
                return [(p, n, t, " ".join(body.split())[:320]) for p, n, t, body in rows]
    return []


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    db = root / "guide.sqlite"
    if sys.argv[1:] == ["--build"]:
        try:
            count = build_index(root, db)
        except FileExistsError:
            raise SystemExit("guide.sqlite already exists. Move it aside to build a fresh index.") from None
        print(f"Indexed {count} sections in guide.sqlite ({db.stat().st_size:,} bytes).")
        raise SystemExit(0)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python3 utility_search.py --build | search terms")
    if not db.is_file():
        raise SystemExit("Build the index with python3 utility_search.py --build first.")
    results = search(db, " ".join(sys.argv[1:]))
    for path, line, heading, excerpt in results:
        print(f"{path}:{line}  {heading}\n  {excerpt}\n")
    if not results:
        print("No matching sections.")
