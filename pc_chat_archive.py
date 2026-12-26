"""Stage supported PC chat files privately. Run with --zip ARCHIVE --out EMPTY_DIR."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import zipfile

GIB = 1024**3
MAX_FILE = 4 * GIB
MAX_TOTAL = 16 * GIB
ALLOWED = {
    "claude": re.compile(r"Claude-Code/projects/[^/]+/(?:[^/]+/subagents/)?[^/]+\.jsonl"),
    "codex": re.compile(r"Codex/sessions/[0-9]{4}/[0-9]{2}/[0-9]{2}/[^/]+\.jsonl(?:\.zst)?"),
    "gemini_db": re.compile(r"Gemini-Antigravity/conversations/[^/]+\.db"),
    "gemini_log": re.compile(
        r"Gemini-Antigravity/brain/[^/]+/\.system_generated/logs/transcript(?:_full)?\.jsonl"
    ),
}


def _member(info):
    name = info.orig_filename
    if info.is_dir() or name != info.filename or "\\" in name or ":" in name:
        return None
    if any(part in ("", ".", "..") for part in name.split("/")):
        return None
    if stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG) or info.external_attr & 16:
        return None
    return next((k for k, pattern in ALLOWED.items() if pattern.fullmatch(name)), None)


def _copy(src, dest, limit):
    n = 0
    while chunk := src.read(1024**2):
        n += len(chunk)
        if n > limit:
            raise ValueError("Archive exceeds extraction budget")
        dest.write(chunk)
    return n


def _unpack_zstd(src, dest, directory, limit):
    # Consume the whole zip member for the CRC check, then bound zstd output too.
    with tempfile.TemporaryFile(dir=directory) as packed:
        _copy(src, packed, MAX_FILE)
        packed.seek(0)
        with subprocess.Popen(
            ["zstd", "-qdc", "--memory=256MB"], stdin=packed, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                n = _copy(proc.stdout, dest, limit)
                if proc.wait():
                    raise ValueError("Cannot decode compressed Codex session")
                return n
            except BaseException:
                proc.kill()
                raise


def stage(archive: Path, out: Path):
    if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError("Destination must be new or an empty directory")
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    stats = Counter()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, zipfile.ZipFile(archive) as z:
        root = Path(tmp)
        for info in z.infolist():
            kind = _member(info)
            if kind is None:
                stats["skipped"] += 1
                continue
            if info.file_size > MAX_FILE or info.flag_bits & 1:
                raise ValueError("Oversized or password-protected chat entry")
            dest = root / info.filename.removesuffix(".zst")
            dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            limit = min(MAX_FILE, MAX_TOTAL - stats["bytes"])
            with z.open(info) as src, dest.open("xb") as f:
                dest.chmod(0o600)
                if info.filename.endswith(".zst"):
                    stats["bytes"] += _unpack_zstd(src, f, root, limit)
                    stats["zstd"] += 1
                else:
                    stats["bytes"] += _copy(src, f, limit)
            stats[kind] += 1
        if not stats["bytes"]:
            raise ValueError("No supported chat data in archive")
        root.rename(out)
    return dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(stage(args.zip, args.out), sort_keys=True))
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        raise SystemExit(f"Chat archive import failed ({type(exc).__name__})") from None
