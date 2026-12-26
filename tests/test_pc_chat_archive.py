from pathlib import Path
import shutil
import stat
import subprocess
import zipfile

import pytest

import pc_chat_archive as pc


def test_chat_only_private_staging(tmp_path):
    archive, out = tmp_path / "a.zip", tmp_path / "out"
    out.mkdir()
    valid = [
        "Claude-Code/projects/app/one.jsonl",
        "Claude-Code/projects/app/session/subagents/two.jsonl",
        "Codex/sessions/2026/12/25/session.jsonl",
        "Gemini-Antigravity/conversations/id.db",
        "Gemini-Antigravity/brain/id/.system_generated/logs/transcript.jsonl",
        "Gemini-Antigravity/brain/id/.system_generated/logs/transcript_full.jsonl",
    ]
    with zipfile.ZipFile(archive, "w") as z:
        for name in valid:
            z.writestr(name, b"{}")
        link = zipfile.ZipInfo("Claude-Code/projects/app/link.jsonl")
        link.external_attr = (stat.S_IFLNK | 0o755) << 16
        for bad in (link, "Claude-Code/projects/../bad.jsonl", "Gemini-Antigravity/conversations/id.pb",
                    "/Codex/sessions/2026/12/25/bad.jsonl", "Codex/sessions/2026/12/25/bad\\x.jsonl",
                    "Claude-Code/projects/app/extra.json"):
            z.writestr(bad, b"secret")
    assert pc.stage(archive, out) == dict(claude=2, codex=1, gemini_db=1, gemini_log=2,
                                          skipped=6, bytes=12)
    assert out.stat().st_mode & 0o777 == 0o700
    assert set(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == set(valid)
    for name in valid:
        assert (out / name).read_bytes() == b"{}"
        assert (out / name).stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="empty"):
        pc.stage(archive, out)


@pytest.mark.skipif(not shutil.which("zstd"), reason="zstd required")
def test_compressed_codex_and_expansion_limit(tmp_path, monkeypatch):
    archive = tmp_path / "a.zip"
    data = b"{}\n" * 5000
    path = Path("Codex/sessions/2026/11/02/session.jsonl")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(str(path) + ".zst", subprocess.check_output(["zstd", "-qc"], input=data))
    assert pc.stage(archive, tmp_path / "ok") == dict(codex=1, zstd=1, bytes=len(data))
    assert (tmp_path / "ok" / path).read_bytes() == data
    monkeypatch.setattr(pc, "MAX_TOTAL", 100)
    with pytest.raises(ValueError, match="budget"):
        pc.stage(archive, tmp_path / "over")
    assert not (tmp_path / "over").exists()


def test_crc_error_does_not_publish(tmp_path):
    archive, out = tmp_path / "a.zip", tmp_path / "out"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("Claude-Code/projects/test/1.jsonl", b"test-data")
    archive.write_bytes(archive.read_bytes().replace(b"test-data", b"test-bork"))
    with pytest.raises(zipfile.BadZipFile):
        pc.stage(archive, out)
    assert not out.exists()
