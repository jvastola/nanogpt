import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from utility_search import build_index, search


def test_only_project_sections_with_literal_queries(tmp_path):
    root = tmp_path / "guide"
    root.mkdir()
    for folder in ("recipebook", "data-private", "machine", "recipebook/nested"):
        (root / folder).mkdir()
    (root / "README.md").write_text("# Overview\nIntro\n## Sizing\nMuon uses ~/private/path.\n")
    (root / "recipebook/run.md").write_text("# Example\n```sh\n# comment\ntrain\n```\n")
    (root / "data-private/private.md").write_text("secret")
    (root / "recipebook/nested/private.md").write_text("secret")
    (root / "copy.md").symlink_to(root / "data-private/private.md")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "notes.md").write_text("secret")
    (root / "machine/README.md").write_text("# Fold\nTick updates all registers.\n")
    db = tmp_path / "guide #1.sqlite"
    assert build_index(root, db) == 4
    assert not search(db, "secret")
    assert not search(db, "' * () !")
    rows = search(db, 'MUON " - * ) OR NEAR(')
    assert rows[0][:3] == ("README.md", 3, "Sizing")
    assert "~/private" not in rows[0][3]
    assert search(db, "tick")[0][0] == "machine/README.md"
    assert search(db, "train")[0][:3] == ("recipebook/run.md", 1, "Example")
    with pytest.raises(FileExistsError):
        build_index(root, db)
    script = root / "utility_search.py"
    shutil.copy(Path(__file__).resolve().parents[1] / script.name, script)
    cmd = [sys.executable, str(script)]
    assert "Indexed 4 sections" in subprocess.check_output([*cmd, "--build"], cwd=tmp_path, text=True)
    assert not (tmp_path / "guide.sqlite").exists()
    assert "README.md:3" in subprocess.check_output([*cmd, "muon"], cwd=tmp_path, text=True)
    result = subprocess.run([*cmd, "--build"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "already exists" in result.stderr


def test_search_real_project(tmp_path):
    root = Path(__file__).resolve().parents[1]
    db = tmp_path / "guide.sqlite"
    assert build_index(root, db) > 0
    results = search(db, "Muon learning rate")
    assert results and all((root / row[0]).is_file() and row[1] > 0 for row in results)
