"""Check the handoff from the shell launcher to the existing training preset parser."""
import os
from pathlib import Path
import subprocess

import pytest

import bench_frameworks
import train


@pytest.mark.parametrize("lane,per_step", [
    ("small", 8192), ("medium", 8192), ("studio", 8192), ("studio-wide", 16384),
])
def test_ultra_lanes_are_bounded_and_match_the_control(tmp_path, lane, per_step):
    # Capture exact argv without importing any dataset or starting a worker.
    script = Path(__file__).resolve().parents[1] / "recipebook/ultra.sh"
    stub = tmp_path / "capture"
    stub.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    stub.chmod(0o700)
    env = dict(os.environ, PY=str(stub), DATA="private snapshot/data")

    def args(mode):
        cmd = ["sh", str(script), mode, lane]
        return subprocess.check_output(cmd, cwd=tmp_path, env=env, text=True).splitlines()

    plan = args("plan")
    assert plan[0] == "studio.py" and "--plan" in plan and "--pilot" in plan
    assert list(tmp_path.iterdir()) == [stub]
    first = args("calibrate")
    second = args("calibrate")
    assert "--plan" not in first and "--pilot" in first
    assert first[first.index("--out") + 1] != second[second.index("--out") + 1]
    for argv in (plan, first):
        def flag(k):
            return argv[argv.index(k) + 1]
        assert flag("--data") == "private snapshot/data"
        rows = int(flag("--rows"))
        assert rows * train.PRESETS[flag("--preset")][3] == per_step
        assert all(rows % int(batch) == 0 for batch in flag("--batches").split(","))
        assert flag("--device") == "mps"
        groups = {s.split("=")[0] for s in bench_frameworks.MIX.split(",")}
        assert train.parse_mix(flag("--mix"), groups, strict=True) == train.parse_mix(bench_frameworks.MIX, groups)
