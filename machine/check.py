"""End-to-end source/bytecode/runtime checks. Run with make check in this directory."""

import json
import random
import subprocess
import tempfile
from pathlib import Path

from taskc import compile_source

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BIN = DIST / "tiny-machine"


def run(events, program=None, snapshot=None, binary=BIN):
    cmd = [binary]
    if program:
        cmd.extend(["--program", program])
    if snapshot:
        cmd.extend(["--state", snapshot])
    data = "".join(json.dumps(event) + "\n" for event in events).encode()
    return [json.loads(line) for line in subprocess.check_output(cmd, input=data, timeout=10).splitlines()]


def patch(**facts):
    return {"op": "update", "facts": facts}


def main():
    tick = {"op": "tick"}
    demo = [json.loads(line) for line in (ROOT / "examples/fold.jsonl").read_text().splitlines()]
    rows = run(demo, DIST / "fold.tsm")
    assert rows == run(demo, binary=DIST / "fold")
    assert [r.get("answer") for r in rows] == [
        None, "frame refresh", "frame reuse", "frame reuse", "frame refresh", "frame reuse", "warp refresh"]
    assert rows[3]["evaluated"] == 0
    with tempfile.TemporaryDirectory() as temp:
        checkpoint = Path(temp) / "clock.state"
        clock = run([tick] * 6, DIST / "clock.tsm", checkpoint)
        clock.extend(run([tick] * 4, snapshot=checkpoint))
        assert [r["answer"] for r in clock] == [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
        assert run([patch(a=88)], snapshot=checkpoint)[0]["reason"] == "read_only_register"
        assert run([{"op": "status"}], snapshot=checkpoint)[0]["answer"] == 55
        # Differential check against ordinary integer arithmetic and a lazy branch.
        source = 'input x, y, z\nemit x * y + z if x < y else -9223372036854775808'
        program = Path(temp) / "math.tsm"
        program.write_bytes(compile_source(source))
        rng = random.Random(101)
        cases = [tuple(rng.randrange(-100, 100) for _ in range(3)) for _ in range(1000)]
        actual = run([patch(x=x, y=y, z=z) for x, y, z in cases], program)
        assert [r["answer"] for r in actual[1:]] == [x*y+z if x < y else -(1 << 63) for x,y,z in cases]
    lookup = run([patch(**{"index.txt": "old.txt"}), patch(**{"index.txt": "new.txt"}),
                  patch(**{"new.txt": "004321"})], DIST / "lookup.tsm")
    assert lookup[0]["need"] == ["index.txt"]
    assert lookup[1]["reason"] == "forbidden_reference"
    assert lookup[2]["need"] == ["new.txt"]
    assert lookup[3]["answer"] == "004321"
    print("Passed embedded and separate DSL programs, checkpoint restart, exclusions and 1,000 arithmetic cases.")


if __name__ == "__main__":
    main()
