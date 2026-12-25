import subprocess
import sys
from pathlib import Path

import pytest

from machine.taskc import compile_source


def test_counter_rules_and_register_order():
    program = """
        # Fibonacci
        state a = 0
        state b = 1
        next a = b
        next b = a + b
        emit a
    """
    assert compile_source(program) == bytes.fromhex(
        "54 53 4d 01   02 01 61 01 62   02 00 02 00 01 02 02   "
        "02 00 04 01   01 06 02 04 00 04 01   04 00"
    )


def test_branch_and_text_encoding():
    assert compile_source('input x\nemit join("é", x) if x == "a" else "b"') == (
        b"TSM\x01\x01\x01x\x00\x00" + bytes.fromhex(
            "0b 09 04 00 03 01 61   08 02 03 02 c3 a9 04 00   03 01 62"
        )
    )
    assert compile_source('emit lookup("a.txt", 2, "b.txt")') == (
        b"TSM\x01\x00\x00\x00\x05\x05a.txt\x02\x01\x05b.txt"
    )
    assert compile_source("emit False if -2 < 3 * 9 else True")[7:] == bytes.fromhex(
        "0b 0a 02 03 07 02 02 06 02 12 00 01"
    )


def test_integer_and_size_limits():
    assert compile_source(f"emit {-(1 << 63)}")[7:] == b"\x02" + b"\xff" * 9 + b"\x01"
    assert compile_source(f"emit {(1 << 63) - 1}")[7:] == b"\x02\xfe" + b"\xff" * 8 + b"\x01"
    assert compile_source('emit "' + "é" * 1024 + '"')[7:10] == b"\x03\x80\x10"
    assert compile_source("input " + ",".join(f"n{i}" for i in range(1024)) + "\nemit n1023")[-3:] == b"\x04\xff\x07"
    assert compile_source("emit join(" + ",".join(['"x"'] * 127) + ")")


def test_explicit_cache_keys():
    assert compile_source("input a,b,paint\nemit unchanged(a,b)").endswith(b"\x0c\x02\x00\x01")
    for bad in ["unchanged()", "unchanged(a,a)", "unchanged(a,b)", "unchanged(a + 1)", "unchanged(s)"]:
        with pytest.raises(ValueError, match="unchanged"):
            compile_source("input a\nstate s = 0\nnext s = s\nemit " + bad)


@pytest.mark.parametrize("body", [
    "input x, x\nemit x", "input x\nstate x = 1\nemit x", "input class\nemit 0",
    "state x = 1\nemit x", "state x = 1 + 2\nnext x = x\nemit x",
    "state x = 1\nnext x = x\nnext x = 0\nemit x", "input x\nnext x = x\nemit x",
    "emit x", "emit 1\nemit 2", "emit 1.5", "emit None", "emit a.b",
    "emit 2 ** 100", "emit 1 < 2 < 3", "emit -True", "emit (", "input x",
    'emit lookup("../x.txt", 0)', 'emit lookup("x.txt", 17)', 'emit lookup("x.txt", True)',
    'emit lookup("x.txt", 0, "y.bin")', 'emit lookup("x.txt", 1, **options)',
    'emit __import__("os")', 'emit open("file")', 'emit [x for x in "abc"]',
    f"emit {1 << 63}", f"emit {-(1 << 63) - 1}", 'emit "' + "é" * 1025 + '"',
    "emit " + "1+" * 24 + "1", "emit join(" + ",".join(['"x"'] * 128) + ")",
    "input " + ",".join(f"n{i}" for i in range(1025)) + "\nemit 0",
])
def test_rejects_invalid_programs(body):
    with pytest.raises(ValueError, match=r"line [0-9]+:"):
        compile_source(body)


def test_cli_preserves_source_and_previous_build(tmp_path):
    source, target = tmp_path / "price.task", tmp_path / "price.tsm"
    source.write_text("input price, count\nemit price * count")
    cmd = [sys.executable, str(Path(__file__).parents[1] / "machine/taskc.py"), str(source), "-o"]
    subprocess.run([*cmd, target], check=True)
    previous = compile_source(source.read_text())
    assert target.read_bytes() == previous
    assert subprocess.run([*cmd, source], capture_output=True).returncode != 0
    assert compile_source(source.read_text()) == previous
    source.write_text("input name\nemit other")
    result = subprocess.run([*cmd, target], capture_output=True, text=True)
    assert result.returncode != 0 and "line 2" in result.stderr
    assert target.read_bytes() == previous
