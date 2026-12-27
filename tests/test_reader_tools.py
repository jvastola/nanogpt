import pytest

from prepare import END, END_TOOL_CALL, TOOL_CALL, USER
from project_reader import Library
import reader_tools as tools
from sources import render_tool_call


@pytest.fixture()
def guide(monkeypatch):
    docs = {"guide.md": [(1, "# Guide"), (2, "one .+ two"), (3, "ONE two")],
            "notes/a.md": [(1, "one .+ two")]}
    monkeypatch.setattr(tools, "_guide", lambda: docs)
    return docs


def test_syntax_is_independent_of_guide(monkeypatch):
    monkeypatch.setattr(tools, "_guide", lambda: pytest.fail("unexpected lookup"))
    assert tools.parse_call("Read\nfile_path: example") == ("Read", {"file_path": "example"})
    assert tools.parse_call('Bash\ncommand: grep -F "one two" guide.md') == (
        "Grep", {"pattern": "one two", "path": "guide.md"})


def test_wrapped_call_and_aliases(guide):
    body = render_tool_call("Read", dict(file_path="guide.md", offset=2, limit=1))
    result = tools.run_call(f"{TOOL_CALL}{body}{END_TOOL_CALL}{END}\n")
    assert result == dict(tool="Read", rows=[dict(source="guide.md", line=2, text="one .+ two")], truncated=False)
    assert tools.run_call("exec_command\ncmd: cat guide.md") == tools.run_call("Read\nfile_path: guide.md")
    assert tools.run_call("Bash\ncommand: ls") == tools.run_call("exec_command\ncmd: rg --files")
    assert tools.run_call("Glob\npattern: notes/*.md")["rows"] == [dict(source="notes/a.md")]
    assert tools.run_call("Grep\npattern: .+\npath: guide.md")["rows"] == result["rows"]
    assert tools.run_call("Grep\npattern: .*")["rows"] == []
    expected = tools.run_call("Grep\npattern: one .+")
    assert len(expected["rows"]) == 2
    for op in ("grep", "rg"):
        assert tools.run_call(f'Bash\ncommand: {op} -F "one .+"') == expected


def test_capped_rows_and_clipping(guide):
    guide["guide.md"] = [(1, "a" * 900 + "needle" + USER)] + [(n, "needle") for n in range(2, 90)]
    result = tools.run_call("Grep\npattern: needle\npath: guide.md")
    assert result["truncated"] and len(result["rows"]) == tools.MAX_ROWS
    assert all("needle" in row["text"] and USER not in row["text"] and len(row["text"]) <= tools.MAX_CHARS
               for row in result["rows"])


def test_common_grep_options(guide):
    call = "Grep\npattern: one\noutput_mode: content\n-n: true\nhead_limit: 1"
    assert tools.run_call(call)["truncated"]
    result = tools.run_call(call + "\nglob: notes/*")
    assert not result["truncated"]
    assert result["rows"][0]["source"] == "notes/a.md"
    assert tools.run_call("Bash\ncommand: rg -n -F one notes/a.md") == result
    for option in ("output_mode: count", "-n: false", "head_limit: 0"):
        with pytest.raises(ValueError):
            tools.parse_call("Grep\npattern: one\n" + option)


@pytest.mark.parametrize("text", [
    "", "Read", "Read\nfile_path: ", "Read\nfile_path: guide.md\nlimit: 0", "Read\nfile_path: /etc/passwd",
    "Read\nfile_path: guide.md\nfile_path: guide.md", "Grep\npattern: abc\npath: ../guide.md",
    "Grep\npattern: abc\nregex: true", "Grep\npattern: " + "a" * tools.MAX_INPUT,
    "Bash\ncommand: cat guide.md | head", "exec_command\ncmd: cat guide.md; ls",
    "Bash\ncommand: rg -F $(pwd)", "Bash\ncommand: grep -F -r guide.md", "Bash\ncommand: rg -F foo > guide.md",
    "Bash\ncommand: rg -F 'unfinished", "Bash\ncommand: cat guide.md\nworkdir: other",
    "exec_command\ncmd: cat guide.md\npwd", "Edit\nfile_path: guide.md",
    f"{TOOL_CALL}Read\nfile_path: guide.md", (f"{TOOL_CALL}Glob\npattern: *{END_TOOL_CALL}") * 2,
])
def test_rejected(guide, text):
    with pytest.raises(ValueError):
        tools.run_call(text)


def test_real_source_scope_and_heading():
    assert set(tools._guide()) == Library.guide().sources
    result = tools.run_call("Read\nfile_path: README.md\nlimit: 1")
    assert result["rows"][0]["line"] == 1
    assert result["rows"][0]["text"].startswith("#")
