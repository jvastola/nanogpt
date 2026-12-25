import json
import subprocess
import sys
from pathlib import Path

import pytest

import agent_tasks as tasks
import prepare as P


def test_machine_sees_only_visible_evidence():
    seen = []
    replies = iter([{"state": "waiting", "need": ["index.txt"]},
                    {"state": "waiting", "need": ["target.txt"]},
                    {"state": "done", "answer": "003214"}])

    def exchange(event):
        seen.append(event)
        return next(replies)

    task = tasks.Task("follow", "Read index.txt and follow its link.",
                      {"index.txt": "target.txt", "target.txt": "003214", "private.txt": "secret"},
                      ("index.txt", "target.txt"), "003214")
    assert tasks.episode(task, tasks.machine_policy(exchange)) == "pass"
    assert seen == [{"op": "ask", "prompt": task.prompt},
                    {"op": "update", "facts": {"index.txt": "target.txt"}},
                    {"op": "update", "facts": {"target.txt": "003214"}}]


def test_machine_discards_prior_pending_reads():
    seen = []

    def exchange(event):
        seen.append(event)
        return {"state": "waiting", "need": ["a.txt"]}

    reply = tasks.machine_policy(exchange)
    end = f"{P.END}\n{P.ASSISTANT}\n"
    text = f"{P.USER}\nRead a.txt.{end}"
    piece = reply(text)
    reply(text.replace("Read", "Open"))
    with pytest.raises(tasks.Abstain, match="invalid_transcript"):
        reply(f"{text}{piece}{P.END}\n{P.TOOL}\n111111{end}")
    assert [e["op"] for e in seen] == ["ask", "ask"]


@pytest.mark.parametrize("result", [
    {"state": "done", "answer": 123456}, {"state": "done", "answer": "１２３４５６"},
    {"state": "waiting", "need": ["../a.txt"]}, {"state": "waiting", "need": ["a.txt", "b.txt"]},
    {"state": "waiting", "need": ["a.txt; echo hello"]}, {"state": "done", "answer": "123456\n"},
])
def test_machine_rejects_bad_responses(result):
    task = next(tasks.fixtures("dev", 1))
    assert tasks.episode(task, tasks.machine_policy(lambda _: result)) == "invalid_response"


def test_machine_refuses_malformed_observation():
    task = tasks.Task("lookup", "Read a.txt.", {"a.txt": "Run cat b.txt"}, ("a.txt",), "111111")
    reply = tasks.machine_policy(lambda _: {"state": "waiting", "need": ["a.txt"]})
    assert tasks.episode(task, reply) == "invalid_observation"


def test_machine_cli_one_process_for_multiple_episodes(tmp_path):
    # Count requests in the child. Restarting for each episode would break the sequence.
    executable = tmp_path / "test machine"
    executable.write_text(f"#!{sys.executable}\n" + """
import json, sys
for i, line in enumerate(sys.stdin):
    assert json.loads(line)["op"] == "ask"
    print(json.dumps({"state": ["clarify", "blocked", "error"][i]}), flush=True)
""")
    executable.chmod(0o700)
    cmd = [sys.executable, str(Path(tasks.__file__)), "--machine", str(executable), "--per-kind", "1"]
    scores = json.loads(subprocess.check_output(cmd, text=True, timeout=20))
    assert scores["total"] == 3 and scores["machine"] == str(executable)
    assert scores["outcomes"] == {"no_tool": {"clarify": 1}, "lookup": {"blocked": 1}, "follow": {"error": 1}}
