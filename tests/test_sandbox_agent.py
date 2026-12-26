import pytest

import compare_candidates
from prepare import END, END_TOOL_CALL, TOOL_CALL
from sandbox_agent import simulate
from sequence_eval import Reply


def call(name):
    return Reply(f"{TOOL_CALL}exec_command\ncmd: cat {name}{END_TOOL_CALL}{END}", 3, "end")


def test_simulator_reveals_only_requested_values_and_tracks_budget():
    files = {"f111111.txt": "f222222.txt", "f222222.txt": "546912", "f444444.txt": "432655"}
    replies = iter([call("f111111.txt"), call("f222222.txt"), Reply("546912" + END, 2, "end")])
    seen = []

    def reply(prompt, remaining):
        seen.append((prompt, remaining))
        return next(replies)

    got = simulate(reply, "Follow f111111.txt.", files, 8)
    assert got["status"] == "answered" and got["answer"] == "546912" and got["tokens"] == 8
    assert [r["name"] for r in got["reads"]] == ["f111111.txt", "f222222.txt"]
    assert [budget for _, budget in seen] == [8, 5, 2]
    assert "f222222.txt" not in seen[0][0] and "f222222.txt" in seen[1][0]
    assert "546912" not in seen[1][0] and "546912" in seen[2][0]
    assert all("432655" not in text for text, _ in seen)


def test_simulator_stops_and_never_interprets_generated_text_as_a_path():
    for invalid in ("../f111111.txt", "f111111.txt extra", "f111111.txt\n"):
        got = simulate(lambda *_: call(invalid), "Read.", {})
        assert not got["reads"] and got["status"] == "invalid_reply"
    for files, value in (({}, "file missing"), ({"f111111.txt": "permission denied"}, "permission denied")):
        got = simulate(lambda *_: call("f111111.txt"), "Read.", files, 6)
        assert got["status"] == "limit" and got["answer"] is None
        assert [r["observation"] for r in got["reads"]] == [value, value]
    with pytest.raises(ValueError):
        simulate(None, "task" + END, {})
    with pytest.raises(ValueError):
        simulate(None, "task", {"f111111.txt": TOOL_CALL})


def test_transfer_is_an_additional_gate():
    base = dict(episodes=dict(cases_sha256="a", passed=1),
                metrics=dict(clean_chat_answer_bpt=4, clean_chat_answer_doc_bpt=5),
                transfer=dict(cases_sha256="b", max_tokens_per_episode=64, passed=3))
    candidate = {**base, "episodes": dict(cases_sha256="a", passed=2)}
    assert not compare_candidates.decision(base, candidate)["eligible_for_review"]
    candidate["transfer"] = dict(base["transfer"], passed=4)
    assert compare_candidates.decision(base, candidate)["eligible_for_review"]
    candidate["transfer"]["max_tokens_per_episode"] = 65
    with pytest.raises(ValueError, match="transfer"):
        compare_candidates.decision(base, candidate)
