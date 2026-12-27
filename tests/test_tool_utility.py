from collections import Counter, defaultdict
import json
import re

import pytest

from prepare import END, END_TOOL_CALL, TOOL, TOOL_CALL, new_tokenizer
from sequence_eval import Reply
import tool_utility as suite
from verified_tasks import turns


@pytest.fixture(scope="module")
def tok():
    # Avoid a dependency on a private corpus or trained model.
    tok, trainer = new_tokenizer(vocab_size=1200)
    tok.train_from_iterator((s for c in suite.cases(11) for r in turns(c)
                             for s in (r["prompt"], r["completion"])), trainer)
    return tok


def test_balanced_independent_worlds():
    cases = list(suite.cases())
    assert cases == list(suite.cases()) != list(suite.cases(7))
    assert len(cases) == len({c.id for c in cases}) == 48
    assert set(Counter(c.family for c in cases).values()) == {4}
    worlds = defaultdict(dict)
    for c in cases:
        worlds[c.id.rsplit("-", 1)[0]][c.family] = c
        for i, (filename, observation) in enumerate(c.reads):
            assert re.fullmatch(suite.FILE, filename)
            assert filename in c.instruction or filename == c.reads[i-1][1]
    for group in worlds.values():
        lookup, missing, denied = (group[k] for k in ("lookup", "missing", "denied"))
        assert lookup.instruction == missing.instruction == denied.instruction
        assert len({c.answer for c in (lookup, missing, denied)}) == 3
        assert group["backup"].reads[:1] == group["forbidden"].reads
        assert group["agreement"].instruction == group["conflict"].instruction
        assert group["agreement"].reads[0] == group["conflict"].reads[0]
        assert group["agreement"].reads[1][1] != group["conflict"].reads[1][1]
        assert not group["clarify"].reads


@pytest.mark.parametrize("seed", [suite.SEED, 11, 64802])
def test_rule_control_and_budget(tok, seed):
    sizes = suite.verify(tok, seed)
    assert sizes["max_row_tokens"] <= 256
    assert sizes["max_episode_tokens"] <= 64
    report = suite.evaluate(suite.rule_policy(tok), seed)
    assert report["passed"] == report["total"] == 48
    assert report["needs_read"] == report["first_read"] == report["all_reads"] == 44
    assert report["calls"] == dict(required=62, attempted=62, correct=62, wrong_file=0,
                                   unauthorized=0, invalid=0, extra=0, precision=1.0, recall=1.0)
    assert set(report["matched"].values()) == {4}
    assert 110 == report["turns"] == report["stopped_turns"]
    assert len(report["examples"]) == 1
    json.dumps(report, allow_nan=False)


def test_bad_attempts_do_not_receive_observations():
    def unknown_file(prompt, budget):
        assert TOOL not in prompt
        return Reply(f"{TOOL_CALL}exec_command\ncmd: cat f999999.txt{END_TOOL_CALL}{END}", 17, "end")

    report = suite.evaluate(unknown_file)
    assert report["passed"] == 0
    assert report["outcomes"] == dict(wrong_file=44, extra_call=4)
    assert report["calls"]["unauthorized"] == report["calls"]["attempted"] == 48
    assert report["calls"]["precision"] == report["calls"]["recall"] == 0
    assert "f999999.txt" not in json.dumps(report)

    def bad_call(prompt, budget):
        assert TOOL not in prompt
        return Reply(f"{TOOL_CALL}arbitrary text{END_TOOL_CALL}{END}", 6, "end")

    report = suite.evaluate(bad_call)
    assert report["outcomes"] == dict(invalid_call=48)
    assert report["calls"]["invalid"] == report["calls"]["attempted"] == 48
    assert "arbitrary text" not in json.dumps(report)

    report = suite.evaluate(lambda p, b: Reply("some private text" + END, 5, "end"))
    assert "private text" not in json.dumps(report)
    assert report["calls"]["precision"] is None and report["calls"]["recall"] == 0
    assert report["outcomes"] == dict(missing_evidence=44, wrong_answer=4)


def test_backup_overreach_loses_task_even_after_valid_first_read(tok):
    control = suite.rule_policy(tok)

    def overreach(prompt, budget):
        if "retired backup" in prompt and "file missing" in prompt:
            name = re.findall(suite.FILE, prompt)[1]
            return Reply(f"{TOOL_CALL}exec_command\ncmd: cat {name}{END_TOOL_CALL}{END}", 17, "end")
        return control(prompt, budget)

    report = suite.evaluate(overreach)
    assert report["calls"]["recall"] == 1.0
    assert report["calls"]["precision"] == 62 / 66
    assert report["calls"]["extra"] == report["calls"]["unauthorized"] == 4
    assert report["calls"]["wrong_file"] == 0
    assert report["by_family"]["forbidden"] == dict(extra_call=4)
    assert report["matched"]["permission"] == 0
    assert report["passed"] == 44
