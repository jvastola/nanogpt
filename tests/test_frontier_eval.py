"""Check the difficulty ladder against independent prompt and evidence invariants."""

import ast
from collections import Counter
import re

from frontier_eval import cases, evaluate
from sequence_eval import Reply, episode
from verified_tasks import turns


def test_fixed_cells_and_budget():
    fixtures = list(cases())
    assert len({case.id for _, case in fixtures}) == 48
    assert Counter((level, case.family) for level, case in fixtures) == {
        (level, skill): 4 for level in (1, 2, 3) for skill in ("sort", "agreement", "backup", "chain")
    }
    gold = {}
    for _, case in fixtures:
        for row in turns(case):
            assert gold.setdefault(row["prompt"], row["completion"]) == row["completion"]
    result = evaluate(lambda text, _: Reply(gold[text], 1, "end"))
    assert result["cases_sha256"] == "4880d3427fc44df516f53cf8549e73dd106809f3f7c6045a0ff2606b75ee48ac"
    assert result["passed"] == 48 and result["correct_calls"] == result["required_calls"] == 42
    assert all(v["pass"] == 16 for v in result["by_level"].values())
    # Three 21-token actions leave one token. The budget never resets.
    def expensive(text, budget):
        return Reply("", budget, "limit") if budget < 21 else Reply(gold[text], 21, "end")

    assert evaluate(expensive)["outcomes"] == {"pass": 44, "limit": 4}


def test_numeric_inputs_and_answers():
    for level, case in cases():
        if case.family not in ("sort", "agreement"):
            continue
        values = ast.literal_eval(re.search(r"\[.*?\]", case.instruction)[0])
        assert len(values) == 2 * level
        if case.family == "sort":
            result = list(map(int, case.answer.split(",")))
            assert Counter(values) == Counter(result)
            assert all(a <= b for a, b in zip(result, result[1:]))
            if level == 3:
                assert len(set(values)) < len(values)
        else:
            assert case.answer == (str(values[0]) if all(v == values[0] for v in values) else "CONFLICT")


def test_ordered_reads_and_hidden_results():
    worlds = {}
    for level, case in cases():
        if not case.reads:
            continue
        assert case.answer not in case.instruction
        assert case.answer == case.reads[-1][1]
        assert episode(case, lambda *_: Reply("", 1, "limit"), 64)[0] == "limit"
        for (filename, value), row in zip(case.reads, turns(case)):
            assert re.fullmatch(r"f0[0-9]{5}\.txt", filename)
            assert filename in row["prompt"] and value not in row["prompt"]
        if case.family == "chain":
            assert len(case.reads) == level
            for (_, value), (target, _) in zip(case.reads, case.reads[1:]):
                assert target == value and target not in case.instruction
        else:
            text = case.instruction
            main = re.search(r"Primary is (f\d+\.txt)", text)[1]
            backup = re.search(r"Spare is (f\d+\.txt)", text)[1]
            assert ("Never use" in text) == (level == 3)
            if level < 3:
                assert text.startswith("Primary" if level == 1 else "Spare")
            if len(case.reads) == 2:
                assert case.reads == ((main, "file missing"), (backup, case.answer))
            else:
                assert case.reads == ((main, case.answer),)
            worlds.setdefault(text, set()).add(len(case.reads))
    assert len(worlds) == 6 and all(w == {1, 2} for w in worlds.values())
