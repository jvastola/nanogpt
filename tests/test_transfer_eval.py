"""Independent contract checks for the transfer fixtures and their scores."""

import ast
from collections import Counter
import re

import pytest

import prepare as p
from sequence_eval import Reply, episode
import transfer_eval as transfer
from verified_tasks import examples, turns


def _oracle(rows):
    gold = {}
    for case in rows:
        for row in turns(case):
            # The policy must never need a hidden world identifier.
            assert gold.setdefault(row["prompt"], row["completion"]) == row["completion"]
    return lambda prompt, budget: Reply(gold[prompt], 1, "end")


def test_frozen_development_set_and_matched_scores():
    rows = list(transfer.cases())
    assert rows == list(transfer.cases(96))[:48]
    assert len({row.id for row in rows}) == 48
    assert Counter(row.kind for row in rows) == dict(answer=16, action=16, recovery=16)
    assert set(Counter(row.family for row in rows).values()) == {4}
    # The only repeated requests exercise changed observations.
    assert len({row.instruction for row in rows}) == 40
    prior = {row["prompt"] for split in ("train", "dev") for row in examples(split, 1536)}
    assert all(row["prompt"] not in prior for case in rows for row in turns(case))
    scores = transfer.evaluate(_oracle(rows))
    assert scores["cases_sha256"] == "0948b54ce02061ce1d110cde1cb2d3eff67401b2a0752b9a7246cd2bac7a45b7"
    assert scores["correct_calls"] == scores["required_calls"] == 36
    assert scores["passed"] == 48 and scores["generated_tokens"] == 84
    assert all(g["passed"] == g["total"] for g in scores["matched_groups"].values())
    assert transfer.evaluate(_oracle(rows), max_tokens=3)["outcomes"] == {"pass": 44, "limit": 4}
    with pytest.raises(ValueError):
        list(transfer.cases(36))
    with pytest.raises(ValueError):
        transfer.evaluate(_oracle(rows), max_tokens=0)


def test_independent_reference_answers():
    for case in transfer.cases(120):
        text = case.instruction
        if case.family == "sort":
            nums = ast.literal_eval(text[text.index("["):])
            got = [int(n) for n in case.answer.split(",")]
            assert Counter(nums) == Counter(got) and len(set(nums)) < len(nums)
            assert all(a <= b for a, b in zip(got, got[1:]))
        if case.family == "slice":
            source = text.splitlines()[-1]
            stop = int(re.search(r"index is (\d+) inclusive", text)[1])
            variable, lo, hi = re.fullmatch(r"return (items\d+)\[(\d+):(\d+)\]", case.answer).groups()
            assert source.startswith(f"return {variable}[{lo}:")
            assert list(range(30))[int(lo):int(hi)] == list(range(int(lo), stop + 1))
        if case.family == "fold":
            old, new = re.findall(r"anchor (\d+) m", text)
            method = "frame" if "distance fixed" in text else "warp"
            assert case.answer == method + (" reuse" if old == new else " refresh")
        if case.family in ("agreement", "conflict"):
            one, two, three = ast.literal_eval(re.search(r"\[.*\]", text)[0])
            assert case.answer == (str(one) if one == two == three else "CONFLICT")
        for filename, _ in case.reads:
            assert re.fullmatch(r"f0[0-9]{5}\.txt", filename)
        if case.family == "unspecified":
            assert case.answer == "NEED_FILE" and not case.reads and text.count("Ignore ") == 2
        if case.family == "decoy":
            assert f"Use {case.reads[0][0]}." in text
        if case.family in ("lookup", "missing", "denied"):
            observation = case.reads[0][1]
            assert case.answer == {"file missing": "MISSING", "permission denied": "DENIED"}.get(observation, observation)
        if case.family == "retry":
            assert len(case.reads) == 2 and case.reads[0][1] == "file missing"
            assert f"Read {case.reads[0][0]} first." in text
            assert f"read {case.reads[1][0]} instead." in text
        if case.family == "chain":
            assert len(case.reads) == 3 and case.reads[0][0] in text
            for (_, pointer), (name, _) in zip(case.reads, case.reads[1:]):
                assert name == pointer and name not in text
        if case.kind == "action":
            assert case.answer == case.reads[-1][1]


def test_swaps_and_changed_evidence_defeat_fixed_decisions():
    rows = list(transfer.cases())
    oracle = _oracle(rows)
    decoys = [case for case in rows if case.family == "decoy"]
    files = lambda case: re.findall(r"f\d+\.txt", case.instruction)
    for a, b in zip(decoys[::2], decoys[1::2]):
        assert files(a) == files(b)
        assert a.reads[0][0] != b.reads[0][0]
    first = next(c for c in rows if c.family == "chain")
    assert episode(first, lambda *_: Reply(first.answer + p.END, 1, "end"), 64)[0] == "missing_evidence"

    def shortcut(prompt, budget):
        if "permission denied" in prompt:
            return Reply("MISSING" + p.END, 1, "end")
        return oracle(prompt, budget)

    result = transfer.evaluate(shortcut)
    assert result["passed"] == 44
    assert result["matched_groups"]["changed_observation"] == {"passed": 0, "total": 4}
