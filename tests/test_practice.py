import ast
from collections import Counter
import re

import pytest

import practice
import prepare
import sft_mix
import transfer_eval
import verified_tasks as tasks


def test_practice_interventions_have_correct_evidence():
    for i in range(24):
        cases = practice.group(i, 42)
        for name, c in cases.items():
            rows = list(tasks.turns(c))
            assert rows[-1]["completion"] == c.answer + prepare.END
            for j, (file, observation) in enumerate(c.reads):
                assert file in rows[j]["prompt"]
                assert observation in rows[j + 1]["prompt"]
                assert int(file[1:7]) % 3 == 1
            if c.reads:
                assert c.reads[-1][1] == c.answer
        left, right, excluded = (cases[k] for k in ("left", "right", "excluded"))
        names = [left.reads[0][0], right.reads[0][0]]
        assert names[0] != names[1]
        for c in (left, right, excluded):
            assert re.findall(r"f\d{6}\.txt", c.instruction) == names
        assert excluded.answer == "NEED_FILE" and not excluded.reads
        assert cases["present"].instruction == cases["absent"].instruction
        assert cases["present"].reads[0][0] == cases["absent"].reads[0][0]
        assert cases["absent"].reads[0][1] == "file missing"
        chain = cases["links"].reads
        assert all(a[1] == b[0] for a, b in zip(chain, chain[1:]))
        numbers = ast.literal_eval(cases["order"].instruction.split(". ")[-1])
        assert list(map(int, cases["order"].answer.split(","))) == sorted(numbers)
        stop = int(re.search(r"position (\d+)", cases["bound"].instruction)[1])
        assert cases["bound"].answer.endswith(f":{stop+1}]")
        for k in ("same", "different"):
            values = ast.literal_eval(re.search(r"\[.*?\]", cases[k].instruction)[0])
            assert cases[k].answer == (str(values[0]) if len(set(values)) == 1 else "CONFLICT")


def test_practice_pool_is_disjoint_and_size_preserving():
    rows = list(practice.examples(4608))
    assert list(practice.examples(111)) == rows[:111]
    assert Counter(r["kind"] for r in rows) == dict(answer=1536, action=1536, recovery=1536)
    prompts = {r["prompt"] for r in rows}
    assert len(prompts) == len(rows) == len({r["id"] for r in rows})
    assert prompts.isdisjoint(r["prompt"] for r in tasks.examples("dev", 4608))
    assert prompts.isdisjoint(r["prompt"] for c in transfer_eval.cases() for r in tasks.turns(c))
    with pytest.raises(ValueError):
        list(practice.examples(0))


def test_practice_keeps_validation_byte_identical(tmp_path):
    tok, trainer = prepare.new_tokenizer(vocab_size=384)
    tok.train_from_iterator(["question reply output tools action choice"] * 3, trainer=trainer)
    args = (tok, tmp_path, 512, set(tasks.FAMILIES), 108, 123)
    standard = sft_mix.build_pools(*args)
    practice_pools = sft_mix.build_pools(*args, practice=True)
    for kind in tasks.FAMILIES:
        def content(pool, split):
            return [(r.first, r.ids.tobytes()) for r in pool[split][kind]]
        assert content(practice_pools, "val") == content(standard, "val")
        assert content(practice_pools, "train") != content(standard, "train")
