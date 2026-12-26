"""The curriculum verifier is independent of the learner and must reject damaged paths."""
import ast
from dataclasses import replace
import re

import pytest

import frontier_eval
import skill_worlds as worlds
import transfer_eval
from verified_tasks import turns


def test_train_only_prompts_and_file_partitions():
    all_prompts = set()
    files = set()
    for skill in worlds.SKILLS:
        for level in worlds.LEVELS:
            for i in [*range(8), *range(100, 228)]:
                c = worlds.case(skill, level, i, 7331)
                for row in turns(c):
                    assert row["prompt"] not in all_prompts
                    all_prompts.add(row["prompt"])
                names = set(re.findall(r"f\d{6}\.txt", c.instruction)) | {f for f, _ in c.reads}
                assert not files & names
                assert all(name[1] != "0" and int(name[1:7]) % 3 == 1 for name in names)
                files.update(names)
    dev = [case for _, case in frontier_eval.cases()] + list(transfer_eval.cases(96, 8417))
    assert all_prompts.isdisjoint(row["prompt"] for case in dev for row in turns(case))


@pytest.mark.parametrize("level", worlds.LEVELS)
def test_balanced_outcomes_and_programs(level):
    conflicts = backups = 0
    for i in range(8):
        values = worlds.case("sort", level, i)
        nums = ast.literal_eval(values.instruction.split("Input ")[1])
        assert list(map(int, values.answer.split(","))) == sorted(nums)
        if level > 1:
            assert len(nums) > len(set(nums)) and min(nums) < 0 < max(nums)
        a = worlds.case("agreement", level, i)
        numbers = ast.literal_eval(re.search(r"\[.*?\]", a.instruction)[0])
        assert a.answer == (str(numbers[0]) if min(numbers) == max(numbers) else "CONFLICT")
        conflicts += a.answer == "CONFLICT"
        task = worlds.case("retry", level, i)
        assert f"Primary: {task.reads[0][0]}" in task.instruction
        if len(task.reads) == 2:
            backups += 1
            assert task.reads[0][1] == "file missing"
            assert f"Backup: {task.reads[1][0]}" in task.instruction
        assert task.reads[-1][1] == task.answer
        chain = worlds.case("follow", level, i)
        assert len(chain.reads) == level
        assert chain.reads[0][0] in chain.instruction
        assert [r[1] for r in chain.reads] == [r[0] for r in chain.reads[1:]] + [chain.answer]
    assert backups == conflicts == 4


@pytest.mark.parametrize("skill", worlds.SKILLS)
def test_corruption_or_out_of_range_rejected(skill):
    c = worlds.case(skill, 3, 2999)
    assert c == worlds.case(skill, 3, 2999)
    with pytest.raises(ValueError):
        worlds.verify(replace(c, answer=c.answer + ",0"))
    if c.reads:
        with pytest.raises(ValueError):
            worlds.verify(replace(c, reads=c.reads[1:]))
    with pytest.raises(ValueError):
        worlds.case(skill, 2, 3000)
    with pytest.raises(ValueError):
        worlds.case(skill, 0, 1)
