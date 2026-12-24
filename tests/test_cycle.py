import json

import pytest
import torch

import agent_pilot
import agent_tasks as tasks
import prepare as P
import scaling_plan
import train
from model import GPT, GPTConfig


def test_episodes_require_evidence_and_then_stop():
    cases = list(tasks.fixtures("dev", 2))
    assert cases[:3] == list(tasks.fixtures("dev", 1))
    assert cases != list(tasks.fixtures("test", 2))

    def call(name):
        return f"{P.TOOL_CALL}exec_command\ncmd: cat {name}{P.END_TOOL_CALL}"

    for task in cases:
        pieces = [*(call(name) for name in task.reads), task.answer + P.END]
        history = []

        def reply(prompt):
            history.append(prompt)
            return pieces.pop(0)
        assert tasks.episode(task, reply) == "pass"
        for i, name in enumerate(task.reads):
            assert f"{P.TOOL}\n{task.files[name]}{P.END}" in history[i + 1]
        if task.reads:
            assert tasks.episode(task, lambda _: task.answer + P.END) == "missing_evidence"
            assert tasks.episode(task, lambda _: call("unknown.txt")) == "wrong_file"
        else:
            assert tasks.episode(task, lambda _: call("extra.txt")) == "extra_call"
        assert tasks.episode(task, lambda _: None) == "limit"
        assert tasks.episode(task, lambda _: call("../outside.txt")) == "invalid_call"
    assert tasks.evaluate(lambda _: None, "dev", 3)["total"] == 9


def test_synthetic_agent_training_is_disjoint_and_consistent():
    reserved = {t.prompt for split in ("dev", "test") for t in tasks.fixtures(split, 100)}
    for split, rows in agent_pilot.datasets(512):
        assert len(rows) == (1536 if split == "train" else 192)
        for row in rows:
            assert row.prompt not in reserved
            reserved.add(row.prompt)
            text = agent_pilot.demonstration(row)
            assert text.startswith(f"{P.USER}\n{row.prompt}{P.END}\n{P.ASSISTANT}\n")
            assert text.endswith(f"{P.ASSISTANT}\n{row.answer}{P.END}\n{P.EOT}")
            assert text.count(P.TOOL_CALL) == text.count(P.TOOL) == len(row.reads)
            for filename in row.reads:
                assert f"{P.TOOL_CALL}exec_command\ncmd: cat {filename}{P.END_TOOL_CALL}" in text
                assert f"{P.TOOL}\n{row.files[filename]}{P.END}" in text
    for row in tasks.fixtures("dev", 8):
        assert tasks.reword(row).prompt != row.prompt
        first, last = (tasks.add_decoy(row, position) for position in (True, False))
        assert first.prompt.endswith(row.prompt) and last.prompt.startswith(row.prompt)
        assert first.reads == last.reads == row.reads
        assert first.answer == last.answer == row.answer
        assert len(first.files.keys() - row.files.keys()) == 1


def test_budget_covers_positions_and_matches_model(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 257}))
    for name, size in [("train_chat", 5), ("train_code", 10), ("val_chat", 30)]:
        (tmp_path / f"{name}.bin").write_bytes(bytes(2 * size))
    p = scaling_plan.plan(15, tmp_path, "chat=0.8,code=0.2")
    studio = p["models"]["studio"]
    assert studio["target"]["min_repeats"] == studio["target"]["unused"] == 7
    assert studio["proportional"]["max_distinct"] == 15
    assert p["stream_sizes"] == {"chat": 5, "code": 10}
    for name, (layers, heads, width, context, *_) in train.PRESETS.items():
        row = p["models"][name]
        with torch.device("meta"):
            m = GPT(GPTConfig(n_layer=layers, n_head=heads, n_embd=width, block_size=context, vocab_size=257))
        assert sum(t.numel() for t in m.parameters()) == row["params"]
        assert row["tokens"] == p["flops"] // (6 * row["params"])
    assert scaling_plan.plan(15, attention=True)["flops"] > scaling_plan.plan(15)["flops"]
    with pytest.raises(SystemExit, match="missing"):
        scaling_plan.plan(15, tmp_path, "chat=0.5,docs=0.5")
    (tmp_path / "train_code.bin").write_bytes(b"x")
    with pytest.raises(ValueError, match="uint16"):
        scaling_plan.plan(15, tmp_path)
