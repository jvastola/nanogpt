from collections import Counter
from dataclasses import asdict
import json
import sys

import numpy as np
import pytest
import torch

import compare_candidates
import curriculum
from model import GPT, GPTConfig
import prepare
import sft
import sft_mix
from skill_worlds import LEVELS, SKILLS


def row(*tokens):
    return sft_mix.Row(np.asarray(tokens, dtype=np.uint16), 1)


def test_priorities_explore_and_unlock_harder_levels():
    passed = {f"{k}/{l}": 0 for k in SKILLS for l in LEVELS}
    assert set(curriculum.priorities(passed, 8, "uniform").values()) == {1}
    w = curriculum.priorities(passed, 8, "adaptive")
    assert w["sort/1"] > w["sort/2"] > 0
    passed["sort/1"] = 8
    w = curriculum.priorities(passed, 8, "adaptive")
    assert w["sort/2"] > w["sort/3"] > w["sort/1"] > 0
    passed["sort/1"] = -1
    with pytest.raises(ValueError):
        curriculum.priorities(passed, 8, "adaptive")


class Successor(torch.nn.Module):
    """Correct iff each input ID is followed by its successor."""
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(16))

    def hidden(self, x):
        return torch.nn.functional.one_hot(x + 1, 16).float()

    def head(self, h):
        assert not self.training and not torch.is_grad_enabled()
        return h + self.bias


def test_batched_checks_fail_a_whole_episode_once_and_restore_mode():
    checks = {("a", 0): [row(1, 2, 3), row(3, 4)],
              ("a", 1): [row(1, 3, 4), row(3, 5)],
              ("b", 0): [row(5, 6, 7, 2)]}
    model = Successor().train()
    counts, _, labels, failed = curriculum.score_probes(model, checks, batch_size=2)
    assert model.training and counts == {"a": 1, "b": 0} and labels == 9
    assert failed == {("a", 1), ("b", 0)}
    model.bias.data[0] = float("inf")
    with pytest.raises(FloatingPointError):
        curriculum.score_probes(model, checks)
    assert model.training


def test_split_step_preserves_labels_context_and_quotas():
    p = {"answer": [row(1, 2, 3, 4, 5, 6, 7, 8)]}
    checks = {(f"{k}/{l}", 0): [row(1, 2)] for k in SKILLS for l in LEVELS}
    m = curriculum.Curriculum(p, {"answer": 1}, 16, 0, ({}, checks, "test"), "uniform", 3)
    m.refresh(Successor())
    payload = []
    sizes = []
    while not m.done:
        x, y = m.get(4, "cpu")
        keep = y != -1
        assert torch.equal(x[keep] + 1, y[keep])
        sizes.append(keep.sum().item())
        payload.extend(y[keep].tolist())
    assert sizes == [3] * 5 + [1]
    assert payload == list(range(2, 9)) * 2 + [2, 3]
    assert m.report()["buckets"]["answer/core"] == dict(labels=16, draws=3, distinct=1, size=1)
    with pytest.raises(StopIteration):
        m.get(4, "cpu")


def test_same_budget_and_replay_for_both_modes():
    pools = {"answer": [row(1, 2, 3)], "replay": [row(7, j, j) for j in range(50, 70)]}
    buckets = {("answer", f"sort/{i}"): [row(2, 3, 4)] for i in LEVELS}
    checks = {(f"{k}/{l}", 0): [row(1, 3)] for k in SKILLS for l in LEVELS}
    def sample(mode):
        m = curriculum.Curriculum(pools, {"answer": .75, "replay": .25}, 400, 83,
                                  (buckets, checks, "same"), mode, 20)
        replay = []
        for step in range(20):
            if step % 10 == 0:
                m.refresh(Successor())
            _, y = m.get(16, "cpu")
            assert (y != -1).sum() == 20
            replay.extend(y[y >= 50].tolist())
        assert m.done and m.report()["graded"] == {"answer": 300, "replay": 100}
        assert m.graded["answer", "core"] == 60
        return replay, m.graded
    replay, neutral = sample("uniform")
    repeated, adaptive = sample("adaptive")
    assert replay == repeated and len(replay) == 100
    assert adaptive["answer", "sort/1"] > neutral["answer", "sort/1"]
    assert sample("adaptive") == (repeated, adaptive)


def test_frontier_gate_adds_a_requirement():
    episode = dict(cases_sha256="common", passed=1, max_tokens_per_episode=64)
    metrics = dict(clean_chat_answer_bpt=1, clean_chat_answer_doc_bpt=1)
    base = dict(episodes=episode, frontier=episode, metrics=metrics)
    trial = dict(base, episodes=dict(episode, passed=2))
    assert not compare_candidates.decision(base, trial)["eligible_for_review"]
    trial["frontier"] = dict(episode, passed=2)
    assert compare_candidates.decision(base, trial)["eligible_for_review"]
    trial["frontier"]["cases_sha256"] = "different"
    with pytest.raises(ValueError, match="frontier"):
        compare_candidates.decision(base, trial)


def test_length_bucketing_preserves_every_supervised_position_and_final_tail():
    pools = {"answer": [row(i, *range(i + 1, i + 2 + i % 5)) for i in range(1, 10)]}
    checks = {(f"{k}/{l}", 0): [row(1, 2)] for k in SKILLS for l in LEVELS}
    def run(bucket_steps):
        m = curriculum.Curriculum(pools, {"answer": 1}, 179, 5, ({}, checks, "test"),
                                  "uniform", 13, bucket_steps=bucket_steps)
        scored = Counter()
        step = 0
        while not m.done:
            if step % 5 == 0:
                m.refresh(Successor())
            x, y = m.get(16, "cpu")
            assert (y != -1).sum() == min(13, 179 - step * 13)
            for i, j in (y != -1).nonzero().tolist():
                scored[tuple(x[i, :j + 1].tolist()), y[i, j].item()] += 1
            if bucket_steps and step == 0:
                with pytest.raises(RuntimeError, match="boundaries"):
                    m.report()
                with pytest.raises(RuntimeError, match="planned"):
                    m.refresh(Successor())
            step += 1
        return scored, m.report()["buckets"]

    assert run(0) == run(5)


def test_world_collisions_and_training_cli(tmp_path, monkeypatch):
    # Teach the test tokenizer the tool syntax so three calls fit within 64 tokens.
    tok, trainer = prepare.new_tokenizer(vocab_size=512)
    tok.train_from_iterator(["exec_command\ncmd: cat f123456.txt\n"] * 30, trainer=trainer)
    build = curriculum.build_worlds
    def small_worlds(tok, size, pools, seed):
        return build(tok, size, pools, seed, per_cell=3, probes=2)
    _, probes, _ = small_worlds(tok, 384, {}, 7331)
    duplicate = next(iter(probes.values()))[0]
    with pytest.raises(ValueError, match="repeated world"):
        small_worlds(tok, 384, {"val": {"answer": [duplicate]}}, 7331)
    monkeypatch.setattr(curriculum, "build_worlds", small_worlds)
    cfg = GPTConfig(vocab_size=512, n_layer=1, n_head=2, n_embd=16, block_size=384, dropout=0)
    base = tmp_path / "base.pt"
    out = tmp_path / "trial"
    torch.save(dict(model=GPT(cfg).state_dict(), tokenizer=tok.to_str(), config=asdict(cfg)), base)
    monkeypatch.setattr(sys, "argv", [
        "sft.py", "--init", str(base), "--out", str(out), "--device", "cpu", "--masked-head",
        "--target", "mixed", "--curriculum", "adaptive", "--bucket-updates",
        "--data-seed", "7331", "--examples", "36", "--batch-size", "16",
        "--graded-tokens", "47", "--labels-per-step", "16",
        "--max-iters", "3", "--eval-every", "2", "--eval-iters", "1", "--keep-last",
    ])
    sft.main()
    report = json.loads((out / "sft.json").read_text())
    assert report["sampling"]["budget_reached"]
    assert [p["at_label"] for p in report["sampling"]["probes"]] == [0, 32, 47]
    assert sum(b["labels"] for b in report["sampling"]["buckets"].values()) == 47
    assert torch.load(out / "last.pt", weights_only=True, map_location="cpu")["graded"] == 47
