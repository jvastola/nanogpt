"""Clean answer evaluation must agree with the full fixed-window evaluator."""

import json
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

import ablate
import chat_roles as R
import compare_candidates as compare
from fixed_windows import Windows
from model import GPT, GPTConfig


def sample(width):
    torch.manual_seed(17)
    model = GPT(GPTConfig(vocab_size=32, n_layer=1, n_head=2, n_embd=16, block_size=width,
                          softcap=15, embed_bottleneck=8))
    ids = np.random.default_rng(1).integers(0, 32, (5, width + 1), dtype=np.int64)
    roles = np.array([
        [R.ANSWER, R.TRACE, R.ANSWER, R.CALL, R.ANSWER],
        [R.ANSWER] * 5,  # Excluded by train overlap.
        [R.TRACE, R.RESULT, R.USER, R.CONTROL, R.CALL],
        [R.ANSWER, R.CONTROL, R.CONTROL, R.ANSWER, R.ANSWER],
        [R.ANSWER, R.TRACE, R.TRACE, R.CALL, R.RESULT],
    ])
    # Document 9 crosses a minibatch boundary. Row 3 spans two documents.
    docs = np.array([[1] * 5, [2] * 5, [3] * 5, [4, 4, 9, 9, 9], [9] * 5])
    batch = Windows(ids[:, :-1], ids[:, width // 2 + 1:], 1., np.full(5, 5),
                    clean=np.array([True, False, True, True, True]), detailed_roles=roles, documents=docs)
    return model, batch


@pytest.mark.parametrize("width", [9, 10])
def test_sparse_answer_metrics_match_full_suffix_eval(width):
    model, batch = sample(width)
    full = ablate.evaluate_model(model, "", ["chat"], 5, "cpu", batch_size=2, prepared={"chat": batch})
    expected = {k: v for k, v in full.items() if k.startswith("clean_chat_answer_")}
    assert expected["clean_chat_answer_docs"] == 3 and expected["clean_chat_answer_tokens"] == 7
    assert expected["clean_chat_answer_bpt"] != pytest.approx(expected["clean_chat_answer_doc_bpt"])
    contexts, projections = [], []
    model.wte.register_forward_pre_hook(lambda m, x: contexts.append(x[0]))
    model.lm_head.register_forward_pre_hook(lambda m, x: projections.append(len(x[0])))
    actual = compare.answer_metrics(model.train(), batch, "cpu", batch_size=2)
    assert actual == pytest.approx(expected, rel=1e-6)
    np.testing.assert_array_equal(torch.cat(contexts).numpy(), batch.x[[0, 3, 4]])
    assert projections == [6, 1]


def test_no_clean_answers_does_not_emit_scores():
    model, batch = sample(9)
    batch.clean[:] = [False, False, True, False, False]
    model.wte.register_forward_pre_hook(lambda m, x: pytest.fail("no context needed"))
    assert compare.answer_metrics(model, batch, "cpu") == {"clean_chat_answer_tokens": 0}


def test_answers_only_keeps_episode_gate_and_matching_windows(monkeypatch, tmp_path):
    model, batch = sample(9)
    tok = Tokenizer(models.WordLevel({str(i): i for i in range(32)}))
    tok.save(str(tmp_path / "tokenizer.json"))
    path = tmp_path / "checkpoint.pt"
    torch.save(dict(model=model.state_dict(), tokenizer=tok.to_str(), config=asdict(model.cfg), iter=5), path)
    monkeypatch.setattr(compare, "common_windows", lambda *args: batch)
    monkeypatch.setattr(compare.sequence_eval, "greedy_policy", lambda *args: None)

    def run(*flags):
        passed = iter([1, 2])

        def evaluate(policy, split, count, seed, limit):
            assert split == "dev"
            return dict(cases_sha256="same", passed=next(passed), total=count)

        monkeypatch.setattr(compare.sequence_eval, "evaluate", evaluate)
        report = tmp_path / "report.json"
        monkeypatch.setattr(sys, "argv", ["compare_candidates.py", str(path), str(path), "--data",
                                         str(tmp_path), "--save", str(report), *flags])
        compare.main()
        return json.loads(report.read_text())

    full, sparse = run(), run("--answers-only")
    assert "answers_only" not in full and sparse["answers_only"]
    assert sparse["matched_sha256"] == full["matched_sha256"]
    candidate, reference = sparse["models"][1], full["models"][1]
    assert candidate["episodes"] == reference["episodes"]
    assert candidate["comparison"] == reference["comparison"] == {"eligible_for_review": True, "reasons": []}
    assert "fp32_chat" in reference["metrics"] and "fp32_chat" not in candidate["metrics"]


def test_shared_context_caps_both_generation_and_scoring_without_growing_models(tmp_path, monkeypatch):
    model, batch = sample(10)
    tok = Tokenizer(models.WordLevel({str(i): i for i in range(32)}))
    tok.save(str(tmp_path / "tokenizer.json"))
    paths = [tmp_path / f"{width}.pt" for width in (10, 20)]
    for path, width in zip(paths, (10, 20)):
        cfg = dict(asdict(model.cfg), block_size=width)
        torch.save(dict(model=model.state_dict(), config=cfg, tokenizer=tok.to_str(), iter=1), path)
    monkeypatch.setattr(compare, "common_windows", lambda *args: batch)
    contexts = []
    monkeypatch.setattr(compare.sequence_eval, "greedy_policy",
                        lambda net, _: contexts.append((net.cfg.block_size, len(net.rope_cos))))
    monkeypatch.setattr(compare.sequence_eval, "evaluate",
                        lambda *_: dict(cases_sha256="fixed", passed=1, total=48))
    report = tmp_path / "result.json"
    argv = ["compare_candidates.py", *map(str, paths), "--data", str(tmp_path), "--save", str(report)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="context differs"):
        compare.main()
    monkeypatch.setattr(sys, "argv", argv + ["--context", "11"])
    with pytest.raises(ValueError, match="exceeds"):
        compare.main()
    for flags in ([], ["--answers-only"]):
        contexts.clear()
        monkeypatch.setattr(sys, "argv", argv + ["--context", "10", *flags])
        compare.main()
        result = json.loads(report.read_text())
        assert result["context"] == 10 and contexts == [(10, 10)] * 2
        assert [r["native_context"] for r in result["models"]] == [10, 20]
        assert result["models"][0]["metrics"] == result["models"][1]["metrics"]
