"""Objective boundaries, tokenizer identity, token budgets and checkpoint selection on CPU."""
from dataclasses import asdict
import json
import sys

import numpy as np
import pytest
import torch

from model import GPT, GPTConfig
import prepare as p
import sft
import sft_mix as mix


@pytest.fixture(scope="module")
def tok():
    tokenizer, trainer = p.new_tokenizer(vocab_size=384)
    tokenizer.train_from_iterator(["question reply output tools action choice unknown"] * 4, trainer=trainer)
    return tokenizer


def test_focused_labels_exclude_tool_results_traces_and_unfinished_calls(tok):
    text = p.format_conversation([
        ("user", "question"), ("thinking", "private"), ("assistant", "checking"),
        ("tool_call", "read A"), ("tool_call", "read B"), ("tool_result", "output"),
        ("assistant", "reply"),
    ])
    text += p.ASSISTANT + "\nignored" + p.TOOL_CALL + "broken" + p.END + p.EOT
    ids = np.array(tok.encode(text).ids, dtype=np.uint16)
    sp = {t: tok.token_to_id(t) for t in p.SPECIAL_TOKENS}
    expected = {
        "answer": ["checking", "reply" + p.END],
        "action": [p.TOOL_CALL + "read A" + p.END_TOOL_CALL,
                   p.TOOL_CALL + "read B" + p.END_TOOL_CALL + p.END],
        "stop": [p.END, p.END],
    }
    for target, want in expected.items():
        _, mask, spans = sft.build_sft_stream(ids, sp, target, tok.encode("\n").ids[0])
        assert tok.decode(ids[mask > 0].tolist(), skip_special_tokens=False) == "".join(want)
        assert [tok.decode(ids[a:b+1].tolist(), skip_special_tokens=False) for a, b in spans] == want


def test_focused_batches_keep_one_span_one_document_and_complete_action():
    ids = np.asarray([90, 91, 0, 42, 43, 44, 45, 46, 47, 48, 49], dtype=np.uint16)
    spans = np.array([[5, 6], [7, 10]])
    batches = sft.FocusedBatches(ids, spans, 0, "action", 3, 1, "cpu")
    assert len(batches.spans) == 1
    x, y = batches.get(np.random.RandomState(33))
    assert x.tolist() == [[42, 43, 44]]
    assert y.tolist() == [[-1, 44, 45]]
    with pytest.raises(ValueError, match="no usable"):
        sft.FocusedBatches(ids, spans, 0, "action", 1, 1, "cpu")


def test_tokenizer_equality_checks_full_spec_before_using_raw_ids(tmp_path, tok):
    ckpt = {"tokenizer": tok.to_str(), "config": {"vocab_size": 512}}
    with pytest.raises(ValueError, match="tokenizer.json"):
        sft.checked_tokenizer(ckpt, tmp_path)
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(json.loads(tok.to_str()), indent=2))
    assert sft.checked_tokenizer(ckpt, tmp_path).get_vocab() == tok.get_vocab()
    other = json.loads(tok.to_str())
    other["normalizer"] = None
    path.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="differs"):
        sft.checked_tokenizer(ckpt, tmp_path)
    with pytest.raises(ValueError, match="embedded"):
        sft.checked_tokenizer({}, tmp_path)


def test_tokenizerless_legacy_pilot_must_match_reencoded_ids(tmp_path, tok):
    import agent_pilot

    ckpt = {"tokenizer": tok.to_str(), "config": {"vocab_size": 512}}
    (tmp_path / "manifest.json").write_text(json.dumps({"per_kind": 32}))
    for split, rows in agent_pilot.datasets(32):
        arr = np.concatenate([tok.encode(agent_pilot.demonstration(t)).ids for t in rows])
        arr.astype(np.uint16).tofile(tmp_path / f"{split}_chat.bin")
    assert sft.checked_tokenizer(ckpt, tmp_path).get_vocab() == tok.get_vocab()
    (tmp_path / "val_chat.bin").write_bytes(b"\0\0")
    with pytest.raises(ValueError, match="re-encoding"):
        sft.checked_tokenizer(ckpt, tmp_path)


def test_replay_keeps_only_complete_plain_adjacent_pairs_and_reserves_validation(tmp_path, tok):
    def reply(question, answer):
        return p.format_conversation([("user", question), ("assistant", answer)])

    dev = reply("held out", "held out answer")
    train = reply("q", "reply")
    train += reply("q", "duplicate")
    train += reply("held out", "same prompt")
    train += reply("too many", "words " * 90)
    train += p.format_conversation([("user", "omit"), ("thinking", "thought"), ("assistant", "private")])
    for split, text in (("train", train), ("val", dev)):
        np.array(tok.encode(text).ids, dtype=np.uint16).tofile(tmp_path / f"{split}_chat.bin")
    pools = mix.build_pools(tok, tmp_path, 64, {"replay"}, 0, 0)
    assert len(pools["train"]["replay"]) == len(pools["val"]["replay"]) == 1
    row, = pools["train"]["replay"]
    assert tok.decode(row.ids[row.first:].tolist(), skip_special_tokens=False) == "reply" + p.END


def test_exact_graded_budget_independent_of_row_lengths_and_padding():
    pools = {
        "action": [mix.Row(np.asarray([17, 18, 19, 20, 21, 22, 23, 24]), 2)],
        "answer": [mix.Row(np.asarray([27, 28, 29]), 1), mix.Row(np.asarray([27, 28, 30]), 1)],
    }
    m = mix.Mixer(pools, mix.weights("answer:60,action:40"), 20, seed=7)
    x, y = m.get(32, "cpu")
    report = m.report()
    assert report["budget_reached"] and (y >= 0).sum() == 20
    assert report["graded"] == {"answer": 12, "action": 8}
    assert report["draws"] == {"action": 2, "answer": 6}
    assert report["distinct"] == {"action": 1, "answer": 2}
    assert report["partially_graded_rows"] == {"answer": 0, "action": 1}
    assert y[x[:, 0] == 27][:, 2:].eq(-1).all()
    assert y[x[:, 0] == 17][:, 0].eq(-1).all()
    with pytest.raises(StopIteration):
        m.get(1, "cpu")


@pytest.mark.parametrize("spec", ["answer=0", "action=-1", "oops=3", "replay=nan", "answer=1,answer=2"])
def test_mix_validation(spec):
    with pytest.raises(ValueError):
        mix.weights(spec)


def test_fixed_eval_base_wins_ties_and_actual_labels_match_report(tmp_path, tok, monkeypatch):
    cfg = GPTConfig(vocab_size=384, n_layer=1, n_head=2, n_embd=16, block_size=384, dropout=0)
    model = GPT(cfg)
    base, out = tmp_path / "base.pt", tmp_path / "result"
    torch.save(dict(model=model.state_dict(), tokenizer=tok.to_str(), config=asdict(cfg)), base)
    monkeypatch.setattr(sys, "argv", [
        "sft.py", "--init", str(base), "--out", str(out), "--device", "cpu", "--masked-head",
        "--target", "mixed", "--keep-last", "--graded-tokens", "40", "--examples", "12", "--batch-size", "4",
        "--lr", "0", "--min-lr", "0", "--max-iters", "10", "--eval-iters", "1", "--eval-every", "1",
    ])
    sft.main()
    report = json.loads((out / "sft.json").read_text())
    assert report["sampling"]["graded"] == {"answer": 24, "action": 10, "recovery": 6}
    assert report["evals"][-1]["graded"] == 40
    assert len(report["evals"]) >= 2
    assert len({e["val"] for e in report["evals"]}) == 1
    winner = torch.load(out / "ckpt.pt", weights_only=True, map_location="cpu")
    last = torch.load(out / "last.pt", weights_only=True, map_location="cpu")
    assert last["iter"] == report["evals"][-1]["iter"] > 0
    assert winner["iter"] == report["best_iter"] == 0
    torch.testing.assert_close(winner["model"], model.state_dict(), rtol=0, atol=0)


def test_replay_guard_can_veto_lower_mixed_loss(tmp_path, tok, monkeypatch):
    cfg = GPTConfig(vocab_size=384, n_layer=1, n_head=2, n_embd=16, block_size=384)
    base, out = tmp_path / "base.pt", tmp_path / "guard"
    torch.save(dict(model=GPT(cfg).state_dict(), tokenizer=tok.to_str(), config=asdict(cfg)), base)
    tok.save(str(tmp_path / "tokenizer.json"))
    for split in ("train", "val"):
        text = p.format_conversation([("user", f"question {split}"), ("assistant", "reply")])
        np.array(tok.encode(text).ids, dtype=np.uint16).tofile(tmp_path / f"{split}_chat.bin")

    # One fixed batch per kind per split. The second evaluation improves the weighted
    # score but worsens ordinary reply retention.
    losses = iter([5., 1., 5., 1., 2., 1.1, 2., 1.1])
    original = GPT.loss_only

    def fixture_loss(self, x, y, **kwargs):
        if self.training:
            return original(self, x, y, **kwargs)
        return torch.tensor(next(losses))

    monkeypatch.setattr(GPT, "loss_only", fixture_loss)
    monkeypatch.setattr(sys, "argv", [
        "sft.py", "--init", str(base), "--out", str(out), "--data", str(tmp_path), "--device", "cpu",
        "--target", "mixed", "--mix", "answer=1", "--eval-mix", "answer=1,replay=1",
        "--examples", "12", "--batch-size", "2", "--eval-iters", "1", "--max-iters", "1",
        "--keep-last", "--max-replay-regression", "0",
    ])
    sft.main()
    report = json.loads((out / "sft.json").read_text())
    initial, final = report["evals"]
    assert initial["val"] > final["val"]
    assert report["best_iter"] == 0 and initial["eligible"] and not final["eligible"]
    assert not torch.load(out / "last.pt", weights_only=True, map_location="cpu")["eligible"]
