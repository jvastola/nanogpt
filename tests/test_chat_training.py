"""Paired sampling, weighted gradients, clean evaluation and embedding skips."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

import chat_roles as R
from fixed_windows import fixed_windows, _scored_roles
from model import GPT, GPTConfig, KVCache
import prepare as P
import train


def fixtures(root):
    tokens = P.SPECIAL_TOKENS + [str(i) for i in range(52)]
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}))
    tok.save(str(root / "tokenizer.json"))
    for split in ("train", "val"):
        def doc(n):
            # Use distinct data tokens per split. The two 17-position pairs are exact fits.
            t = n + (15 if split == "train" else 40)
            return [
                P.USER, t, t, t, P.END, P.ASSISTANT, *([t] * 10), P.END,
                P.TOOL, t, t, t, t, P.END, P.ASSISTANT, P.TOOL_CALL,
                *([t] * 7), P.END_TOOL_CALL, P.END, P.EOT,
            ]
        chat = [i for n in range(12) for i in doc(n)]
        ids = np.array([tok.token_to_id(i) if isinstance(i, str) else i for i in chat], dtype=np.uint16)
        ids.tofile(root / f"{split}_chat.bin")
        ids[::-1].tofile(root / f"{split}_code.bin")
    (root / "meta.json").write_text(json.dumps({"vocab_size": 64, "groups": {"chat": {}, "code": {}}}))
    return tok


def test_sparse_roles_and_split_metrics(tmp_path):
    tok = fixtures(tmp_path)
    t = tok.token_to_id
    ids = np.array([t(P.USER), 50, t(P.END), t(P.ASSISTANT), t(P.THINK), 31,
                    t(P.END_THINK), 32, t(P.TOOL_CALL), 33, t(P.END_TOOL_CALL), 34, t(P.END),
                    t(P.TOOL), 35, t(P.END), t(P.EOT), 36], dtype=np.uint16)
    labels = R.classify(ids, tok)
    assert labels.tolist() == [0, 1, 0, 0, 0, 5, 0, 2, 0, 3, 0, 2, 0, 0, 4, 0, 0, 6]
    start = np.array([1, 5, 8, 14])
    pos = start[:, None] + np.arange(3)
    assert np.array_equal(_scored_roles(ids, tok, start, ids[pos], detailed=True), labels[pos])
    long = np.full((1 << 20) + 4, 20, dtype=np.uint16)
    long[(1 << 20) - 1] = t(P.THINK)
    assert R.classify(long, tok)[-1] == R.TRACE
    batch = fixed_windows(tmp_path, ["chat"], 16, 24)["chat"]
    bits = np.zeros_like(batch.y, dtype=float)
    bits[batch.detailed_roles == R.ANSWER] = 2
    bits[batch.detailed_roles == R.CALL] = 8
    metrics = batch.scores("chat", bits * np.log(2), "fp32")
    assert metrics["clean_chat_answer_bpt"] == pytest.approx(2.)
    assert metrics["clean_chat_answer_doc_bpt"] == pytest.approx(2.)
    assert metrics["clean_chat_call_bpt"] == pytest.approx(8.)
    assert metrics["clean_chat_trace_tokens"] == 0


def test_paired_order_dedicated_pools_and_replay(tmp_path):
    fixtures(tmp_path)
    mix = {"chat": .65, "code": .35}

    def batches(aligned):
        return train.Batches(str(tmp_path), list(mix), mix, 16, 4, "cpu", sampling="shuffle",
                             chat_aligned=aligned, observation_weight=0.25 if aligned else 1.)
    control, aligned, replay = batches(False), batches(True), batches(True)
    plan = aligned.chat_plan
    assert set(plan.kinds) >= {2, 3}
    assert np.all(np.diff(sorted(plan.at(i) for i in range(len(plan.starts)))) >= 16)
    for step in range(30):
        if step == 4:
            replay.load_state_dict(aligned.state_dict())
            eval_batch = aligned.for_evaluation()
            assert torch.equal(eval_batch.get("val")[0], control.for_evaluation().get("val")[0])
            assert eval_batch.last_w is None
        x, _ = control.get("train")
        y, _ = aligned.get("train")
        assert control.last_choice == aligned.last_choice
        for i, choice in enumerate(control.last_choice):
            if choice == "code":
                assert torch.equal(x[i], y[i]) and torch.all(aligned.last_w[i] == 1)
            else:
                s = aligned.last_starts[i]
                labels = aligned.chat_labels[s+1:s+17]
                assert np.array_equal(aligned.last_w[i].numpy(), np.where(labels == R.RESULT, .25, 1))
        if step >= 4:
            assert torch.equal(y, replay.get("train")[0])
            assert torch.equal(aligned.last_w, replay.last_w)
    assert control.draws == aligned.draws


def test_observation_gradient_is_global(tmp_path):
    fixtures(tmp_path)
    batches = train.Batches(str(tmp_path), ["chat"], {"chat": 1.}, 16, 1, "cpu",
                            sampling="shuffle", observation_weight=0)
    pieces = list(train.update_batches(batches, 11))
    w = torch.cat([w for x, y, w, total in pieces])
    p = torch.randn(w.shape, requires_grad=True)
    for i, (x, y, weights, total) in enumerate(pieces):
        ((p[i].square() * weights).sum() / total).backward()
    assert w.min() == 0 and w.max() == 1
    torch.testing.assert_close(p.grad, 2 * p * w / w.sum())


def test_skip_identity_gradient_and_incremental_decoding():
    def make(on):
        torch.manual_seed(55)
        return GPT(GPTConfig(block_size=9, n_layer=3, n_head=2, n_embd=16,
                             dropout=0., vocab_size=64, input_skip=on, recur="1-1x2")).eval()
    a, b = make(False), make(True)
    assert "input_gain" not in a.state_dict() and b.input_gain.shape == (3,)
    x = torch.randint(0, 64, (2, 9))
    torch.testing.assert_close(a.hidden(x), b.hidden(x), atol=0., rtol=0.)
    b(x, x)[1].backward()
    assert torch.all(b.input_gain.grad.abs() > 0)
    with torch.no_grad():
        b.input_gain.fill_(.13)
        cache = KVCache(9)
        b.hidden(x[:, :-1], cache)
        torch.testing.assert_close(b.hidden(x[:, -1:], cache), b.hidden(x)[:, -1:], atol=1e-6, rtol=1e-5)


def test_weighted_checkpoint(tmp_path):
    fixtures(tmp_path)
    out = tmp_path / "out"
    train.main(["--data", str(tmp_path), "--out", str(out), "--device", "cpu",
                "--n-embd", "16", "--n-head", "2", "--n-layer", "2", "--block-size", "16",
                "--batch-size", "2", "--max-iters", "2", "--eval-iters", "1", "--grad-accum", "2",
                "--warmup", "1", "--sampling", "shuffle", "--chat-aligned", "--observation-weight", ".25",
                "--input-skip", "--fixed-windows", "16", "--eval-mix", "chat=.5,code=.5", "--save-every", "1"])
    best = torch.load(out / "best-clean.pt", map_location="cpu", weights_only=True)
    assert best["target_mix"] == dict(chat=.5, code=.5)
    assert best["score_clean"] == min(r["score_clean"] for r in json.loads((out / "fixed.json").read_text()))
    assert "optim" not in best and best["config"]["input_skip"]
    assert (out / "latest.pt").is_file() and (out / "ckpt.pt").is_file()
    assert "chat_sampling" in json.loads((out / "run.json").read_text())


def test_no_promotion_on_regression_or_missing_metric():
    from compare_candidates import decision
    base = dict(metrics=dict(clean_chat_answer_bpt=5, clean_chat_answer_doc_bpt=4),
                episodes=dict(passed=0, cases_sha256="identical"))
    candidate = dict(metrics=base["metrics"].copy(), episodes=dict(passed=40, cases_sha256="identical"))
    assert decision(base, candidate)["eligible_for_review"]
    candidate["metrics"]["clean_chat_answer_doc_bpt"] = 4.01
    assert not decision(base, candidate)["eligible_for_review"]
    del candidate["metrics"]["clean_chat_answer_doc_bpt"]
    assert not decision(base, candidate)["eligible_for_review"]
    candidate["episodes"]["cases_sha256"] = "changed"
    with pytest.raises(ValueError):
        decision(base, candidate)


def test_screen_and_dashboard(tmp_path):
    import shlex
    import ablate
    import dashboard

    base, arms = ablate.load_plan(Path(__file__).resolve().parents[1] / "recipebook/air_screen.toml")
    assert sum(a["seeds"] for a in arms if not a.get("optional")) == 4
    for arm in arms:
        flags = train.parse_args(shlex.split(base["flags"] + " " + arm.get("flags", "")))
        assert flags.max_iters * flags.batch_size * flags.block_size == 2_097_152
    root = tmp_path / "ablations"
    output = root / "runs" / "aligned-s0"
    output.mkdir(parents=True)
    (output / "run.json").write_text(json.dumps({"args": {"max_iters": 256}}))
    output.with_suffix(".log").write_text("iter 0  loss 7  lr 0.001  0.2k tok/s\niter 50  loss 4  lr 0.002  4.9k tok/s\n")
    state = dashboard.metrics(str(tmp_path))
    assert state["max_iters"] == 256 and state["experiment"] == "aligned-s0"
    assert state["iters"][-1]["it"] == 50
    (root / "results-screen.jsonl").write_text(json.dumps(dict(name="baseline", score=1., score_int4=None,
                                                               answer_doc_bpt=5.12)) + "\n")
    row = dashboard.ablations(str(tmp_path))["rows"][0]
    assert row["int4"] is None and row["answer_doc_bpt"] == 5.12
