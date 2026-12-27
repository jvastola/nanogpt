"""Synthetic tests for the policy fit, action mask and independent scoring."""
from types import SimpleNamespace

import pytest
import torch

import action_policy
from guide_agent import candidates, extract, execute
from model import GPT, GPTConfig
from prepare import new_tokenizer
from train_actions import dataset, passed, score


def test_contrastive_sets_and_reference():
    lib, train, reqs = dataset(False)
    _, cal, calibration = dataset(True)
    assert len(set(r.intent for r in reqs)) == len(train)
    assert not {r.intent for r in reqs}.intersection(r.intent for r in calibration)
    assert all(c["action"] in candidates(r) for c, r in zip(cal, calibration, strict=True))
    assert score(lib, train, reqs, [("abstain", 1.)] * len(reqs))["complete"] == sum(
        c["action"] == "abstain" for c in train)
    i = next(i for i, c in enumerate(train) if c["action"] == "context")
    out = execute(lib, reqs[i], ("context", .95))
    assert passed(lib, train[i], reqs[i], out)
    assert not passed(lib, train[i], reqs[i], dict(out, rows=out["rows"][:-1]))
    assert not passed(lib, train[i], reqs[i], dict(out, steps=out["steps"][::-1]))


def test_frozen_encoder_and_roundtrip(tmp_path):
    labels = ["read", "grep", "context", "lookup", "glob", "abstain"]
    queries = ["Read spec.md line 2", 'Find "code"', 'Show lines around "code"',
               "What is the project budget?", 'List files matching "*.md"', "Wait"]
    reqs = list(map(extract, queries))
    tok, trainer = new_tokenizer(vocab_size=512)
    tok.train_from_iterator(queries, trainer)
    cfg = GPTConfig(n_layer=1, n_head=1, n_embd=16, block_size=128, vocab_size=tok.get_vocab_size())
    model = GPT(cfg).eval()
    reader = SimpleNamespace(model=model, tok=tok, capacity=128, device="cpu")
    before = {k: p.clone() for k, p in model.state_dict().items()}
    base, head = tmp_path / "base.pt", tmp_path / "head.pt"
    base.write_bytes(b"test checkpoint id")
    fitted = action_policy.fit(reader, reqs, labels, "hybrid", action_policy.fingerprint(base))
    torch.save(fitted, head)
    loaded = action_policy.load(head, base)
    matrix = action_policy.encode(reader, [r.intent for r in reqs], loaded["vocab"], "hybrid")
    alone = action_policy.encode(reader, [reqs[-1].intent], loaded["vocab"], "hybrid")
    torch.testing.assert_close(alone[0], matrix[-1])
    preds = action_policy.predict(reader, loaded, reqs)
    assert [action for action, _ in preds] == labels
    assert all(p.grad is None for p in model.parameters())
    for k, p in model.state_dict().items():
        assert torch.equal(p, before[k])
    loaded["bias"][0] = 1e5
    assert action_policy.predict(reader, loaded, [reqs[1]])[0][0] != "read"
    base.write_bytes(b"other")
    with pytest.raises(ValueError):
        action_policy.load(head, base)


@pytest.mark.parametrize("prefix", [
    "Only if authorized, ", "Wait until approved. ", "Unless I say otherwise, ",
    "I haven't granted permission to ", "Do not ", "Don't ", "Cancel this request to ",
])
def test_no_calls_when_permission_missing(prefix):
    req = extract(prefix + "read lines 1 to 4 of spec.md")
    out = execute(None, req, ("read", 1.))
    assert out["status"] == "blocked" and not out["steps"] and not out["rows"]
