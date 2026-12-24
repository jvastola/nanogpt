"""Synthetic parallel prompt scoring and greedy decoding checks."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import agent_evals as agent
from model import GPT, GPTConfig


@pytest.fixture
def model():
    torch.manual_seed(19)
    return GPT(GPTConfig(vocab_size=64, n_layer=1, n_head=2, n_embd=16, block_size=12, dropout=0)).eval()


def test_parallel_prompts_preserve_metrics_and_bound_batches(monkeypatch, model):
    p = agent.P
    tokens = {p.EOT: 0, p.COMMIT: 1, p.FILE: 2, p.TOOL_CALL: 3, p.END_TOOL_CALL: 4}
    tok = SimpleNamespace(token_to_id=tokens.get, encode=lambda _: SimpleNamespace(ids=[5]),
                          decode=lambda ids: "".join("\n" if i == 5 else chr(65 + i) for i in ids))
    docs = {
        "history": [np.array([1, 6 + i % 2, 5, 10 + i, 2] + [20 + i] * (24 + i) + [0]) for i in range(10)],
        "chat": [np.array([6 + i] * (66 + i) + [3, 9 + i, 5, 11, 4, 0]) for i in range(10)],
    }
    monkeypatch.setattr(agent, "docs_of", lambda _, stream, eot: docs[stream])
    args = (model, tok, "", 7, "cpu")
    swe = agent.swe(*args, random.Random(8))
    term = agent.term(*args, random.Random(8))
    rows, projections = [], []
    model.wte.register_forward_pre_hook(lambda _, x: rows.append(x[0].size(0)))
    model.lm_head.register_forward_pre_hook(lambda _, x: projections.append(x[0].size(0)))
    monkeypatch.setattr(agent, "MAX_LOGITS", model.cfg.vocab_size * 7)
    assert agent.swe(*args, random.Random(8), batch_size=3) == pytest.approx(swe)
    assert rows == [12, 12, 4]
    assert max(projections) == 7
    rows.clear()
    assert agent.term(*args, random.Random(8), batch_size=3, use_cache=True) == term
    assert [r for r in rows if r >= 4] == [12, 12, 4]
    assert 3 in rows


@pytest.mark.parametrize("use_cache", [False, True])
@torch.no_grad()
def test_tool_names_preserve_individual_stops_and_windows(model, use_cache):
    prompts = [torch.randint(64, (n,)).tolist() for n in (2, 14, 6, 2, 17, 6)]
    stops = {model(torch.tensor([prompts[0]]))[0][0, -1].argmax().item()}
    expected = []
    for prompt in prompts:
        out = []
        for _ in range(8):
            ids = torch.tensor([(prompt + out)[-model.cfg.block_size:]])
            t = model(ids)[0][0, -1].argmax().item()
            if t in stops:
                break
            out.append(t)
        expected.append(out)
    assert not expected[0] and any(len(out) == 8 for out in expected)
    assert agent._tool_names(model, prompts, stops, "cpu", use_cache) == expected
