import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optim  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
                         + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("rows,cols", [(9, 3), (3, 9), (4, 4)])
def test_orthogonalization_is_independent_per_matrix(device, rows, cols):
    torch.manual_seed(7)
    stack = torch.randn(4, cols, rows).mT.to(device)
    stack[0].zero_()
    stack[1].mul_(1e-5)
    stack[2].mul_(1e5)
    expected = torch.stack([optim.newton_schulz(g) for g in stack])
    actual = optim.newton_schulz(stack)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert not actual[0].count_nonzero()


@pytest.mark.parametrize("nesterov", [False, True])
def test_chunked_muon_tracks_scalar_across_updates_and_resume(nesterov):
    torch.manual_seed(41)
    shapes = [(6, 3), (3, 6), (6, 3), (3, 6), (6, 3), (4, 4), (4, 4)]
    params = [torch.nn.Parameter(torch.randn(s)) for s in shapes]
    copies = deepcopy(params)

    def build(ps, batch_size):
        groups = [{"params": ps[:5]}, {"params": ps[5:], "lr": 0.03, "ns_steps": 3, "momentum": 0.7}]
        return optim.Muon(groups, nesterov=nesterov, weight_decay=0.1, batch_size=batch_size)

    reference = build(params, 1)
    candidate = build(copies, 2)
    for step in range(5):
        if step == 2:
            # Restore a legacy (scalar) optimizer checkpoint, keeping the new memory limit.
            candidate = build(copies, 3)
            candidate.load_state_dict(deepcopy(reference.state_dict()))
            assert candidate.batch_size == 3
        previous = {p: state["momentum"] for p, state in candidate.state.items()}
        for i, (p, q) in enumerate(zip(params, copies)):
            p.grad = None if i == step else torch.randn_like(p)
            q.grad = None if p.grad is None else p.grad.clone()
        reference.step()
        candidate.step()
        for p, q in zip(params, copies):
            torch.testing.assert_close(p, q, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(p.grad, q.grad)
            assert (p in reference.state) == (q in candidate.state)
            if q in candidate.state:
                torch.testing.assert_close(reference.state[p]["momentum"], candidate.state[q]["momentum"],
                                           atol=0, rtol=0)
            if q in previous:
                assert candidate.state[q]["momentum"] is previous[q]


def test_matrix_grouping_and_memory_cap(monkeypatch):
    calls = []
    original = optim.newton_schulz

    def record(g, steps):
        calls.append((g.shape, g.dtype))
        return original(g, steps)

    monkeypatch.setattr(optim, "newton_schulz", record)
    ps = [torch.nn.Parameter(torch.zeros(8, 4)) for _ in range(5)]
    ps.insert(1, torch.nn.Parameter(torch.zeros(8, 4, dtype=torch.float64)))
    ps.insert(2, torch.nn.Parameter(torch.zeros(4, 8)))
    for p in ps:
        p.grad = torch.ones_like(p)
    opt = optim.Muon(ps, batch_size=2)
    opt.step()
    assert calls.count(((2, 8, 4), torch.float32)) == 2
    assert calls.count(((8, 4), torch.float32)) == 1
    assert calls.count(((8, 4), torch.float64)) == 1
    assert calls.count(((4, 8), torch.float32)) == 1
    assert len(calls) == 5
    with pytest.raises(ValueError, match="batch_size"):
        optim.Muon(ps, batch_size=0)


def test_build_keeps_embeddings_and_head_gains_out_of_muon():
    model = GPT(GPTConfig(n_layer=2, n_head=2, n_embd=8, block_size=4, vocab_size=16, qk_norm=True, qk_gain=1.0))
    opt = optim.build(model, "muon", lr=0.001, weight_decay=0.1, emb_lr_mult=3, muon_batch_size=4)
    muon, adam, emb = opt.opts
    assert muon.batch_size == 4
    assert all(p.ndim == 2 for p in muon.param_groups[0]["params"])
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    assert model.wte.weight in emb.state
    assert model.blocks[0].attn.q_gain in adam.state
    assert model.blocks[0].mlp.fc.weight in muon.state
