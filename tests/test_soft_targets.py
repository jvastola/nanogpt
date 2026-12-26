"""Check SoFT against independently solved dense targets and hard-label CE."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
import soft_targets


class Lookup(torch.nn.Module):
    """Independent logits at every position expose exactly which ones were graded."""

    def __init__(self, logits):
        super().__init__()
        self.cfg = SimpleNamespace(vocab_size=logits.shape[-1])
        self.table = torch.nn.Parameter(logits)
        self.projected = []

    def hidden(self, x):
        return self.table[x]

    def head(self, states):
        self.projected.append(len(states))
        return states


def test_floors_honor_each_trajectory_and_saturation():
    # The third token in row 0 is already above the shared floor. Row 1
    # contains a single graded position. Row 2 has no remaining gap.
    gold = torch.tensor([[.1, .3, .98, 1], [.8, 1, 1, 1], [1, 1, 1, 1]])
    floor = soft_targets._floors(gold, .5)
    torch.testing.assert_close(floor[:2], torch.tensor([[.605], [.9]]))
    shifted = (floor - gold).clamp_min(0)
    torch.testing.assert_close(shifted.sum(-1), .5 * (1 - gold).sum(-1))


@pytest.mark.parametrize("size", [0, 2])
def test_exact_targets_gradient_and_mask(size):
    # Include a saturated reference, an all-context row, and strided labels.
    ref = torch.tensor([[.1, .6, .3], [.3, .3, .4], [.01, .01, .98],
                        [.8, .1, .1], [1., 0., 0.], [.1, .2, .7]])
    reference = Lookup(ref.log().clamp_min(-200)).eval()
    logits = torch.tensor([[2., 1., 0.], [0., -2., 3.], [0., -1., 2.],
                           [3., 0., 1.], [-1., 0., 1.], [0., 0., 0.]])
    student = Lookup(logits)
    x = torch.tensor([[0, 5, 1, 2, 5], [5, 3, 4, 5, 5], [5, 5, 5, 5, 5]]).T.contiguous().T
    y = torch.tensor([[0, -1, 0, 2, -1], [-1, 0, 0, -1, -1], [-1] * 5]).T.contiguous().T
    value = soft_targets.loss(student, reference, x, y, .5, head_chunk_size=size)
    value.backward()

    # Distribute each row's remaining non-gold mass according to its base odds.
    q = torch.tensor([[.605, .395 * 2/3, .395 / 3], [.605, .395 * 3/7, .395 * 4/7],
                      [.01, .01, .98], [.9, .05, .05], [1., 0., 0.]])
    torch.testing.assert_close(value, -(q * logits[:5].log_softmax(-1)).sum() / 5)
    torch.testing.assert_close(student.table.grad[:5], (logits[:5].softmax(-1) - q) / 5)
    assert student.table.grad[5].count_nonzero() == 0
    assert reference.table.grad is None
    torch.testing.assert_close(reference.table, ref.log().clamp_min(-200))
    for model in (student, reference):
        assert max(model.projected) <= (size or 5)


def tiny():
    return GPT(GPTConfig(vocab_size=31, block_size=7, n_layer=1, n_head=2,
                         n_embd=8, dropout=0.0, softcap=3.0))


@pytest.mark.parametrize("device", ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []))
def test_chunked_gpt_matches_dense_loss_and_gradient(device):
    torch.manual_seed(73)
    model = tiny().to(device)
    reference = tiny().to(device).eval().requires_grad_(False)
    x = torch.randint(31, (2, 7), device=device)
    y = torch.tensor([[-1, 2, 1, 0, -1, 5, 20], [19, -1, -1, 17, -1, -1, -1]], device=device)
    dense = soft_targets.loss(model, reference, x, y, .35)
    expected = torch.autograd.grad(dense, tuple(model.parameters()))
    # A chunk boundary splits one trajectory and straddles another.
    chunked = soft_targets.loss(model, reference, x, y, .35, head_chunk_size=3)
    actual = torch.autograd.grad(chunked, tuple(model.parameters()))
    torch.testing.assert_close(chunked, dense, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_endpoints_for_single_trajectory():
    model = tiny()
    reference = deepcopy(model).eval().requires_grad_(False)
    x = torch.randint(31, (1, 7))
    y = torch.tensor([[-1, -1, 2, 5, 9, -1, 8]])
    soft_targets.loss(model, reference, x, y, 0.).backward()
    for p in model.parameters():
        torch.testing.assert_close(p.grad, torch.zeros_like(p), atol=1e-6, rtol=0)
    hard = model.loss_only(x, y)
    full = soft_targets.loss(model, reference, x, y, 1.)
    torch.testing.assert_close(full, hard)
    torch.testing.assert_close(torch.autograd.grad(full, tuple(model.parameters())),
                               torch.autograd.grad(hard, tuple(model.parameters())))


def test_invalid_inputs():
    model, reference = tiny(), tiny().eval()
    x = torch.tensor([[1]])
    for fraction in (-.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fraction"):
            soft_targets.loss(model, reference, x, x, fraction)
    for label in (-2, -1, 31):
        with pytest.raises(ValueError, match="graded"):
            soft_targets.loss(model, reference, x, torch.tensor([[label]]), .3)
    with pytest.raises(ValueError, match="head_chunk_size"):
        soft_targets.loss(model, reference, x, x, .3, head_chunk_size=-1)
    with pytest.raises(ValueError, match="evaluation"):
        soft_targets.loss(model, reference.train(), x, x, .3)
    with pytest.raises(ValueError, match="separate"):
        soft_targets.loss(model.eval(), model, x, x, .3)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_reject_nonfinite_outputs(bad):
    x = torch.tensor([[0]])
    good = Lookup(torch.ones(1, 3)).eval()
    broken = Lookup(torch.tensor([[0., bad, 1.]])).eval()
    for model, reference in ((good, broken), (broken, good)):
        with pytest.raises(FloatingPointError, match="nonfinite"):
            soft_targets.loss(model, reference, x, x, .3)
