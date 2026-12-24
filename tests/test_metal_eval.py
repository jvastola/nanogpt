import pytest
import torch

import ablate
import bench_eval_head as bench
from metal_eval import capped_loss
from model import GPT, GPTConfig

metal = pytest.mark.skipif(not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
                           reason="needs MPS with compile_shader")


def test_strict_fp32_gate_and_eval_only():
    for a, b in [(1e-6, 0.), (1.001e-6, 1e-6), (100.001, 100.), (float("nan"), 0.),
                 (float("inf"), -float("inf"))]:
        with pytest.raises(AssertionError):
            bench.check(torch.tensor([a]), torch.tensor([b]))
    with pytest.raises(RuntimeError, match="no_grad"):
        capped_loss(torch.rand(2, 5), torch.tensor([1, 2]))
    with pytest.raises(ValueError, match="MPS"):
        ablate.evaluate_model(GPT(GPTConfig(n_layer=1, n_head=1, n_embd=8)), "", [], 1, "cpu", metal_eval=True)


@metal
@torch.no_grad()
def test_metal_cases_and_fallback():
    for _, x, y in bench.cases():
        x, y = x.to("mps"), y.to("mps")
        bench.check(capped_loss(x, y), bench.reference(x, y))
    # A transfer can densify a slice. Construct non-dense views on device as well.
    x = torch.randn((23, 2020), device="mps")[:, 1::2]
    y = torch.randint(1010, (46,), device="mps")[1::2]
    assert not x.is_contiguous() and not y.is_contiguous()
    bench.check(capped_loss(x, y), bench.reference(x, y))
    x = torch.full((2, 513), -22., device="mps")
    x[:, 2] = 25.
    for labels in ([2, 2], [-100, 1]):
        y = torch.tensor(labels, device="mps")
        torch.testing.assert_close(capped_loss(x, y), bench.reference(x, y), rtol=0, atol=0)


@metal
def test_fixed_window_integration(tmp_path):
    bench.synthetic_data(tmp_path, tokens=4096, vocab=259)
    model = GPT(GPTConfig(n_layer=1, n_embd=32, n_head=2, block_size=9, vocab_size=259,
                          softcap=15, embed_bottleneck=16)).eval().to("mps")
    args = (model, str(tmp_path), ["code"], 5, "mps")
    expected = ablate.evaluate_model(*args, batch_size=2, head_chunk_size=7)
    assert ablate.evaluate_model(*args, batch_size=2, head_chunk_size=7,
                                 metal_eval=True) == pytest.approx(expected, rel=1e-6)
