import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_frameworks as bench


def test_timing_counts_only_completed_updates(monkeypatch):
    args = bench.parse_args(["--iters", "3", "--timing-warmup", "1"])
    calls = []
    batches = SimpleNamespace(batch_size=2, block_size=8, get=lambda split: (None, None))
    trainer = SimpleNamespace(sync=lambda: calls.append("sync"),
                              step=lambda x, y, scale: calls.append("step") or torch.tensor(1.0))
    monkeypatch.setattr(bench.time, "perf_counter", iter([0.0, 5.0, 7.0]).__next__)
    result = bench.timed_train(trainer, batches, args)
    assert calls == ["sync", "step", "sync", "step", "step", "sync"]
    assert result["timed_tokens"] == 32
    assert result["tokens_per_s"] == 16
    assert result["train_minutes"] == 7 / 60


def test_failure_does_not_read_old_output(tmp_path, monkeypatch):
    path = tmp_path / "old.json"
    path.write_text("{}")
    def fail(*_, **kwargs):
        assert kwargs["check"]
        raise subprocess.CalledProcessError(1, "worker")
    monkeypatch.setattr(bench.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        bench.main(["--synthetic", "--json", str(path)])
    assert path.read_text() == "{}"


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal unavailable")
@pytest.mark.parametrize("recipe", ["baseline", "nanochat-muon"])
def test_matched_update_on_mac(recipe):
    pytest.importorskip("mlx.core", exc_type=ImportError)
    from mlx_train import MLXTrainer
    args = bench.parse_args(["--cpu", "--recipe", recipe])
    cfg = bench.GPTConfig(vocab_size=64, block_size=8, n_layer=1, n_head=2, n_embd=16,
                          dropout=0, qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap)
    torch.manual_seed(13)
    pt = bench.TorchTrainer(bench.GPT(cfg), args)
    torch.manual_seed(13)
    mlx = MLXTrainer(bench.GPT(cfg), args)
    for scale in (1.0, 0.25):
        x, y = torch.randint(64, (2, 2, 8))
        loss = pt.step(x, y, scale)
        assert mlx.step(x, y, scale).item() == pytest.approx(loss.item(), abs=2e-5)
        mlx.sync()
        for a, b in zip(pt.model.parameters(), mlx.torch_model().parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
