import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_frameworks as bench
import compute_runtime as runtime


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
    assert result["warmup_seconds"] == 5
    assert result["timed_seconds"] == 2
    assert not result["stage_seconds"]


def test_geometry_and_device_selection(monkeypatch):
    monkeypatch.setattr(bench.train, "pick_device", lambda request: "cuda")
    args = bench.parse_args(["--backend", "pytorch", "--preset", "small", "--batch-size", "64",
                             "--block-size", "512", "--n-layer", "8", "--n-head", "8", "--n-embd", "512"])
    assert (args.n_layer, args.n_head, args.n_embd, args.block_size, args.batch_size) == (8, 8, 512, 512, 64)
    assert args.device == "cuda"
    assert bench.parse_args(["--cpu"]).device == "cpu"
    assert bench.parse_args(["--device", "cpu"]).cpu
    assert bench.parse_args([]).device == "mps"


@pytest.mark.parametrize("flags", [
    "--device cuda --backend mlx", "--precision bf16 --backend both", "--backend mlx --compile",
    "--muon-batch-size 2", "--muon-batch-size 0", "--block-size 0", "--n-embd 12 --n-head 4",
    "--batch-size -2", "--eval-batch-size 0", "--head-chunk-size -1", "--cpu --device mps"
])
def test_reject_incompatible_options(flags):
    with pytest.raises(SystemExit):
        bench.parse_args(flags.split())


def test_runtime_controls(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append("mps"))
    for device in ("cpu", "cuda:1", "mps"):
        runtime.synchronize(device)
    assert calls == ["cuda:1", "mps"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    for device in ("cuda", "mps"):
        with pytest.raises(ValueError, match="unavailable"):
            runtime.validate_precision(device, "fp32")
    with pytest.raises(ValueError, match="precision"):
        runtime.validate_precision("cpu", "unknown")
    # Simulate a runtime that accepts BF16 but silently executes the projection in FP32.
    monkeypatch.setattr(runtime, "autocast", lambda *args: runtime.nullcontext())
    with pytest.raises(ValueError, match="BF16"):
        runtime.validate_precision("cpu", "bf16")


def test_cpu_profile_and_chunked_head(tmp_path, monkeypatch):
    bench.synthetic_data(tmp_path)
    flags = ["--backend", "pytorch", "--device", "cpu", "--data", str(tmp_path),
             "--iters", "2", "--timing-warmup", "1", "--windows", "2", "--block-size", "8",
             "--batch-size", "2", "--n-layer", "1", "--n-head", "2", "--n-embd", "16"]
    plain = bench.run_worker(bench.parse_args(flags))
    compiled = []
    monkeypatch.setattr(torch, "compile", lambda fn: compiled.append(fn) or fn)
    args = bench.parse_args(flags + ["--profile-stages", "--head-chunk-size", "5", "--eval-batch-size", "1",
                                     "--compile"])
    row = bench.run_worker(args)
    assert len(compiled) == 1 and row["compiled"]
    assert row["timed_tokens"] == 16 and row["runtime"] == "cpu"
    assert row["score"] == pytest.approx(plain["score"], abs=2e-5)
    assert row["total_seconds"] >= row["train_seconds"] + row["eval_seconds"]
    assert row["stage_seconds"].keys() == {"sampling", "transfer", "forward", "backward", "optimizer"}
    assert 0 < sum(row["stage_seconds"].values()) <= row["timed_seconds"]
    assert row["peak_device_bytes"] is None
    assert "Synchronized stage" in bench.report([row], args)
    json.dumps(row, allow_nan=False)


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
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_matched_update_on_mac(recipe, device):
    pytest.importorskip("mlx.core", exc_type=ImportError)
    from mlx_train import MLXTrainer
    args = bench.parse_args(["--device", device, "--recipe", recipe])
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
            torch.testing.assert_close(a.cpu(), b, atol=2e-5, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("recipe", ["baseline", "nanochat-muon"])
def test_matched_cuda_update(recipe):
    args = bench.parse_args(["--device", "cuda", "--backend", "pytorch", "--recipe", recipe])
    cfg = bench.GPTConfig(vocab_size=64, block_size=8, n_layer=1, n_head=2, n_embd=16,
                          dropout=0, qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap)
    torch.manual_seed(13)
    gpu = bench.TorchTrainer(bench.GPT(cfg), args)
    torch.manual_seed(13)
    cpu = bench.TorchTrainer(bench.GPT(cfg), bench.parse_args(["--cpu", "--recipe", recipe]))
    for scale in (1.0, 0.25):
        x, y = torch.randint(64, (2, 2, 8))
        assert gpu.step(x, y, scale).item() == pytest.approx(cpu.step(x, y, scale).item(), abs=2e-5)
        gpu.sync()
        for a, b in zip(gpu.model.parameters(), cpu.model.parameters(), strict=True):
            torch.testing.assert_close(a.cpu(), b, atol=2e-5, rtol=2e-4)
