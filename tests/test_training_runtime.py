"""Short synthetic end-to-end runs. No conversation logs or external corpora."""
import json
import shlex

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

import ablate
import bench_frameworks as bench
import studio
import train
from fixed_windows import fixed_windows
from model import GPT, GPTConfig


def fixture_data(path):
    path.mkdir()
    Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)})).save(str(path / "tokenizer.json"))
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for g in ("code", "docs"):
            rng.integers(0, 64, size=271, dtype=np.uint16).tofile(path / f"{split}_{g}.bin")
    (path / "meta.json").write_text(json.dumps({"vocab_size": 64, "groups": {"code": {}, "docs": {}}}))
    return path


def test_explicit_flags_take_precedence():
    args = train.parse_args("--softcap 0 --recipe nanochat-muon --muon-lr=0.04 --no-qk-norm --warmup 0".split())
    assert (args.softcap, args.muon_lr, args.qk_norm, args.warmup) == (0, 0.04, False, 0)
    assert args.optimizer == "muon" and args.schedule == "wsd"
    assert train.parse_args(["--recipe", "nanochat-muon"]).softcap == 15
    assert train.parse_args([]).optimizer == "adamw"
    with pytest.raises(SystemExit, match="missing"):
        train.parse_mix("code=0.5,chat=0.5", {"code": {}}, strict=True)


@pytest.mark.parametrize("sampling", ["random", "shuffle"])
def test_isolated_evaluation_and_replay(tmp_path, sampling):
    path = fixture_data(tmp_path / "data")
    mix = {"code": 0.3, "docs": 0.7}
    def sampler():
        return train.Batches(str(path), list(mix), mix, 8, 5, "cpu", seed=42, sampling=sampling)
    a, b, c = sampler(), sampler(), sampler()
    model = GPT(GPTConfig(vocab_size=64, n_layer=1, n_head=2, n_embd=16, block_size=8))
    a.get("train")
    b.get("train")
    train.estimate_loss(model, a, 2)
    c.load_state_dict(a.state_dict())
    for _ in range(16):
        first = a.get("train")
        for other in (b, c):
            second = other.get("train")
            assert other.last_choice == a.last_choice
            assert all(torch.equal(x, y) for x, y in zip(first, second))
            assert torch.equal(second[0][:, 1:], second[1][:, :-1])
    assert a.draws == b.draws == c.draws


@pytest.mark.parametrize("t", [8, 9])
def test_suffix_logits_and_scores(tmp_path, t):
    path = fixture_data(tmp_path / "data")
    model = GPT(GPTConfig(vocab_size=64, n_layer=1, n_head=2, n_embd=16, block_size=t,
                          softcap=15, embed_bottleneck=8)).eval()
    batch = fixed_windows(str(path), ["code"], t, 5)["code"]
    with torch.no_grad():
        full, _ = model(torch.from_numpy(batch.x), return_all_logits=True)
        nll = torch.nn.functional.cross_entropy(full[:, t//2:].reshape(-1, 64),
                                                 torch.from_numpy(batch.y).flatten(), reduction="none")
    sizes = []
    model.lm_head.register_forward_pre_hook(lambda m, x: sizes.append(x[0].shape[0]))
    actual = ablate.evaluate_model(model, str(path), ["code"], 5, "cpu", batch_size=2, head_chunk_size=3)
    assert actual == pytest.approx(batch.scores("code", nll.numpy().reshape(batch.y.shape), "fp32"), rel=1e-6)
    assert sum(sizes) == batch.y.size and max(sizes) <= 3


def training_args(path, out):
    return ["--data", str(path), "--out", str(out), "--device", "cpu", "--n-layer", "2", "--n-head", "2",
            "--n-embd", "16", "--block-size", "8", "--batch-size", "2", "--grad-accum", "2",
            "--max-iters", "6", "--warmup", "1", "--eval-every", "3", "--eval-iters", "1",
            "--sampling", "shuffle", "--recipe", "nanochat-muon", "--muon-batch-size", "2",
            "--dropout", "0.1", "--ema", "0.9", "--mix", "code=0.5,docs=0.5", "--save-every", "3",
            "--fixed-windows", "3", "--target-bpc", "10", "--head-chunk-size", "7"]


def test_branch_matches_uninterrupted_updates(tmp_path):
    path = fixture_data(tmp_path / "data")
    base, fork, alt = [tmp_path / n for n in ("base", "fork", "other")]
    train.main(training_args(path, base) + ["--branch-at", "2"])
    resume = ["--branch-from", str(base / "branch-2.pt")]
    train.main(resume + ["--out", str(fork), "--eval-every", "1"])
    a, b = [torch.load(d / "latest.pt", map_location="cpu", weights_only=True) for d in (base, fork)]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], atol=0, rtol=0)
    assert all(torch.equal(x, y) for x, y in zip(a["ema"], b["ema"]))
    assert a["sampler"] == b["sampler"]
    assert sum(a["sampler"]["draws"].values()) == 6 * 2 * 2 * 8
    run = json.loads((base / "run.json").read_text())
    assert len(run["fixed_scores"]) == 3 and run["target_seconds"] is not None
    assert run["args"]["warmup"] == 1 and run["args"]["dropout"] == 0.1
    train.main(resume + ["--out", str(alt), "--mix", "code=0.9,docs=0.1"])
    other = torch.load(alt / "latest.pt", map_location="cpu", weights_only=True)
    assert other["mix"] != a["mix"] and other["target_mix"] == a["target_mix"]
    assert any(not torch.equal(v, other["model"][k]) for k, v in a["model"].items())
    with pytest.raises(SystemExit):
        train.main(resume + ["--out", str(alt), "--max-iters", "7"])
    (path / "train_code.bin").touch()
    with pytest.raises(SystemExit, match="dataset"):
        train.main(resume + ["--out", str(alt)])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal unavailable")
def test_metal_branch_replay(tmp_path):
    base, fork = tmp_path / "base", tmp_path / "fork"
    flags = training_args(fixture_data(tmp_path / "data"), base)
    train.main(flags + ["--device", "mps", "--branch-at", "2", "--n-kv-head", "1"])
    train.main(["--branch-from", str(base / "branch-2.pt"), "--out", str(fork)])
    a, b = [torch.load(d / "latest.pt", map_location="cpu", weights_only=True) for d in (base, fork)]
    assert a["sampler"] == b["sampler"]
    for k in a["model"]:
        torch.testing.assert_close(a["model"][k], b["model"][k], atol=1e-5, rtol=2e-4)


def test_studio_keeps_effective_batch_and_matches_vocabulary(tmp_path, monkeypatch):
    data = fixture_data(tmp_path / "data")
    report = tmp_path / "report.json"
    measured = []
    def trial(opts, backend):
        assert opts.data != str(data) and opts.synthetic
        assert json.loads((studio.Path(opts.data) / "meta.json").read_text())["vocab_size"] == 64
        measured.append((opts.batch_size, opts.grad_accum, opts.muon_batch_size))
        return {"tokens_per_s": 100 * opts.batch_size + opts.muon_batch_size}
    monkeypatch.setattr(bench, "run_isolated", trial)
    studio.main(["--preset", "tiny", "--device", "cpu", "--data", str(data), "--batches", "2,4",
                 "--repeat", "2", "--report", str(report), "--rows", "8", "--out", str(tmp_path / "new run")])
    assert len(measured) == 8 and all(b * a == 8 for b, a, _ in measured)
    assert measured[:4] == measured[4:][::-1]
    result = json.loads(report.read_text())
    assert result["tokens_per_update"] == 1024
    command = shlex.split(result["command"])
    opts = train.parse_args(command[command.index("train.py") + 1:])
    assert (opts.batch_size, opts.grad_accum, opts.muon_batch_size) == (4, 2, 4)
    assert not (tmp_path / "new run").exists()
    with pytest.raises(SystemExit, match="divide"):
        studio.main(["--plan", "--rows", "5"])


def test_studio_pilot_has_fixed_mix_and_bounded_budget(tmp_path, monkeypatch):
    data = fixture_data(tmp_path / "data")
    report, output = tmp_path / "report.json", tmp_path / "trial"
    flags = ["--pilot", "--device", "cpu", "--data", str(data), "--preset", "medium",
             "--rows", "16", "--batches", "4,8", "--report", str(report), "--out", str(output)]
    with pytest.raises(SystemExit):
        studio.main(flags)
    flags.extend(["--mix", "code=0.6,docs=0.4"])
    studio.main(flags + ["--plan"])
    assert not report.exists() and not output.exists()
    monkeypatch.setattr(bench, "run_isolated", lambda args, _: {"tokens_per_s": 1000 * args.batch_size})
    studio.main(flags)
    result = json.loads(report.read_text())
    cmd = shlex.split(result["command"])
    opts = train.parse_args(cmd[cmd.index("train.py") + 1:])
    assert result["training_tokens"] == opts.max_iters * 8192 == 2097152
    assert result["seconds_at_synthetic_rate"] == result["training_tokens"] / 8000
    assert opts.batch_size == 8 and opts.grad_accum == 2 and opts.warmup == 25
    assert opts.fixed_windows == 64 and opts.eval_every == opts.save_every == 128
    assert opts.strict_mix and opts.mix == opts.eval_mix == result["training_mix"] == flags[-1]
    assert not output.exists()
    original = report.read_bytes()
    with pytest.raises(SystemExit):
        studio.main(flags)
    assert report.read_bytes() == original


def test_benchmark_gradient_accumulation():
    args = bench.parse_args(["--backend", "pytorch", "--device", "cpu", "--grad-accum", "2"])
    torch.manual_seed(17)
    model = GPT(GPTConfig(vocab_size=64, n_layer=1, n_head=2, n_embd=16, block_size=8, dropout=0))
    import copy
    one, two = bench.TorchTrainer(model, args), bench.TorchTrainer(copy.deepcopy(model), args)
    x, y = torch.randint(64, (2, 4, 8))
    one.step(x, y, 1)
    two.step(x[:2], y[:2], 1, accumulate=2, update=False)
    two.step(x[2:], y[2:], 1, accumulate=2)
    for p, q in zip(one.model.parameters(), two.model.parameters(), strict=True):
        torch.testing.assert_close(p, q)


def test_ablation_resumes_only_matching_runs(tmp_path, monkeypatch):
    path = fixture_data(tmp_path / "data")
    plan, results = tmp_path / "plan.toml", tmp_path / "results"
    flags = f"--data {path} --mix code=1 --device cpu --n-layer 1 --n-head 2 --n-embd 16 --block-size 8 " \
            "--batch-size 2 --max-iters 2 --eval-iters 1 --recipe nanochat-muon"
    plan.write_text(f'[base]\nflags = "{flags}"\nquantize=false\n[[experiment]]\nname="trial"\nflags="--softcap 0"\n')
    monkeypatch.setattr("sys.argv", ["ablate.py", "run", "--results-dir", str(results), "--plan", str(plan),
                                     "--windows", "2", "--keep-checkpoints"])
    ablate.main()
    ablate.main()
    row = json.loads(next(results.glob("results-*.jsonl")).read_text())
    assert row["resolved"]["softcap"] == 0 and row["resolved"]["optimizer"] == "muon"
    assert row["fixed_eval_seconds"] > 0 and row["total_seconds"] >= row["train_seconds"]
    plan.write_text(plan.read_text().replace("--softcap 0", "--softcap 5"))
    with pytest.raises(SystemExit, match="Stale"):
        ablate.main()
