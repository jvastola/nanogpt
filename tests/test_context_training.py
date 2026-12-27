"""Small CPU runs for continuing an existing RoPE model at a larger context."""
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from model import GPT, GPTConfig
import train


def inputs(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    tok = Tokenizer(models.WordLevel({f"t{i}": i for i in range(64)}))
    tok.save(str(data / "tokenizer.json"), pretty=True)
    (data / "meta.json").write_text(json.dumps({"vocab_size": 64, "groups": {"chat": {}}}))
    for split in ("train", "val"):
        np.arange(64, dtype=np.uint16).tofile(data / f"{split}_chat.bin")
    cfg = GPTConfig(vocab_size=64, block_size=8, n_layer=2, n_head=2, n_kv_head=1, n_embd=16,
                    dropout=0.0, mlp="leaky_relu2", qk_norm=False, parallel=True)
    base = GPT(cfg).eval()
    source = tmp_path / "source.pt"
    torch.save(dict(config=asdict(cfg), model=base.state_dict(), tokenizer=tok.to_str(),
                    iter=76, optim={"incompatible": True}, best_val=-1), source)
    out = tmp_path / "continued"
    args = ["--extend-context-from", str(source), "--data", str(data), "--block-size", "16",
            "--out", str(out), "--device", "cpu", "--batch-size", "2", "--max-iters", "2",
            "--warmup", "1", "--eval-iters", "1", "--save-every", "1", "--recipe", "nanochat-muon"]
    return args, data, source, base, out


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_extension_keeps_prefix_logits_and_restarts_training(tmp_path, monkeypatch):
    args, data, source, base, out = inputs(tmp_path)
    original = source.read_bytes()
    estimate = train.estimate_loss
    observed = []

    def checked(model, *args):
        observed.append(model.cfg.block_size)
        if len(observed) == 1:
            assert asdict(model.cfg) == {**asdict(base.cfg), "block_size": 16}
            indices = torch.arange(8)[None, :]
            with torch.inference_mode():
                model.eval()
                actual = model(indices, return_all_logits=True)[0]
                expected = base(indices, return_all_logits=True)[0]
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                assert model(torch.arange(16)[None, :], return_all_logits=True)[0].shape == (1, 16, 64)
        return estimate(model, *args)

    monkeypatch.setattr(train, "estimate_loss", checked)
    train.main(args + ["--branch-at", "1"])
    assert observed == [16, 16]
    assert source.read_bytes() == original
    run = json.loads((out / "run.json").read_text())
    assert run["start_iter"] == 0 and run["segment_tokens"] == 64
    assert run["args"]["context_source"] == {"block_size": 8, "iter": 76}
    assert run["args"]["optimizer"] == "muon" and run["args"]["parallel_residual"]
    step = load(out / "latest.pt")
    assert step["iter"] == 2 and step["config"]["block_size"] == 16
    assert step["sampler"]["draws"]["chat"] == 64
    assert any(not torch.equal(tensor, step["model"][k]) for k, tensor in base.state_dict().items())
    # An exact branch carries all state and no longer depends on its original source.
    source.rename(tmp_path / "moved.pt")
    replay = tmp_path / "replay"
    train.main(["--branch-from", str(out / "branch-1.pt"), "--out", str(replay)])
    other = load(replay / "latest.pt")
    for name, weights in step["model"].items():
        torch.testing.assert_close(other["model"][name], weights, rtol=0, atol=0)
    assert other["sampler"] == step["sampler"]
    # A new stage can continue directly from the previous stage's final weights.
    next_stage = tmp_path / "next"
    train.main(args + ["--extend-context-from", str(out / "latest.pt"), "--out", str(next_stage),
                       "--block-size", "32", "--batch-size", "1"])
    next_run = json.loads((next_stage / "run.json").read_text())
    assert next_run["args"]["context_source"] == {"block_size": 16, "iter": 2}
    assert next_run["tokens_per_iter"] == run["tokens_per_iter"]
    assert load(next_stage / "latest.pt")["config"]["block_size"] == 32


@pytest.mark.parametrize("extra", [
    ["--block-size", "8"], ["--block-size", "4"], ["--n-head", "1"], ["--qk-norm"],
    ["--mlp", "gelu"], ["--resume"], ["--branch-from", "missing"],
])
def test_extension_rejects_incompatible_settings(tmp_path, extra):
    args, _, _, _, out = inputs(tmp_path)
    with pytest.raises(SystemExit):
        train.main(args + extra)
    assert not out.exists()


def test_requires_explicit_new_window_and_output(tmp_path):
    args, _, source, _, out = inputs(tmp_path)
    for key in ("--out", "--block-size"):
        index = args.index(key)
        with pytest.raises(SystemExit):
            train.main(args[:index] + args[index + 2:])
    with pytest.raises(SystemExit, match="new output"):
        train.main(args + ["--out", str(source.parent)])
    assert not out.exists()


@pytest.mark.parametrize("failure", ["tokenizer", "missing", "vocab", "short", "token"])
def test_rejects_bad_training_data_before_writing(tmp_path, failure):
    args, data, source, _, out = inputs(tmp_path)
    if failure == "tokenizer":
        Tokenizer(models.WordLevel({f"other{i}": i for i in range(64)})).save(str(data / "tokenizer.json"))
    elif failure == "missing":
        state = load(source)
        del state["tokenizer"]
        torch.save(state, source)
    elif failure == "vocab":
        (data / "meta.json").write_text(json.dumps({"vocab_size": 65, "groups": {"chat": {}}}))
    elif failure == "short":
        np.arange(16, dtype=np.uint16).tofile(data / "val_chat.bin")
    else:
        np.arange(65, dtype=np.uint16).tofile(data / "train_chat.bin")
    with pytest.raises((SystemExit, ValueError), match="tokenizer|vocabulary|needs at least"):
        train.main(args)
    assert not out.exists()
