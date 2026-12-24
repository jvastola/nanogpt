"""Synthetic train-only JEPA experiment, including controls and leakage checks."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from chat import load
import jepa
import prepare as P
from model import GPT, GPTConfig


def fixture(path):
    tokens = P.SPECIAL_TOKENS + ["one", "two", "three", "four", "[... 50 chars ...]", "[... 20 chars of diff ...]"]
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}))
    tok.save(str(path / "tokenizer.json"))
    torch.manual_seed(32)
    cfg = GPTConfig(vocab_size=len(tokens), block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0)
    model = GPT(cfg)
    torch.save(dict(model=model.state_dict(), config=asdict(cfg), tokenizer=tok.to_str()), path / "base.pt")
    return model, tok


def test_pair_boundaries_clipping_and_train_only(tmp_path):
    _, tok = fixture(tmp_path)
    encode = lambda *tokens: [tok.token_to_id(t) for t in tokens]
    user, call, stop, end, commit, file = encode(P.USER, P.TOOL_CALL, P.END_TOOL_CALL, P.EOT, P.COMMIT, P.FILE)
    a, b, c, d, clipped, cut_diff = encode("one", "two", "three", "four", "[... 50 chars ...]", "[... 20 chars of diff ...]")
    np.array([user, call, a, end, stop, end,  # malformed call crossing a document boundary
              user, call, clipped, stop, end, user, call, a, b, c, d, stop, end,  # clipped or too long
              user, call, a, stop, end, user, call, a, stop, end,  # duplicate
              user, d, d, d, call, b, stop, end], dtype=np.uint16).tofile(tmp_path / "train_chat.bin")
    np.array([user, call, c, stop, end], dtype=np.uint16).tofile(tmp_path / "val_chat.bin")
    assert jepa.pairs(tmp_path, "chat", tok, 5, 8) == [([user, call], [a, stop]), ([d, d, d, call], [b, stop])]
    np.array([commit, a, file, b, c, end, commit, a, file, cut_diff, end,
              commit, d, file, a, b, c, d, end], dtype=np.uint16).tofile(tmp_path / "train_history.bin")
    assert jepa.pairs(tmp_path, "history", tok, 5, 8) == [([commit, a, file], [b, c])]


def test_causal_boundary_token_parity_and_cache_identity(tmp_path):
    model, _ = fixture(tmp_path)
    examples = [([1, 2], [3, 4, 5]), ([1, 2], [7, 6])]
    token_loss, visible = jepa.forward(model, examples, "cpu")
    torch.testing.assert_close(visible[0], visible[1])
    torch.testing.assert_close(visible[0], model.hidden(torch.tensor([[1, 2]]))[0, -1])
    inputs = torch.tensor([[1, 2, 3, 4], [1, 2, 7, 0]])
    targets = torch.tensor([[-1, 3, 4, 5], [-1, 7, 6, -1]])
    torch.testing.assert_close(token_loss, model(inputs, targets)[1])
    args = SimpleNamespace(init=tmp_path / "base.pt", data=tmp_path, batch_size=2)
    vectors, cached = jepa.frozen_targets(model, examples, args, "cpu")
    assert not cached and not vectors.requires_grad
    single = model.ln_f(model.hidden(torch.tensor([[7, 6]]))).mean(1)
    torch.testing.assert_close(vectors[1], torch.nn.functional.normalize(single)[0])
    assert jepa.frozen_targets(model, examples, args, "cpu")[1]
    assert not jepa.frozen_targets(model, examples[::-1], args, "cpu")[1]
    args.init.write_bytes(b"changed checkpoint")
    assert not jepa.frozen_targets(model, examples, args, "cpu")[1]


def test_three_arms_compatible_checkpoint(tmp_path):
    _, tok = fixture(tmp_path)
    ids = [tok.token_to_id(t) for word in ("one", "two", "three", "four")
           for t in (P.USER, word, P.ASSISTANT, P.TOOL_CALL, word, P.END_TOOL_CALL, P.EOT)]
    np.array(ids, dtype=np.uint16).tofile(tmp_path / "train_chat.bin")
    args = ["--init", str(tmp_path / "base.pt"), "--data", str(tmp_path), "--iters", "1",
            "--batch-size", "3", "--device", "cpu"]
    stats = {}
    for mode in ("token", "true", "shuffled"):
        out = tmp_path / mode
        stats[mode] = jepa.main(args + ["--mode", mode, "--out", str(out)])
        model, _, ckpt = load(out, tmp_path, "cpu")
        assert ("predictor" in ckpt) == (mode != "token")
        assert model.cfg.block_size == 8
        assert stats[mode]["last_token_loss"] == stats["token"]["last_token_loss"]
    assert not stats["true"]["cache_hit"] and stats["shuffled"]["cache_hit"]
    assert stats["true"]["train_target_variance"] > 0
    assert stats["true"]["last_aux_loss"] != pytest.approx(stats["shuffled"]["last_aux_loss"])
