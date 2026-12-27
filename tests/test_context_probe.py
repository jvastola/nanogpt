import json
from dataclasses import asdict
import sys

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

import chat_roles
import context_probe
from fixed_windows import Windows
from model import GPT, GPTConfig
from prepare import ASSISTANT, EOT


def tiny():
    torch.manual_seed(18)
    return GPT(GPTConfig(block_size=11, vocab_size=32, n_layer=1, n_head=2, n_embd=8))


def test_identical_targets_and_single_document_only(tmp_path):
    model = tiny()
    ids = np.arange(8 * 12).reshape(8, 12) % 27 + 1
    ids[1, 1] = 0   # EOT in long prefix, outside short input
    ids[2, -1] = 0  # EOT in last target
    keep = np.ones(8, dtype=bool)
    keep[3] = False  # fixed window overlaps train
    roles = np.full((8, 6), chat_roles.ANSWER)
    roles[4, -3:] = chat_roles.TRACE
    roles[6, -2] = chat_roles.USER
    train = tmp_path / "train_chat.bin"
    ids[5, -3:].astype(np.uint16).tofile(train)  # tail alone overlaps train
    docs = np.repeat(np.array([0, 1, 1, 2, 2, 3, 4, 4])[:, None], 6, axis=1)
    batch = Windows(ids[:, :-1], ids[:, -6:], 1.0, np.ones(8), clean=keep,
                    detailed_roles=roles, documents=docs)
    result = context_probe.probe(model, batch, 0, [train], 6, batch_size=2, reference=tiny())
    assert result["kept_windows"] == 3 and result["single_document_windows"] == 6
    assert result["answer_tokens"] == 8 and result["documents"] == 2
    # Independent reference. Forward exactly the prefix before each scored token.
    with torch.no_grad():
        for name, start in (("short", 5), ("native", 0)):
            bits = []
            for row in (0, 6, 7):
                for pos in (9, 10, 11):
                    if row == 6 and pos == 10:
                        continue
                    x = torch.from_numpy(ids[row:row+1, start:pos])
                    logits = model(x)[0][0, -1]
                    bits.append(-torch.log2(logits.softmax(-1)[ids[row, pos]]).item())
            assert result[name + "_bpt"] == pytest.approx(np.mean(bits))
            doc_mean = (np.mean(bits[:3]) + np.mean(bits[3:])) / 2
            assert result[name + "_doc_bpt"] == pytest.approx(doc_mean)
    assert result["gain_bpt"] == result["short_bpt"] - result["native_bpt"]
    assert result["base_short_bpt"] == result["short_bpt"]
    assert result["base_extended_bpt"] == result["native_bpt"]
    with pytest.raises(ValueError, match="native context"):
        context_probe.probe(model, batch, 0, [train], 11)
    keep[:] = False
    with pytest.raises(ValueError, match="no eligible"):
        context_probe.probe(model, batch, 0, [train], 6)


def test_cli_persists_aggregate_only_and_rejects_tokenizer_mismatch(tmp_path, monkeypatch, capsys):
    model = tiny()
    tok = Tokenizer(models.WordLevel({EOT: 0, ASSISTANT: 1, "private": 2, "train": 3}))
    tok.save(str(tmp_path / "tokenizer.json"))
    np.array([1] + [2] * 34, dtype=np.uint16).tofile(tmp_path / "val_chat.bin")
    np.full(40, 3, dtype=np.uint16).tofile(tmp_path / "train_chat.bin")
    path = tmp_path / "tiny.pt"
    torch.save(dict(model=model.state_dict(), config=asdict(model.cfg), tokenizer=tok.to_str()), path)
    report = tmp_path / "save.json"
    monkeypatch.setattr(sys, "argv", ["context_probe.py", "--data", str(tmp_path), "--checkpoint",
                                     str(path), "--short", "6", "--save", str(report)])
    context_probe.main()
    stdout = capsys.readouterr().out
    assert "private" not in stdout and stdout == report.read_text()
    assert json.loads(stdout)["answer_tokens"] == 6
    tok.add_tokens(["different"])
    tok.save(str(tmp_path / "tokenizer.json"))
    with pytest.raises(SystemExit):
        context_probe.main()
    assert "tokenizer differ" in capsys.readouterr().err
