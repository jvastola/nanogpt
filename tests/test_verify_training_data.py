import json
import shutil

import numpy as np
import pytest
from tokenizers import Tokenizer, models

from verify_training_data import STREAMS, verify


def write(path, tokens):
    np.asarray(tokens, dtype=np.uint16).tofile(path)


@pytest.fixture
def pair(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    tok = Tokenizer(models.WordLevel({"<|endoftext|>": 0, "a": 1, "b": 2, "c": 3}))
    tok.save(str(old / "tokenizer.json"))
    counts = {name: {"train_tokens": 4, "val_tokens": 4} for name in STREAMS}
    (old / "meta.json").write_text(json.dumps({"tokenizer": "v2", "vocab_size": 4, "groups": counts}))
    for name in STREAMS:
        write(old / f"train_{name}.bin", [1, 2, 3, 0])
        write(old / f"val_{name}.bin", [1, 0, 2, 0])
    shutil.copytree(old, new)
    write(new / "val_chat.bin", [2, 0, 1, 0])
    return new, old


def test_preserves_reordered_validation(pair):
    report = verify(*pair, block_size=2)
    assert report["previous_val_docs_still_identical"] == 2
    assert report["nonchat_files_unchanged"] == 14
    assert report["train_tokens"] == 32


def test_rebuilt_validation_still_protects_original(pair):
    new, old = pair
    write(new / "val_chat.bin", [2, 0, 3, 0])
    with pytest.raises(ValueError, match="validation chats missing"):
        verify(new, old, 2)
    assert verify(new, old, 2, rebuilt_chat=True)["previous_val_docs_still_identical"] == 1
    write(new / "train_chat.bin", [1, 0, 1, 0])
    with pytest.raises(ValueError, match="previous validation chats found"):
        verify(new, old, 2, rebuilt_chat=True)


@pytest.mark.parametrize(("name", "tokens", "error"), [
    ("train_chat", [1, 0, 3, 0], "cross the split"),
    ("train_chat", [1, 0, 0, 0], "empty chat"),
    ("train_chat", [1, 0, 1, 1], "missing final"),
    ("train_chat", [4, 0, 1, 0], "outside vocabulary"),
    ("train_chat", [1, 0], "invalid size"),
    ("val_rust", [1, 0, 3, 0], "non-chat stream"),
])
def test_detects_corrupt_streams(pair, name, tokens, error):
    write(pair[0] / f"{name}.bin", tokens)
    with pytest.raises(ValueError, match=error):
        verify(*pair, block_size=2)


def test_detects_changed_tokenizer_bytes(pair):
    path = pair[0] / "tokenizer.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="tokenizer bytes"):
        verify(*pair, block_size=2)
