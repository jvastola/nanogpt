"""Cold-process overlap cache checks on synthetic uint16 streams."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fixed_windows as fw  # noqa: E402
import prepare  # noqa: E402


@pytest.fixture
def corpus(tmp_path):
    tokens = prepare.SPECIAL_TOKENS + [f"word{i}" for i in range(128)]
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(tokens)}))
    tok.save(str(tmp_path / "tokenizer.json"))
    # Three 8-token windows, with the first suffix present only in the other stream.
    ids = np.arange(20, 53, dtype=np.uint16)
    ids[0] = tok.token_to_id(prepare.ASSISTANT)
    ids[17] = tok.token_to_id(prepare.TOOL)
    ids.tofile(tmp_path / "val_chat.bin")
    ids[::-1].tofile(tmp_path / "val_code.bin")
    ids[5:9].tofile(tmp_path / "train_code.bin")
    return tmp_path


def test_disk_hit_skips_training_scan_and_keeps_only_mask(corpus, monkeypatch):
    first = fw.fixed_windows(corpus, ["chat", "code"], 8, 3)
    np.testing.assert_array_equal(first["chat"].clean, [False, True, True])
    np.testing.assert_array_equal(first["code"].clean, [True, True, True])
    path, = (corpus / ".overlap-cache").iterdir()
    assert path.stat().st_size == 32 + 6
    assert path.read_bytes()[32:] == bytes([1, 0, 0, 0, 0, 0])
    fw._prepare.cache_clear()
    monkeypatch.setattr(fw, "training_matches", lambda *args: pytest.fail("unexpected scan"))
    reused = fw.fixed_windows(corpus, ["chat", "code"], 8, 3)
    for stream in first:
        np.testing.assert_array_equal(reused[stream].clean, first[stream].clean)


def test_train_replacement_and_new_stream_invalidate_both_caches(corpus):
    np.testing.assert_array_equal(fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean, [False, True, True])
    source = corpus / "train_code.bin"
    replacement = corpus / "replacement"
    np.arange(33, 37, dtype=np.uint16).tofile(replacement)
    os.utime(replacement, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    replacement.replace(source)
    np.testing.assert_array_equal(fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean, [True, False, True])
    np.arange(41, 45, dtype=np.uint16).tofile(corpus / "train_extra.bin")
    np.testing.assert_array_equal(fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean, [True, False, False])


def test_masks_are_specific_to_suffixes_and_window_parameters(corpus):
    streams = ("chat",)
    signature = fw._signature(corpus, streams)
    for start in [25, 26]:
        targets = np.arange(start, start + 4, dtype=np.uint16)[None, :]
        assert fw._cached_matches(targets, signature, streams, 8, 1).item() == (start == 25)
    fw._cached_matches(targets, signature, streams, 7, 1)
    fw._cached_matches(targets, signature, streams, 8, 2)
    assert len(list((corpus / ".overlap-cache").glob("*.mask"))) == 4


def test_corrupt_mask_recomputed_and_read_only_falls_back(corpus, monkeypatch):
    expected = fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean.copy()
    path, = (corpus / ".overlap-cache").iterdir()
    good = path.read_bytes()
    path.write_bytes(good[:-1] + b"\1")
    fw._prepare.cache_clear()
    assert np.array_equal(fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean, expected)
    assert path.read_bytes() == good
    path.unlink()
    fw._prepare.cache_clear()

    def readonly(*args, **kwargs):
        raise PermissionError("read-only dataset")

    monkeypatch.setattr(fw.tempfile, "NamedTemporaryFile", readonly)
    np.testing.assert_array_equal(fw.fixed_windows(corpus, ["chat"], 8, 3)["chat"].clean, expected)
    assert not path.exists()


def test_concurrent_mask_publication_has_no_partial_files(tmp_path):
    path = tmp_path / "cache" / "test.mask"
    payloads = [bytes([i]) * 5000 for i in range(10)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda payload: fw._save_mask(path, payload), payloads))
    assert path.read_bytes() in payloads
    assert list(path.parent.iterdir()) == [path]


def test_sparse_roles_match_full_forward_fill_across_long_gaps(corpus, monkeypatch):
    tok = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    ids = np.full(130_000, 40, dtype=np.uint16)
    ids[7] = tok.token_to_id(prepare.ASSISTANT)
    ids[300] = tok.token_to_id(prepare.ULTRA)
    ids[43004] = tok.token_to_id(prepare.TOOL_CALL)
    ids[84000] = tok.token_to_id(prepare.END_TOOL_CALL)
    ids[122000] = tok.token_to_id(prepare.END)
    starts = np.array([1, 200, 43000, 63000, 84900, 129990])
    pos = starts[:, None] + np.arange(6)
    original = prepare.role_ids
    expected = original(ids, tok)[pos]

    def bounded(inputs, tokenizer):
        assert len(inputs) == pos.size + len(starts)
        return original(inputs, tokenizer)

    monkeypatch.setattr(prepare, "role_ids", bounded)
    np.testing.assert_array_equal(fw._scored_roles(ids, tok, starts, ids[pos]), expected)
