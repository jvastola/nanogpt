"""The same next-token pairs must be scored once, however windows are grouped."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from score_data import score_docs


class CopyModel:
    """Only repeated tokens get loss below 0.05."""
    cfg = SimpleNamespace(block_size=5)

    def __init__(self):
        self.inputs = self.targets = 0

    def hidden(self, ids):
        self.inputs += ids.numel()
        return ids.unsqueeze(-1)

    def head(self, hidden):
        self.targets += len(hidden)
        return torch.nn.functional.one_hot(hidden[:, 0], 8).float() * 8


@pytest.mark.parametrize("cap", [1, 2, 6, 12, 101])
@pytest.mark.parametrize("batch", [1, 7, 32])
def test_window_index_and_segmented_sums(tmp_path, cap, batch):
    # Include empty documents, long runs, partial windows, repeated IDs within
    # a batch, multiple sorting tiles and an unterminated tail.
    docs = [[1] * 17 + [0], [0], [2, 0], [3, 4, 3, 3, 4, 0]] * 90
    path = tmp_path / "stream.bin"
    np.array([t for doc in docs for t in doc] + [6, 7], dtype=np.uint16).tofile(path)
    ids = np.memmap(path, mode="r", dtype=np.uint16)
    counts = np.array([min(cap, len(d)) - 1 for d in docs])
    repeats = np.array([sum(a == b for a, b in zip(d, d[1:cap])) for d in docs])
    memo = repeats / counts.clip(min=1)
    loss = np.where(counts, np.log1p(7 * np.exp(-8)) + 8 * (1 - memo), 0)
    cuts = np.cumsum(list(map(len, docs)))
    work = []
    for bucket in [False, True]:
        model = CopyModel()
        s, c, actual, share, n = score_docs(model, ids, 0, cap, "cpu", batch, bucket=bucket, head_chunk_size=13)
        np.testing.assert_array_equal(s, np.r_[0, cuts[:-1]])
        np.testing.assert_array_equal(c, cuts)
        np.testing.assert_array_equal(n, counts)
        np.testing.assert_allclose(share, memo)
        np.testing.assert_allclose(actual, loss, atol=1e-6)
        assert model.targets == counts.sum()
        work.append(model.inputs)
    if batch > 1 and cap > 2:
        assert work[1] < work[0]


@pytest.mark.parametrize("ids", [[], [1, 2, 3]])
def test_no_complete_document(ids):
    assert all(x.size == 0 for x in score_docs(CopyModel(), np.array(ids), 0, 100, "cpu"))
