"""Seeded parity against the original row-by-row SFT sampler."""

import numpy as np
import pytest
import torch

from sft import SFTBatches


def reference(batch, rng):
    t = batch.T
    x = np.empty((batch.B, t), dtype=np.int64)
    y = np.empty_like(x)
    for i, (s, e) in enumerate(batch.spans[rng.randint(0, len(batch.spans), batch.B)]):
        if e - s + 1 >= t:
            start = rng.randint(max(0, s - 16), e - t + 2)
        else:
            start = max(0, e + 1 - t)
        start = min(start, len(batch.ids) - t - 1)
        x[i] = batch.ids[start:start + t]
        y[i] = batch.ids[start + 1:start + t + 1]
        y[i, batch.mask[start + 1:start + t + 1] == 0] = -1
    return torch.from_numpy(x), torch.from_numpy(y)


@pytest.mark.parametrize("spans", [
    [(2, 6), (32, 33), (93, 95)],                          # short, clipped at both ends
    [(1, 16), (21, 60), (70, 95)],                        # long, including exact length
    [(2, 6), (12, 30), (34, 35), (42, 75), (93, 95)],    # mixed draw order
])
def test_seeded_batches_and_rng_continuation(spans):
    ids = np.arange(96, dtype=np.uint16)
    mask = np.zeros_like(ids, dtype=np.uint8)
    for s, e in spans:
        mask[s:e + 1] = 1
    batch = SFTBatches(ids, mask, np.array(spans), 16, 32, "cpu")
    rng, serial = np.random.RandomState(17), np.random.RandomState(17)
    for _ in range(10):
        torch.testing.assert_close(batch.get(rng), reference(batch, serial), atol=0, rtol=0)
    np.testing.assert_array_equal(rng.randint(0, 2**31, 128), serial.randint(0, 2**31, 128))
