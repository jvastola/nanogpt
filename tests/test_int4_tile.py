import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from int4_tile import layer, pack, requantize, unpack, vectors


def test_packed_nibble_order_and_signed_extremes():
    w = np.array([[-8, 7, -1, 0, 1, -2]], dtype=np.int8)
    assert pack(w).tolist() == [[0x78, 0x0F, 0xE1]]
    np.testing.assert_array_equal(unpack(pack(w)), w)
    with pytest.raises(ValueError, match="INT4"):
        pack(np.array([[-9, 8]], dtype=np.int8))


def test_rounding_clipping_and_saturation():
    acc = np.array([[-999, -5, -3, -1, 0, 1, 3, 5, 999]], dtype=np.int32)
    scales = np.full(acc.shape[1], 0.5, dtype=np.float16)
    assert requantize(acc, scales).tolist() == [[-128, -2, -2, 0, 0, 0, 2, 2, 127]]
    assert requantize(acc, scales, relu2=True).tolist() == [[0, 0, 0, 0, 0, 0, 0, 0, 127]]
    # The first two exact half-integers are 0.5 and 4.5 after the square.
    scales = np.array([1, 1, 2**-24, 65504], dtype=np.float16)
    acc = np.array([[8, 24, 2**20, 2**20]], dtype=np.int32)
    assert requantize(acc, scales, relu2=True).tolist() == [[0, 4, 0, 127]]
    x = np.full((1, 1024), -128, dtype=np.int8)
    w = np.full((1, 1024), -8, dtype=np.int8)
    acc, out = layer(x, pack(w), np.ones(1, dtype=np.float16), tile=17)
    assert acc.item() == 2**20 and out.item() == 127


def test_mlp_vectors_against_untiled_reference():
    data = vectors(rows=3, tile=43)
    assert data["fc_w4"].nbytes + data["proj_w4"].nbytes == 256 * 1024
    assert data["fc_scale"].nbytes + data["proj_scale"].nbytes == 2560
    x = data["x"]
    for name in ("fc", "proj"):
        w = unpack(data[f"{name}_w4"])
        acc = x.astype(np.int64) @ w.astype(np.int64).T
        np.testing.assert_array_equal(acc, data[f"{name}_acc"])
        h = acc * data[f"{name}_scale"].astype(np.float64) / 128
        if name == "fc":
            h = np.maximum(h, 0) ** 2
        x = np.clip(np.rint(h * 128), -128, 127).astype(np.int8)
        np.testing.assert_array_equal(x, data[f"{name}_out"])
