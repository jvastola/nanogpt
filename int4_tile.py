"""CPU reference and synthetic test vectors for the tiny 256 → 1024 → 256 ReLU² MLP.

    uv run python int4_tile.py --out bench/int4-mlp.npz

Each row stores two signed INT4 weights per byte, low nibble first, and one
positive FP16 scale. Activations are signed INT8 multiples of 1/128. Compare
both INT32 accumulators and both requantized activations with the NPZ arrays.
This is an arithmetic reference only. No trained data or hardware is needed.
"""

import argparse
from pathlib import Path

import numpy as np


def pack(weights):
    """Pack consecutive pairs along the input dimension in two's complement."""
    if weights.dtype != np.int8 or weights.ndim != 2 or weights.shape[1] % 2:
        raise ValueError("expected INT8 matrix with even input width")
    if (weights < -8).any() or (weights > 7).any():
        raise ValueError("weight outside signed INT4 range")
    nibble = weights.view(np.uint8) & 15
    return nibble[:, ::2] | (nibble[:, 1::2] << 4)


def unpack(packed):
    if packed.dtype != np.uint8 or packed.ndim != 2:
        raise ValueError("expected packed byte matrix")
    nibbles = np.stack([packed & 15, packed >> 4], axis=-1).reshape(len(packed), -1)
    return (nibbles ^ 8).astype(np.int8) - 8


def requantize(acc, scales, *, relu2=False):
    """Integer-only scaling after exact FP16 decoding, nearest even, then saturation."""
    if scales.shape != (acc.shape[1],) or scales.dtype != np.float16:
        raise ValueError("expected one FP16 scale per output row")
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("scales must be positive and finite")
    num, den = np.asarray([float(s).as_integer_ratio() for s in scales], dtype=np.int64).T
    value = acc.astype(np.int64) * num
    if relu2:
        # The real activation is value/(128*den). Clip at 1 before squaring
        # so even a subnormal scale (den <= 2**24) fits signed INT64.
        value = np.clip(value, 0, 128 * den) ** 2
        den = 128 * den ** 2
    quotient, remainder = np.divmod(value, den)
    up = (2 * remainder > den) | ((2 * remainder == den) & (quotient % 2 == 1))
    return np.clip(quotient + up, -128, 127).astype(np.int8)


def layer(x, packed, scales, *, tile=64, relu2=False):
    """Accumulate tiles over the input axis. Only requantize the final sum."""
    if x.dtype != np.int8 or x.ndim != 2 or not 0 < x.shape[1] <= 1024 or tile <= 0:
        raise ValueError("expected INT8 inputs up to 1024 wide and a positive tile width")
    w = unpack(packed)
    if w.shape[1] != x.shape[1]:
        raise ValueError("inconsistent input width")
    # At most 1024 products of magnitude 128 * 8, safely within INT32.
    acc = np.zeros((len(x), len(w)), dtype=np.int32)
    for i in range(0, x.shape[1], tile):
        acc += x[:, i:i+tile].astype(np.int32) @ w[:, i:i+tile].astype(np.int32).T
    return acc, requantize(acc, scales, relu2=relu2)


def vectors(seed=1337, rows=8, tile=64):
    rng = np.random.default_rng(seed)
    x = rng.integers(-128, 128, (rows, 256), dtype=np.int8)
    out = {"x": x, "activation_scale": np.float16(1/128)}
    for name, width in (("fc", 1024), ("proj", 256)):
        packed = pack(rng.integers(-8, 8, (width, x.shape[1]), dtype=np.int8))
        scales = (rng.integers(1, 16, width) / 512).astype(np.float16)
        acc, x = layer(x, packed, scales, tile=tile, relu2=name == "fc")
        out.update({f"{name}_w4": packed, f"{name}_scale": scales, f"{name}_acc": acc, f"{name}_out": x})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("bench/int4-mlp.npz"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tile", type=int, default=64)
    parser.add_argument("--rows", type=int, default=8)
    args = parser.parse_args()
    if args.rows < 1 or args.tile < 1 or args.seed < 0 or args.out.suffix != ".npz":
        parser.error("use positive rows and tile, a nonnegative seed and an .npz output")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **vectors(args.seed, args.rows, args.tile))
    print(f"Wrote {args.rows} synthetic CPU reference rows to {args.out}")
