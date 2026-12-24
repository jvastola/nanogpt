"""Executable contracts for a simplified 2D Seraph fold on the positive x axis."""

import numpy as np


def corners(anchor: int, bend: int, width: int, height: int, rigid: bool) -> np.ndarray:
    """Base left, base right, roof right, roof left in metres. Bend is in milliradians/metre."""
    half = width / 2
    dx = np.array([-half, half, half, -half])
    y = np.array([0, 0, height, height])
    if bend == 0:
        return np.column_stack((anchor + dx, y))

    # The rigid tower shares one tangent frame at its foot. The flexible
    # patch samples the bend at each corner's original horizontal position.
    x = anchor if rigid else anchor + dx
    local = dx if rigid else 0
    radius = 1000.0 / bend
    flat = np.minimum(x, 9.0)
    angle = (x - flat) / radius
    s, c = np.sin(angle), np.cos(angle)
    return np.column_stack((flat + radius * s + local * c - y * s,
                            radius * (1 - c) + local * s + y * c))


def valid_plans(old: tuple[int, int], new: tuple[int, int], width: int, height: int,
                rigid: bool) -> set[tuple[str, str]]:
    """Check all methods against the requested new geometry, including ties.

    Each method has its own cached corners from the old (anchor, bend).
    Width and height are unchanged. Cost ranking is left to the caller.
    """
    target = corners(*new, width, height, rigid)
    return {
        (method, action)
        for method in ("frame", "warp")
        for action, scene in (("reuse", old), ("refresh", new))
        if np.allclose(corners(*scene, width, height, method == "frame"), target,
                       atol=1e-9, rtol=0)
    }
