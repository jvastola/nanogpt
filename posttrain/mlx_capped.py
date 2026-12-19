"""Run an MLX entry point with per-process memory caps.

    uv run python posttrain/mlx_capped.py mlx_lm_lora.train --model ... --train ...
    MLX_MEMORY_GB=8 MLX_CACHE_GB=1 uv run python posttrain/mlx_capped.py mlx_lm.fuse ...

Why: never raise `iogpu.wired_limit_mb` to make room for one job. That cap is global, and on 2026-12-01 an
SFT run grew its MLX buffer cache to the raised cap (14,336 MB) and starved macOS into a watchdog panic
(REMOTE_MAC.md, lesson 11). MLX can cap each process instead:
  set_memory_limit  ceiling on what this process allocates (default 1.5x the GPU's recommended working set)
  set_cache_limit   freed GPU buffers MLX keeps around for reuse (default: up to the memory limit, which is
                    how a ~5 GB training job reached a 14 GB footprint)
"""

from __future__ import annotations

import os
import runpy
import sys

import mlx.core as mx

GB = 2**30


def apply_caps() -> tuple[float, float]:
    mem = float(os.environ.get("MLX_MEMORY_GB", "8"))
    cache = float(os.environ.get("MLX_CACHE_GB", "1"))
    mx.set_memory_limit(int(mem * GB))
    mx.set_cache_limit(int(cache * GB))
    # mlx_lm_lora's trainers call mx.set_wired_limit(max_recommended_working_set_size): wire as much as the
    # *global* GPU cap allows. With iogpu.wired_limit_mb raised to 14336 that was exactly the 14,336 MB in the
    # panic. Clamp any later request to this process's memory limit.
    if not getattr(mx.set_wired_limit, "_capped", False):
        original = mx.set_wired_limit

        def set_wired_limit(limit: int) -> int:
            return original(min(int(limit), int(mem * GB)))

        set_wired_limit._capped = True
        mx.set_wired_limit = set_wired_limit
    return mem, cache


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mem, cache = apply_caps()
    print(f"[mlx_capped] memory limit {mem:g} GB, cache limit {cache:g} GB", file=sys.stderr, flush=True)
    module, sys.argv = sys.argv[1], sys.argv[1:]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
