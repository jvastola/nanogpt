"""mlx_lm.evaluate with two fixes:
- tasks with no stop strings (IFEval sets `until: []`) crash in _rstrip_until (min() of an empty list,
  mlx-lm 0.32.2). An empty list now means "no truncation".
- per-process memory caps (posttrain/mlx_capped.py; MLX_MEMORY_GB / MLX_CACHE_GB): an uncapped buffer
  cache is the likely cause of `[metal::malloc] Resource limit (499000) exceeded` (a cap on the *number*
  of Metal buffers) in the sft-if IFEval run; capping the cache bounds how many freed buffers stay alive."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "posttrain"))
from mlx_capped import apply_caps  # noqa: E402

apply_caps()

import mlx_lm.evaluate as E  # noqa: E402

_rstrip_until = E._rstrip_until
E._rstrip_until = lambda s, untils: _rstrip_until(s, untils) if untils else s

if __name__ == "__main__":
    E.main()
