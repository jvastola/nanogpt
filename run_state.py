"""Small, portable run records and restart state for train.py."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch


def atomic_save(path, record):
    """Write next to the destination so a failed save cannot destroy the last good copy."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        if path.suffix == ".json":
            tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        else:
            torch.save(record, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def data_signature(batches, tokenizer):
    """Detect changed local inputs cheaply without a second full scan of the corpus."""
    files = {}
    for (split, stream), array in batches.data.items():
        p = Path(array.filename)
        stat = p.stat()
        files[f"{split}/{stream}"] = [stat.st_size, stat.st_mtime_ns, len(array)]
    return {"tokenizer": hashlib.sha256(tokenizer.encode()).hexdigest(), "files": files}


def rng_state(device):
    kind = torch.device(device).type
    rng = {"cpu": torch.get_rng_state()}
    if kind == "mps":
        rng["mps"] = torch.mps.get_rng_state()
    elif kind == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(device)
    return rng


def restore_rng(device, rng):
    torch.set_rng_state(rng["cpu"])
    if "mps" in rng:
        torch.mps.set_rng_state(rng["mps"])
    if "cuda" in rng:
        torch.cuda.set_rng_state(rng["cuda"], device)


def environment():
    return {"revision": revision(), "torch": str(torch.__version__), "numpy": np.__version__}
