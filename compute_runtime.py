"""Shared PyTorch timing and precision controls for training and benchmarking."""

from contextlib import nullcontext

import torch


def synchronize(device: str) -> None:
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()


def autocast(device: str, precision: str):
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError(f"Unknown precision {precision!r}")
    return torch.autocast(torch.device(device).type, dtype=torch.bfloat16)


def validate_precision(device: str, precision: str) -> None:
    """Reject missing hardware and an autocast runtime that silently keeps FP32."""
    dev = torch.device(device)
    if dev.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device {device!r}")
    if dev.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable. Use --device cpu for a CPU smoke test.")
    if dev.type == "cuda" and (not torch.cuda.is_available()
                               or dev.index is not None and dev.index >= torch.cuda.device_count()):
        raise ValueError(f"{device} unavailable. Use --device cpu for a CPU smoke test.")
    if precision == "fp32":
        return
    try:
        # Some runtimes can create BF16 tensors but disable autocast on this OS/device.
        with torch.no_grad(), autocast(device, precision):
            x = torch.ones(8, 8, device=device)
            y = torch.nn.functional.linear(x, x)
            if y.dtype != torch.bfloat16 or y[0, 0].item() != 8:
                raise RuntimeError("linear did not run in BF16")
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"BF16 autocast unavailable on {device}. Try --precision fp32. {exc}") from exc
