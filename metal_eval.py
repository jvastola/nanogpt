"""Opt-in FP32 evaluation experiment. Never use this reduction for training."""

from functools import lru_cache

import torch
import torch.nn.functional as F


# One threadgroup per vocabulary row. Keep up to 32 capped values per thread
# and exchange only the SIMD groups' partial maxima and sums.
SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

kernel void capped_loss(device const float *src, device const long *labels,
                        device float *loss, device int *fallback, constant uint &width,
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[16], totals[16];
    threadgroup uint unsafe_input[16];
    device const float *x = src + size_t(row) * width;
    float values[32];
    float high = -INFINITY;
    uint bad = 0;
    for (uint i = 0; i < 32; ++i) {
        uint col = tid + 512 * i;
        if (col >= width) break;
        float v = x[col];
        bad |= (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
        values[i] = 15.0f * tanh(v / 15.0f);
        high = max(high, values[i]);
    }
    high = simd_max(high);
    bad = simd_or(bad);
    if (!lane) {
        maxima[group] = high;
        unsafe_input[group] = bad;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    high = simd_max(lane < 16 ? maxima[lane] : -INFINITY);
    float sum = 0;
    for (uint i = 0; i < 32 && tid + 512 * i < width; ++i)
        sum += exp(values[i] - high);
    sum = simd_sum(sum);
    if (!lane) totals[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
        sum = simd_sum(lane < 16 ? totals[lane] : 0.0f);
        bad = simd_or(lane < 16 ? unsafe_input[lane] : 0u);
        if (!lane) {
            long label = labels[row];
            bool valid = label >= 0 && label < long(width);
            float target = valid ? 15.0f * tanh(x[label] / 15.0f) : 0.0f;
            float nll = log(sum) + (high - target);
            loss[row] = nll;
            // Roundoff from a different summation tree matters near zero.
            fallback[row] = int(bad || !valid || nll < 0.25f);
        }
    }
}
"""


@lru_cache(maxsize=1)
def _library():
    return torch.mps.compile_shader(SOURCE)


def capped_loss(logits, targets):
    if torch.is_grad_enabled() or logits.requires_grad:
        raise RuntimeError("Metal scorer requires inference-only inputs under no_grad")
    if (logits.device.type != "mps" or targets.device != logits.device or logits.dtype != torch.float32
            or targets.dtype != torch.long or logits.ndim != 2 or targets.shape != (len(logits),)
            or not 0 < logits.size(1) <= 16384 or not len(logits)):
        raise ValueError("expected MPS FP32 matrix of width 1..16384 and one int64 label per row")
    out = torch.empty_like(targets, dtype=torch.float32, memory_format=torch.contiguous_format)
    flag = torch.empty_like(out, dtype=torch.int32)
    _library().capped_loss(logits.contiguous(), targets.contiguous(), out, flag, logits.size(1),
                           threads=(len(out) * 512,), group_size=(512,), arg_casts="int32")
    if flag.any().item():
        return F.cross_entropy(15.0 * torch.tanh(logits / 15.0), targets, reduction="none")
    return out
