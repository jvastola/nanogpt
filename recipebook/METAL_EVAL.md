# Measuring the fixed-window loss on Apple M1

**Result on one 16 GiB Apple M1** · macOS 26.7.3, PyTorch 2.15.0, MPS FP32,
24 December 2026. The opt-in [Metal path](../metal_eval.py) reduced one complete
evaluation forward pass from 58.499 to 53.164 ms against the fastest compiled
baseline that passed the error gate. This is **1.1003×** on one shape. The default
scorer and all training paths still use PyTorch.

## Profile before changes

The workload was [fixed-window evaluation](../ablate.py) on the `tiny` recipe,
batch 16 × 128 tokens, 4 blocks, 4 heads, width 256, vocabulary 16,384.
All 128 positions provide context. Only the final 64 per row are projected,
giving a 1,024 × 16,384 matrix of raw logits. No chunking, no quantization.
Inputs were deterministic synthetic tokens and randomly initialized weights.
No training, tokenization, overlap scanning or checkpoint loading is timed here.

We used `torch.profiler` CPU ranges around stages and forced MPS completion inside
each range. The first profile used 8 warmups and 20 observations per stage. The
unmodified unsplit median was 59.56 ms over 32 observations. Extra fences change
runtime, so the stage medians cannot be added to recover the unsplit time.

| Rank | Stage | Median ms | Working diagnosis | Evidence |
|---|---|---:|---|---|
| 1 | Transformer and suffix selection | 38.83 | Dispatch/overhead-bound hypothesis, mixed with memory and compute | A separate replay of the 16 linears took 11.4 ms versus 47.2 ms for the whole body. This leaves attention, normalization, residuals and dispatch unresolved. |
| 2 | Vocabulary projection | 9.18 | Compute-bound hypothesis | A dense 1,024 × 256 by 256 × 16,384 multiply does 8.59 GFLOP at about 102 FLOP per minimum byte. Keep the library multiply. |
| 3 | Softcap | 9.03 | Memory-bandwidth-bound hypothesis | Three full read/write passes move about 403 MB. In a separate probe three copies took 10.84 ms and softcap 11.09 ms. |

Cross-entropy took 6.09 ms and final normalization 1.09 ms. These diagnoses
come from wall times and traffic estimates. No hardware stall counters were collected.
The transformer needs a finer profile before choosing a kernel there. The clearest
opportunity was the adjacent softcap and per-row cross-entropy reduction, which
can share capped values without storing the entire matrix again.

## Verification and timing

The [standalone harness](../bench_eval_head.py) records exact pre-cap logits with
a projection hook, target indices and unmodified per-token losses. It checks that
the split computation agrees bit for bit before saving the fixture. Each mode ran in
a fresh process with 12 warmups, 100 synchronized samples and compilation outside timing.
The [raw benchmark results](m1-eval-head.json) include every timed sample, the failed
compiler check and the separate capture run. That capture repeated the profiling
pass after the first measurement and before implementing the kernel. Its three
largest stage medians were 37.85, 9.68 and 9.55 ms, in the same order.

| Scorer | Median ms | p99 ms | Peak process RSS MiB | Useful GB/s | % peak | Gate |
|---|---:|---:|---:|---:|---:|---|
| Eager | 15.169 | 17.325 | 392.9 | 4.43 | 6.48 | Pass |
| Full `torch.compile` on cap and loss | 7.432 | 24.989 | 408.1 | 9.03 | 13.23 | Reject |
| Compiled softcap + library cross-entropy | 11.008 | 14.184 | 461.4 | 6.10 | 8.93 | Pass |
| Metal softcap + loss including fallback check | 4.866 | 9.968 | 400.6 | 13.79 | 20.21 | Pass |

**2.2623×** for the isolated operation over the passing compiled scorer. The
faster full-graph compiler experiment exceeded the FP32 relative limit on a
near-zero loss in the nonfinite fixture (9.16e−4 relative, 1.91e−6 absolute).
Its raw median divided by Metal's is 1.527×. It is excluded from deployment.
The full forward comparison alternated AB/BA, with 100 samples per path. Its
p99 fell from 67.02 to 60.97 ms. This gives no estimate of training speedup.

RSS is the process high-water mark through timing, including compiler allocations.
The separate driver allocation in the JSON is a snapshot after timing. Peak device
allocation is unavailable here. Useful bandwidth counts the input logits, labels
and output once per call. Compare it with 68.25 GB/s theoretical for this
[base M1 memory interface](https://en.wikipedia.org/wiki/Apple_M1#Memory).
Actual DRAM traffic includes intermediate writes, caches and rereads.

The gate checks identical shapes, dtypes, NaN and signed infinity masks, then
requires **both** maximum absolute and relative errors ≤ 1e−4. An exact zero
reference must stay zero. The observed Metal maxima were 9.54e−7 absolute and
1.81e−7 relative (rounded up). Cases include batch 1 and 16, 63 scored tokens,
odd vocabulary sizes, transposes, offset slices, strided labels and NaN/±Inf.
[Tests](../tests/test_metal_eval.py) also cover ignored labels, near-zero loss and
a chunked odd-context integration. The kernel uses one 512-thread group per row,
32 values per lane at full width and two SIMD reductions. Any nonfinite input,
out-of-range label or loss below 0.25 sends the entire chunk to the library.
Confident models or small chunks may therefore run slower. Autograd is prohibited.
The training objective and its backward pass never call this operation.

## Reproduce on a Mac

Run from the project root with a PyTorch build that provides `torch.mps.compile_shader`.
Use an idle GPU. Supply the correct memory peak for the actual chip, or omit
`--peak-gbps`. The capture command refuses to overwrite a fixture.

```bash
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
python bench_eval_head.py capture --fixture bench/replay.pt --report bench/replay-profile.json
python bench_eval_head.py eager --fixture bench/replay.pt --peak-gbps 68.25 --report bench/replay-eager.json
python bench_eval_head.py compiled --fixture bench/replay.pt --peak-gbps 68.25 --report bench/replay-full.json
# A rejected mode exits nonzero after saving its report. Inspect the failure.
python bench_eval_head.py compiled-cap --fixture bench/replay.pt --peak-gbps 68.25 --report bench/replay-cap.json
python bench_eval_head.py metal --fixture bench/replay.pt --peak-gbps 68.25 --report bench/replay-metal.json
python bench_eval_head.py paired --report bench/replay-paired.json
```

Only after repeating the checks, add `--metal-eval` to an `ablate.py run` plan
where **every** arm uses MPS FP32, softcap 15 and vocabulary ≤ 16,384. Use a new
results directory. This flag affects final fixed-window scoring only. Leave it off
for the matched optimizer plans, which include an uncapped arm. Repeat on the
M1 Ultra and with trained logits before considering a new default.
