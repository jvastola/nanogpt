# Framework benchmarks

Start on an idle machine with random tokens. This checks the training and evaluation paths
without reading private data. Synthetic scores have no language-quality interpretation.

## Quick checks

```bash
uv run python bench_frameworks.py --synthetic --device cpu --backend pytorch --iters 2 --windows 1
uv run python bench_frameworks.py --synthetic --iters 12 --windows 4
```

The paired run uses PyTorch MPS and MLX Metal by default. With `--backend pytorch`,
`--device auto` uses the training script's device selection. `--cpu` remains an alias for
`--device cpu`. Use `--device cuda --backend pytorch` for CUDA or ROCm.

## Size the workload on the Mac Studio

Start with one model and vary the batch first. The loop keeps context, optimizer, seed and
warmup fixed. Use a fresh results directory for each repeat.

```bash
for batch in 16 32 64; do
    uv run python bench_frameworks.py --synthetic --device mps --preset small \
        --recipe nanochat-muon --sampling shuffle --block-size 256 --batch-size "$batch" \
        --iters 30 --timing-warmup 5 --windows 4 --json "bench/studio/batch-$batch.json"
done
```

Repeat at least three times and compare median tokens/s, peak memory and total time. Check
macOS memory pressure while running. Stop increasing batch size when throughput plateaus or
the machine starts swapping. Keep the global token budget fixed for subsequent quality runs.
Longer context is a separate experiment. Override `--n-layer`, `--n-head`, `--n-embd` and
`--block-size` to reproduce the intended training shape. Keep an even channel count per head.

To diagnose a slow run, repeat its command with `--profile-stages`. The benchmark synchronizes
sampling, transfer, forward, backward and optimizer boundaries. MLX reports one compiled update
because forward, backward and optimizer form one graph. Profiling adds synchronization cost.
Measure throughput again with profiling off.

| Controlled change | What to compare |
|---|---|
| `--muon-batch-size 4` with `--recipe nanochat-muon` | PyTorch batches similarly shaped matrices. Compare optimizer time and memory with size 1 |
| `--head-chunk-size 1024` | PyTorch recomputes chunks of the vocabulary projection for backward. Compare memory and wall time with 0. The shared evaluator also projects in chunks |
| `--eval-batch-size 8` | Bound simultaneous validation windows independently of training batch size |
| `--precision bf16 --backend pytorch` | Test BF16 autocast against FP32 on the chosen runtime. Unsupported autocast fails the check. Weights, optimizer and evaluation stay FP32 |
| `--compile` | Compile the PyTorch loss path. Compare cold setup, first updates and steady throughput against eager. MLX already compiles its update |

On a CUDA or ROCm worker use the same fixture and change one flag at a time.

```bash
uv run python bench_frameworks.py --synthetic --backend pytorch --device cuda --iters 30 --timing-warmup 5 --windows 4
```

## Compare training quality

```bash
uv run python bench_frameworks.py --data data --recipe nanochat-muon --sampling shuffle
uv run python bench_frameworks.py --data data --preset small --iters 600
uv run python mlx_train.py --data data --max-iters 600 --json bench/bench-mlx.json
```

Both workers start from the same seeded CPU weights. By default they use the same stream mix, batch generator,
learning-rate schedule, FP32 precision, gradient clipping and weight decay. The baseline uses bias-corrected
AdamW. The `nanochat-muon` recipe adds QK normalization, squared ReLU, softcap, warmup-stable-decay and
Muon for transformer matrices. The tied embedding and norms use AdamW. MLX compiles the training step.
Use `--mix chat=0.7,code=0.3` to override the default eight-stream weights. Available streams are renormalized.

Tokens/s includes sampling, transfers and optimizer updates. Device synchronization brackets timing.
The first 10 updates are excluded by default, always leaving at least one timed step. Use `--timing-warmup`
to set that count independently of the learning-rate `--warmup`. Train minutes include those initial updates.
Training timing excludes setup, conversion, checkpoint I/O and evaluation. Both final models use the same
PyTorch evaluator on fixed validation windows. Compare both throughput and held-out bits per character.
Short smoke tests are poor speed estimates. Repeat substantial runs to assess thermal variability.

## Read the results

A completed pair appends to `bench/RESULTS.md`. Each worker runs in a fresh process. Use
`--json FILE` to save per-stream scores, resolved shapes, runtime versions and timing.
Single-worker JSON is one object. Paired runs return an array in PyTorch, MLX order.

- `train_seconds` includes `warmup_seconds` and `timed_seconds`. `stage_seconds` contains
  accumulated times across timed updates only when profiling. `eval_seconds` includes
  conversion to PyTorch. `total_seconds` starts inside the worker and excludes process startup.
- `peak_rss_bytes` reports process resident memory through training on macOS and Linux.
  `peak_device_bytes` reports allocated device memory from CUDA or MLX counters. PyTorch
  MPS instead reports end-of-training snapshots in `current_device_bytes` and
  `driver_allocated_bytes`, plus `recommended_max_bytes` where available. These measures
  overlap on unified memory and should never be added. A dash or JSON null means unavailable.

For more evaluation options see `bpc_eval.py`, `agent_evals.py` and `diagnose.py`.
