# Framework benchmarks

Run on an idle Apple Silicon Mac. Start with synthetic tokens to check both frameworks without accessing private data.

```bash
uv run python bench_frameworks.py --synthetic --iters 12 --windows 4
uv run python bench_frameworks.py --data data --recipe nanochat-muon --sampling shuffle
uv run python bench_frameworks.py --data data --preset small --iters 600
uv run python mlx_train.py --data data --max-iters 600 --json bench-mlx.json
```

For a CPU smoke test without Metal or MLX, run
`python bench_frameworks.py --synthetic --cpu --backend pytorch --iters 2 --windows 1`.
Synthetic scores have no language-quality interpretation.

Both workers start from the same seeded CPU weights. They use the same stream mix, batch generator,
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

A completed pair appends to `bench/RESULTS.md`. Each worker runs in a fresh process and returns its own result.
Use `--json FILE` to save per-stream scores. For more evaluation options see `bpc_eval.py`, `agent_evals.py`
and `diagnose.py`.
