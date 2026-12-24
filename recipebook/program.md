# program.md: the research loop (for an agent, or you, on the training Mac)

Goal: lower **mix-weighted bits/char on fixed held-out windows** for our small models, one measured change at a
time. Inspired by karpathy/autoresearch and trevin-creator/autoresearch-mlx, with written predictions and
paired-seed statistics so we don't chase noise.

For optimizer selection use the [matched tuning plans](TRAINING_CYCLE.md#tune-the-optimizer).
Their confirmation seeds are held out from the search. Review the [upstream changes](UPSTREAM.md)
before a new model size or large training spend. Use clean bits/char for screening and
require generated-answer and task checks before changing a deployed checkpoint.

## Ground rules
1. **One idea per experiment, behind a flag that defaults off.** Never change default behaviour of `model.py` /
   `train.py`: every old checkpoint and every finished result must stay reproducible.
2. **Write the prediction before running.** In `experiments.toml`: `hypothesis`, `prediction`, `feature` (id in
   `recipebook/features.toml`), and `compare` if the reference isn't `baseline`.
3. **Same budget for every run in a group.** The `[base]` flags in `experiments.toml` fix model size, steps, data
   and mix. Don't edit `[base]` mid-batch: start a new group with its own reference instead (as `limited_base`).
4. **Noise first.** Rerunning the same config moves the score by about ±0.003 here (autoresearch-mlx measured
   ±0.03 bits/byte on 5-minute Mac runs). A single run below that is not a result. Winners get confirmed with
   paired seeds: `ablate.py confirm`.
5. **Only an idle machine measures speed.** Throughput (tok/s) is only valid when nothing else uses the GPU.
   Bits/char at a fixed step count is valid regardless.
6. **Log everything, delete nothing.** Results live in `ablations/results-<host>.jsonl`; failures stay in
   `ablations/runs/*.log`.

## The loop
```
1. read   ablations/REPORT.md                 what won, what lost, what's unclear
2. pick   recipebook/features.toml            highest-signal "todo" (sources show a small-scale win, cost S first)
3. read   its source in ~/corpora/reference   (paths in features.toml; REFERENCES.md says where to look)
4. build  it behind a flag in model.py / train.py / optim.py; add a test or a 60-step smoke run
5. add    an [[experiment]] to experiments.toml with hypothesis + prediction BEFORE running
6. run    uv run python ablate.py run --only <name>        (or ./remote.sh ablate --only <name>)
7. check  uv run python ablate.py report; if it beat its reference: uv run python ablate.py confirm
8. record set the feature's status in features.toml: won / lost / neutral, with the paired Δ
9. stack  confirmed winners into a new [base] for the next batch (keep the old base's results)
```
Every few batches: promote the stacked winners to a real run (`train.py --preset small`, data-v3) and check
the gain holds at size (`bpc_eval.py`, `agent_evals.py`, `diagnose.py`). Things that win at 7M and lose at 17M
are common: autoresearch-mlx saw Mac Mini wins that didn't transfer to an M4 Max.

## Commands
```bash
uv run python ablate.py run [--shard i/n] [--only a,b]    # run queued experiments (resumable)
uv run python ablate.py report                           # ablations/REPORT.md (paired stats per seed)
uv run python ablate.py confirm                          # re-run apparent winners on seeds 1-2
uv run python bench_frameworks.py                        # PyTorch-MPS vs MLX, idle machine only
uv run python train.py --help                            # every flag (see the "ablation knobs" group)
./jobq.sh list | add "<cmd>" | run                       # sequential job queue on this machine
```

## Regimes to keep apart
- **one-pass** (`[base]`, < 1 epoch): what the big mixed runs look like. Here no dropout is right.
- **data-limited** (`--train-cap`, many epochs): what training on the personal data alone looks like. Here
  slowrun-style regularization (weight decay 0.8, dropout 0.1, EMA, MTP) is expected to win.
A result from one regime is not evidence for the other.
