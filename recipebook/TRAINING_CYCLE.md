# Choosing the next training run

See the [Air run and follow-up experiments](AIR_EXPERIMENTS.md) for the
completed 81.92M-token run, measured exposure and the paired development checks.

**Target a useful personal assistant that can complete bounded tasks.** Our
[decoder-only GPT](../model.py) learns the next token. Chat is one interface.
[Assistant-only SFT](../sft.py) trains replies and tool calls. An agent needs a
runtime that provides feedback and a policy that uses it correctly. The
[in-memory task suite](AGENT_PILOT.md) measures complete attempts. The separate
[local tool loop](../agent_loop.py) can execute commands and is unsuitable as an
isolation boundary for generated training data. Keep general chat, specialist task
models and the larger pretrained Qwen LoRA track separately identified.

## What the old runs show

The historical `data-v3` experiments used the [original plan](../experiments.toml),
4,915,200 tokens, 7.34M parameters, random windows, **zero dropout throughout**
and raw weighted validation bits per character (BPC, lower is better). These are
archived results from the local `ablations/results-*.jsonl` files. They predate the
current overlap filtering, so compare within this table only.

| Recipe | AdamW peak | Muon peak | Seed indices | Raw BPC |
|---|---:|---:|---|---:|
| Plain AdamW | 0.001 | — | 0, 1, 2 | 1.6162 mean |
| Plain AdamW | 0.002 | — | 0 | 1.5341 |
| QK norm, ReLU², cap 15, WSD, AdamW | 0.002 | — | 0 | 1.3517 |
| Same architecture and schedule, Muon on matrices | 0.002 | 0.02 | 0 | 1.2165 |

Some LR trials already exist. The plain Muon variants scored 1.4516, 1.3603 and
1.3468 at 0.01, 0.02 and 0.04 on a single seed. The closest optimizer comparison
above differs by 0.1352 BPC. Different hosts and one shared seed leave both
uncertainty and speed unresolved. The larger 1.6162 to 1.2165 gap confounds the
optimizer with architecture, LR and schedule.

## Tune the optimizer

The [plan generator](../optimizer_sweep.py) only writes TOML. Each `run` command
starts training and can resume missing jobs. Run from the repository root with
v3 prepared at `data-v3`, or repeat the same `--data PATH` on each generator
command. Use an isolated `--root` for each size, effective batch and budget.
Default results land in separate ignored subdirectories of `ablations-tune`.

```bash
python optimizer_sweep.py adamw
python ablate.py run --plan ablations-tune/adamw.toml
python optimizer_sweep.py muon
python ablate.py run --plan ablations-tune/muon.toml
python optimizer_sweep.py confirm
python ablate.py run --plan ablations-tune/confirm.toml --keep-checkpoints
```

| Stage | Fits | Fixed choices and decision |
|---|---:|---|
| AdamW | 5 × 2 | LR 0.0005, 0.001, 0.002, 0.004, 0.008 on the full architecture. Select the lowest mean clean BPC. |
| Muon | 5 × 2 | Matrix LR 0.005, 0.01, 0.02, 0.04, 0.08. Carry the winning AdamW LR to the remaining groups. |
| Confirm | 2 × 3 | Compare both selected configurations on fresh paired seeds 1339, 1340, 1341. Keep the checkpoints for matched SFT. |
| Optional ablation | 6 × 2 | Full Muon recipe versus removing QK norm, switching to GELU, removing the cap, using cosine or introducing dropout 0.1. |
| Optional settings | 14 × 2 | Both controls plus one change at a time per optimizer. Block decay 0 or 0.2, embedding multiplier 0.5 or 2, warmdown 0.35 or 0.8. |

The first two stages use seeds 1337 and 1338. Controls use shuffled blocks,
the strict [eight-stream distribution](../multipliers.toml), WSD with 65% decay,
10% final LR, no dropout, weight decay 0.1, 120 fixed windows per stream and
no quantization. Training evaluates only at the start and end so every scored
checkpoint receives the full budget. Leave the scorer and window defaults
unchanged. Missing, duplicate, nonfinite, stale or mixed-host development results
block promotion. A winner on a boundary calls for a wider grid and a new budget.
Ties use the lower LR. This is a conditional search. It does not jointly optimize
the Muon and auxiliary AdamW LRs.

**Workflow check on 24 December 2026.** All 26 core jobs completed on eight
synthetic streams with a 128-token vocabulary, two rows and four updates per job.
Both sweeps selected boundary rates. The runner carried the selected AdamW rate
into each Muon run and evaluated three new paired seeds. This checks scheduling
and result handling only. The full v3 sweep remains unmeasured.

```bash
python optimizer_sweep.py ablate
python ablate.py run --plan ablations-tune/ablate.toml
python optimizer_sweep.py settings
python ablate.py run --plan ablations-tune/settings.toml
```

[Training](../train.py) passes decay 0.1 through [optim.build](../optim.py) to
the Muon matrices. Norms and other vectors get zero decay. The input and output
share 6,291,456 weights at `small` with the 16,384-token vocabulary, about 37.2%
of all parameters. By default a non-unit `--emb-lr-mult` puts embeddings into
a zero-decay group. The sweeps explicitly set `--emb-weight-decay 0.1` even for
the control. This keeps embedding decay fixed during both LR and matrix-decay
tests. Varying LR still changes per-update shrinkage through LR × decay. If a
decay change matters, compare both optimizers on a matched 3 × 3 grid around
their best LR and decay before claiming an optimizer advantage.

**Budget.** The 26 core fits total 127,795,200 tokens. Optional probes add 40 fits.
Screen on clean BPC and report clean assistant BPC, every paired difference,
training seconds and total seconds. The report's statistical label is a screening
heuristic. Carry the finalists through the same SFT recipe and the same frozen
tasks. If a configuration wins on quality but costs more, compare elapsed time
to a common clean-BPC target with [fixed evaluation intervals](../train.py)
and include runs that never reach it. Do not divide BPC by seconds.

**Changing batch or hardware.** One update uses rows × context × accumulation
tokens. The default budget holds 4,915,200 training tokens and 409,600 warmup
tokens constant. `tiny` at 32 × 128 takes 1,200 steps with 100 warmup steps.
`small` at 32 × 256 takes 600 with 50. Doubling that batch gives 300 with 25.
For each batch, repeat all stages in a fresh root. Microbatch changes with
constant effective batch first belong in [studio.py](../studio.py).

```bash
python optimizer_sweep.py adamw --preset small --batch-size 32 --root ablations-small-8k
python optimizer_sweep.py adamw --preset small --batch-size 32 --grad-accum 2 --root ablations-small-16k
```

## Size the model against data and time

For the refreshed corpus and the 128 GB Studio, see the
[M1 Ultra plan](M1_ULTRA.md). The older v3 figures below use a different snapshot.

Use the [upstream evidence](UPSTREAM.md) to choose comparisons. The [planner](../scaling_plan.py)
reads stream lengths and vocabulary metadata. It never trains a model.

```bash
python scaling_plan.py --data data-v3
python scaling_plan.py --data data-v3 --attention --json
python scaling_plan.py --data data-v3 --tokens 81920000
```

For the v3 snapshot, 10,000 updates of `studio` at 16 rows × 1,024 yield 163.84M
tokens. The default trainer uses 8 rows and therefore 81.92M. The table matches
the larger budget with the dense 6ND approximation, counting tied weights once.
Block-only counts exclude the shared vocabulary matrix and final norm. Neither
column uses exactly nanochat's upstream denominator.

| Preset | Total parameters | Tokens for about 95.88 PFLOP | Tokens / total parameter | Tokens / block parameter |
|---|---:|---:|---:|---:|
| tiny | 7.34M | 2,176.48M | 296.43 | 691.43 |
| small | 16.91M | 944.84M | 55.86 | 88.96 |
| medium | 33.56M | 476.13M | 14.19 | 18.91 |
| studio | 97.54M | 163.84M | 1.68 | 1.93 |

The v3 training streams contain **152,095,199 positions**. At the proposed 163.84M
draws, the control weights give 2.70 passes over code, 1.80 over chat and 0.41
over Lean. Under ideal coverage at those shares, at most 115.12M positions are
visited, leaving 36.98M unused while repeating 48.72M draws. Proportional weights
could reach 152.10M positions. This arithmetic ignores block tails, sampling
variation and duplicate text. Compare quality against the same fixed target mix
before moving any weights. In particular, proportional sampling can overemphasize
large low-value streams.

Start with **medium versus studio** at a small fraction of this budget. Round down
to whole updates and record the difference. Context and hardware utilization vary,
so also compare at equal measured time and score the same held-out requests with
a common context limit. Fixed-window BPC across different contexts can use
different suffixes. Keep one shared evaluation manifest. Retune at the longer
horizon before extrapolating a short pilot.

## Allocate a full cycle

A starting allocation per 100 available machine-hours follows. Charge data
generation, failed runs and grading to the stage that incurred them. Reallocate
when the measurements change.

| Hours | Experiment | Decision before the next spend |
|---:|---|---|
| 15 | Audit, deduplicate and split by project, session and task family. Measure contamination and [stream coverage](../COMPUTE_MULTIPLIERS.md#2-data-quality-and-distribution). | Freeze data, tokenizer, dev/test prompts and checks. Fix missing evidence or broken labels. |
| 20 | Tune AdamW and Muon at the intended update size. Test a mixture ablation from a shared prefix only when earlier training is identical. | Keep candidates with better clean loss or shorter time to the target, conditional on per-stream regressions. |
| 35 | Compare two model sizes with the same total compute and repeat at equal time. | Retain base weights, optimizer state, step, sampler, seed and config for exact replay. |
| 15 | Compare the base with reviewed [assistant SFT](../COMPUTE_MULTIPLIERS.md#supervised-fine-tuning-for-the-scratch-gpt) and one verified teacher-data replacement. | Compare first-try chat, coding and complete tool tasks. Check the [geometry counterexamples](PARALLEL_DATA.md) and regression on unrelated chat. |
| 5 | Compare rejection-sampled SFT against verified RL only where the model sometimes succeeds and sometimes fails. | Charge the same rollout budget. If tasks lack automatic checks, compare preference pairs with preferred-answer SFT instead. |
| 10 | Confirm on new seeds, then evaluate a locked selection once on the untouched test set. | Record deployment latency, peak memory, first-try passes and cost per solved task. Keep the previous checkpoint if quality regresses. |

For the RL pilot, start with 128 training problems × 4 completions, then compare
256 × 2 at the same generated-token ceiling. Verify final answers, ordered evidence
and termination in a deterministic simulator. Log invalid actions and discarded
samples. All-zero groups need demonstrations or easier tasks. All-pass groups
need more challenging tasks. Keep a general SFT replay set. This is a proposed
experiment, and the scratch trainer has no on-policy RL implementation.

For hill climbing, preregister one change, a budget and its failure condition.
Promote on development evidence, repeat with fresh paired seeds and log discarded
trials. Once the final test has influenced a choice, retire it to development.
Run the [upstream review](UPSTREAM.md) again before each major scale change.
