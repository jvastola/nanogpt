# Data mixture and data quality plan

How the 8 pretraining streams (chat, code, history, godot, rust, lean, docs, c) should be weighted, and how to
make the data in them better. Built 2026-12-01; all tools are tested on synthetic data and smoke-run on real data.

Start with the [roadmap's data audit and three training mixes](COMPUTE_MULTIPLIERS.md#2-data-quality-and-distribution).
Use the wider search below to propose pretraining weights. Confirm them against the same clean
windows and generated answers. The [post-training plan](COMPUTE_MULTIPLIERS.md#3-post-training-and-output-quality)
counts supervised assistant tokens separately.

## The question, stated so it can be answered

"Best mix" only means something against a fixed objective. The objective is **bits/char on fixed held-out
windows, weighted by a fixed target** (`target` in `mixes.toml`; default: today's mix, i.e. today's
priorities). Every run is scored on that same scale. (Before this, `ablate.py` scored each run by its *own*
`--mix`, which is fine when the mix is constant but lets a mixture run win by moving weight onto easy streams.
`ablate.py` now uses `[base].target` when it's set.)

Change the target and the answer changes: a mixture is a trade-off between streams, not a universal optimum.
FIT.md reports every stream separately so the trade-off is visible.

## Three methods, one budget, one comparison

All runs: tiny preset (4 x 256, ctx 128), 1200 iters x 4096 tokens = 4.9M tokens, ~8-10 min on an M1.

| step | command | runs | what it gives |
|---|---|---:|---|
| 1. grid | `mixsearch.py design`, then `ablate.py run --plan mixes.toml --results-dir ablations-mix` | 27 | 3 baseline seeds (noise band), 8 one-up (each stream doubled), 16 random Dirichlet mixes around today's |
| 2. curve | `mixsearch.py fit` | 0 | per-stream fit (linear / log-linear / data-mixing-law), chosen by leave-one-out; best mix inside the covered box |
| 3. learned | `mixsearch.py doremi` | 3 | DoReMi: reference on today's mix + 2 proxies; learned mix = average of their weights |
| 4. confirm | `mixsearch.py confirm`, then `ablate.py run` again | 6 | `mix_opt` and `mix_doremi`, 3 seeds each, paired with the baseline seeds |

About 36 runs, ~5-6 hours on one Mac, or half that split across both (`ablate.py run --shard 0/2` / `1/2`;
DoReMi proxies are ~2x slower because they also run the reference model).

## Pass / fail (decided before running)

| check | pass if | if it fails |
|---|---|---|
| noise band | 3 baseline seeds; band = half their spread (>= 0.002) | — |
| curve, out-of-fold error | leave-one-out RMSE of the objective < noise band | don't trust the predicted optimum; add random runs |
| curve, ranking | Spearman(out-of-fold predicted, measured) >= 0.8 | same |
| curve, extrapolation | optimum searched only inside the min..max weights the design covered | — |
| DoReMi, stability | two proxy seeds' mixes within L1 distance 0.3 | the learned mix is noise at this budget; lower `--eta` or more steps |
| confirmation | `mix_opt` / `mix_doremi` beat the baseline by more than the noise band, paired by seed, and land within 2 bands of the prediction | keep today's mix; the method didn't transfer |

Synthetic check (tests): runs generated from a planted mixture law are recovered (fit passes, weight moves
to the stream the law rewards). Smoke checks: DoReMi with 30-step proxies is correctly rejected as noise
(L1 1.115).

**Scale caveat.** These are 7M-parameter runs. Interference between streams is strongest at small scale, so
the tiny model's best mix may over-favour some streams. RegMix reports that mixture *rankings* transfer across
scale; check that before using a mix for a big run: re-run the winner and today's mix at `--preset small`.

## Pre-cleaned public data (verified on Hugging Face, 2026-12-01)

Your own streams (chat, history, godot repo code) have no public substitute. These could replace or extend
the public streams with data that is already deduplicated and quality-filtered:

| stream | dataset | what was done to it | license |
|---|---|---|---|
| docs / general English | `HuggingFaceFW/fineweb-edu` | web text, deduplicated, filtered by an educational-quality classifier | ODC-BY |
| docs / general English | `mlfoundations/dclm-baseline-1.0` | web text filtered by a fastText quality classifier | CC-BY-4.0 |
| everything small-model | `HuggingFaceTB/smollm-corpus` | SmolLM's pretraining mix: FineWeb-Edu dedup, Cosmopedia (synthetic textbooks), Python-Edu | ODC-BY |
| code, rust, c | `bigcode/the-stack-v2-dedup` | near-deduplicated, license-filtered source code (accept terms first) | per-file |
| math | `HuggingFaceTB/finemath`, `open-web-math/open-web-math` | math web pages, filtered for math quality | ODC-BY / — |
| lean | `internlm/Lean-Workbook` | Lean 4 formalized problems | Apache-2.0 |
| SFT, general | `allenai/tulu-3-sft-mixture`, `HuggingFaceTB/smoltalk2` | curated, decontaminated against common evals | ODC-BY / — |
| SFT, tool use | `NousResearch/hermes-function-calling-v1`, `Salesforce/xlam-function-calling-60k` | function-calling conversations | Apache-2.0 / CC-BY-4.0 (accept terms) |
| SFT, agent traces | `SWE-bench/SWE-smith-trajectories` | software-engineering agent trajectories | MIT |
| SFT, broad | `nvidia/Nemotron-Post-Training-Dataset-v1` | large post-training mix incl. math, code, tool use | CC-BY-4.0 |

## Raising the quality of our own data, in order of value per effort

1. **Near-duplicate removal (MinHash).** The cleaner only drops exact repeats; the personal data is full of
   near-repeats ("ok lets proceed...", "validate them..."). Repeated data is worth less each pass and costs
   capacity (Muennighoff et al. 2023; Hernandez et al. 2022). Keep one or a few per cluster.
2. **Model-loss filtering.** Use `score_data.py --streams chat,code,history,godot,rust,lean,docs,c` to find
   examples for review. High loss can indicate noise or unfamiliar, useful material. Check very low loss
   for repeated boilerplate. Measure false rejections by stream before adding a filter to `prepare.py`.
3. **A learned quality classifier.** `label_docs.py` already collects 1-5 labels from you and Claude. That is
   the FineWeb-Edu recipe at small scale: label a sample, train a small classifier on the labels, filter or
   upweight with it.
4. **Decontamination.** Before trusting gsm8k/ifeval numbers, check n-gram overlap between training data
   (including the replay math and Tulu IF data) and the eval sets.
5. **SFT data quality.** Token-exact fitting and context clipping are done (`build_sft.py`'s `Cleaner`,
   `check_sft.py` preflight). Next: LLM-as-judge scoring of the trained turn (is this reply worth imitating?)
   and dropping low-scoring turns.

Measure each step the same way as everything else: ablate it on the tiny model against the noise band.
