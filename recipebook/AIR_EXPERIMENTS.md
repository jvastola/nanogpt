# What the Air learned and what to try next

**Keep the refreshed base for general use.** The December 25–26 run finished
10,000 updates on an M1 Air. It processed 81,920,000 tokens in 303.1 minutes.
Step 10,000 had the lowest mixed validation loss (2.1478 nats/token) and
the lowest fixed, overlap-filtered score (0.8916 bits/character). These are
language-model measurements. The base completed none of the 48 new tasks.

The [two-seed sampler screen](air_screen.toml) finished on December 26.
Keep shuffled blocks for now. The [follow-up study](CAPABILITY_UPDATE.md)
covers training and testing a specialist with varied examples. Keep the
final test split sealed until the recipe is frozen.

## Compare the checkpoints

All five models used the same deployed 16,384-entry tokenizer and 256-token
context. Greedy evaluation gives one attempt per episode and 64 generated
tokens total across all turns. Each of the 12 families contributes four cases.
All numbers below are development measurements on this machine.

| Model | Answers /16 | Actions /16 | Recovery /16 | Full episodes /48 | Answer bits/token ↓ | Same score averaged by document ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Previous v3 base | 0 | 0 | 0 | 0 | 5.858 | 4.897 |
| Refreshed Air base | 0 | 0 | 0 | 0 | **5.681** | **4.625** |
| v3 + mixed SFT | 7 | 12 | 16 | 35 | 6.140 | 5.299 |
| Air + mixed SFT | 9 | 10 | 15 | 34 | 6.181 | 5.192 |
| Air + more replay | 8 | 7 | 15 | 30 | 6.111 | 5.121 |

The last two columns use the true preceding tokens. We sampled 2,048 fixed
chat windows, scoring the final 128 positions of each. We kept 1,526 suffixes
absent verbatim from **both** the refreshed and v3 training streams. These
contain 10,054 ordinary assistant tokens across 44 documents. The per-document
column limits the effect of a few giant sessions. Exact suffix filtering still
allows shorter matches and semantic duplicates. It does not certify a project
or time holdout. Assistant text includes commentary and formatting.

The generated scores measure following explicit instructions and completing
bounded procedures. They say little about open-ended conversation. Four cases
per family are useful for finding failures. A one-case difference cannot decide
which model is generally better. Both Air fine-tunes failed all four sorting
cases and all four decoy cases. Next, add training-only pairs that switch which
file is relevant while preserving the distractor, and repeated-element sorting
tasks of increasing length. Keep the current development prompts frozen.
Measure blinded answer preference on newly reviewed, project-held-out requests
before promoting anything.

## Fix exposure before increasing compute

The original data contains 72.49M chat tokens. Tool calls and tool results
occupy about 87% of them. The table replays the actual trainer with seed 1337,
32 rows of 256 tokens and 10,000 steps. The first row's stream counts match the
completed run. Other rows are simulations. Shares are fractions of all targets.

| Training policy | Ordinary answer tokens | Answer share | Repeated code positions |
|---|---:|---:|---:|
| Shuffled, 40% chat and 10% code | 2,309,296 | 2.82% | 2,115,328 |
| Aligned, same stream draws | 3,819,734 | 4.66% | 2,115,328 |
| Aligned, 43% chat and 7% code | 3,930,475 | 4.80% | 0 |

[Chat sampling](../chat_sampling.py) gives complete adjacent turns, answer-rich
passages, complete single-call exchanges and other blocks relative draw rates
of 6, 5, 1.5 and 1. These are hypotheses. Only a full condition and response
can qualify as a complete pair. The condition can be a user turn or a tool
observation. This structural check does not verify that the action was correct.
The raw pool may contain partial turns. Equal-length blocks use disjoint target
positions until exhausted. Short gaps in the index leave 2,583,446 potential
targets uncovered. The 40% replay draws 432 of 449 prioritized full replies
and 11,990 complete actions. Much of the additional text comes from longer
passages. Duplicate pairs lose priority but can still occur in raw windows.

With `--observation-weight .25`, the same aligned rows yield 5.25% of
aggregate loss weight on answer text. Observations remain visible. Normalize
over the whole accumulated update. This is a separate intervention. In a
chat-only corpus, weight zero can leave an entire update ungraded and the
trainer stops with an error.

Run these from the repository root with the local refresh available.

```sh
D=data-refresh-20261225/ready/data
PY=.venv/bin/python
$PY exposure.py --data "$D" --save out-next/exposure.json
$PY exposure.py --data "$D" --mix chat=.43,code=.07,history=.12,godot=.08,rust=.08,lean=.08,docs=.09,c=.05 --save out-next/exposure-43.json
```

### Results of the paired screen

All four jobs finished. Lower is better in each column. These are means over
seeds 1337 and 1338, from a short screen at 256 updates.

| Policy | Clean mix bits/char | Clean answer bits/token | Mean per answer document | Clean tool-call bits/token |
|---|---:|---:|---:|---:|
| Shuffled blocks | 1.8559 | 7.6162 | 5.2911 | 5.4484 |
| Aligned turns | 1.8609 | 7.4456 | 5.2705 | 5.5189 |

Turn alignment helped both ordinary-answer measures. The primary metric
improved by only 0.0206 bits/token across two paired seeds. The mixed score
and tool-call prediction worsened. This does not justify a new default.

### Repeat the paired screen

Use an isolated experiment directory containing the trainer sources and a
private snapshot at `data/`. The deployed screen on the Air uses
`~/nanogpt-screen-20261226` with the TOML at its root. From a full checkout
with the same data layout, use the path below and choose a fresh results
directory. Each fit starts from scratch. Running the command launches training.

```sh
python ablate.py run --plan recipebook/air_screen.toml --results-dir ablations-air-screen --windows 256 --keep-checkpoints
```

Two seeds, 1337 and 1338, each compare aligned chat against shuffled blocks.
Reverse the order for the second seed. Each run uses the same 25-step warmup,
256 updates, 8,192 tokens/update, small Muon recipe and fixed evaluation mix.
This shorter schedule differs from the 100-step warmup on the completed
10,000-step control. Compare within the screen. Total cost is 8,388,608
training tokens plus evaluation. Use clean per-document answer bits/token
as the primary screen metric. Inspect token-weighted answer loss, code BPC,
calls, throughput and an identical SFT trial. Require confirmation on fresh
seeds before a longer run. Optional arms require an explicit `--only`
selection. The screen keeps quantization off to measure the FP32 models.

`--fixed-windows N` on a longer training run records `fixed.json` and
`best-clean.pt` separately from `ckpt.pt` (mixed validation) and
`latest.pt` (restart state with `--save-every`). The clean checkpoint contains
weights for evaluation and SFT. The initial Air run predates these changes.
`--eval-mix` holds weights fixed when the training distribution changes.

## Choose a tokenizer on equal text

[Preparation](../prepare.py) now shares the training-character budget equally
among populated streams by default. Supply `--tokenizer-mix @mixes.toml` for
recipe weights. Short streams surrender unused quota. The build excludes
training documents that exactly match validation after normalization.
[Refreshing existing data](../refresh_chats.py) reuses its original vocabulary.
It keeps ancestry and matching openers together, requires stronger evidence
to replace earlier sessions and writes a private `provenance.jsonl`.

The [tokenizer comparison](../tokenizer_bench.py) fit 24M training characters
per seed at recipe weights. Each trial encoded the same 400,000 held-out
characters per stream, excluding two duplicate history documents. No round-trip
failures occurred. Means across seeds 1337–1339 follow.

| Vocabulary | Weighted chars/token ↑ | UTF-8 bytes/token ↑ | Chat chars/token | Code chars/token | Tied table at width 384 |
|---|---:|---:|---:|---:|---:|
| Deployed 16K | 3.2462 | 3.2575 | 3.5048 | 3.3239 | 6,291,456 |
| Balanced 12K | 3.3124 | 3.3240 | 3.3587 | 3.1907 | 4,718,592 |
| Balanced 16K | 3.4176 | 3.4296 | 3.4555 | 3.2899 | 6,291,456 |

Balanced 16K improves aggregate compression 5.28% but reduces chat and code
compression. Retain deployed IDs for current checkpoints. A new tokenizer
requires re-encoding and a fresh model. Compare model bits per byte on identical
raw text, time and task accuracy before switching. The 12K option saves
1,572,864 parameters. No cross-tokenizer loss comparison has been made.

```sh
for seed in 1337 1338 1339; do
  RAYON_NUM_THREADS=3 "$PY" tokenizer_bench.py --data "$D" --tokenizer-mix @mixes.toml \
    --vocab 12288 16384 --seed "$seed" --save "out-tokenizer-audit/balanced-24m-$seed.json"
done
```

## Post-training and evaluation

[Verified tasks](../verified_tasks.py) cover sorting, slice edits, Seraph
geometry, conflicting evidence, decoy names, ordered reads, retry, missing
information and refusal by the environment. Training, dev and test have
separate inputs and wording. [Sequence evaluation](../sequence_eval.py) supplies
simulated observations only after matching the expected call. It never runs a
generated command. Missing evidence, wrong answers, invalid control tokens and
missing stops fail the episode.

[SFT](../sft.py) defaults to ordinary answer spans. Use `--target action`
for calls, `stop` for stops or `mixed` for a specified budget. The historical
`assistant` and `ultra` targets remain explicit options. The mixed objective
counts supervised tokens including stops. Input tokens, observations and padding
are masked. The final row of each quota can have partially graded labels.

The first Air trial used 6,400 synthetic answer, 3,200 real replay, 4,000
action and 2,400 recovery labels. The second used 4,000, 8,000, 2,400 and
1,600. Both totaled 16,000 graded tokens. Different example lengths resulted
in 205 versus 138 optimizer steps and different portions of the LR schedule.
These are budget comparisons. The strict adjacent plain-reply filter produced
107 training and nine validation prompts. These are unreviewed examples.
Their small validation set serves as an early warning. All three SFT trials
kept step zero in `ckpt.pt` because validation replay loss increased. The table
uses `last.pt` to show the tradeoff.

```sh
AIR=out-air-refresh-20261225/ckpt.pt
OLD=../agent-lab/nanogpt-chat
run_mixed_trial() {
  "$PY" sft.py --init "$1" --out "$2" --data "$D" --target mixed --mix "$3" \
    --eval-mix answer=40,replay=20,action=25,recovery=15 --max-replay-regression 0 \
    --examples 1536 --batch-size 8 --max-iters 260 --eval-iters 16 --eval-every 50 \
    --graded-tokens 16000 --masked-head --warmup 10 --lr 1e-4 --seed 1337 --keep-last --device mps
}
run_mixed_trial "$AIR" out-repeat/air-mixed answer=40,replay=20,action=25,recovery=15
run_mixed_trial "$AIR" out-repeat/air-replay answer=25,replay=50,action=15,recovery=10
run_mixed_trial "$OLD/out-v3-remote/ckpt.pt" out-repeat/v3-mixed answer=40,replay=20,action=25,recovery=15

OMP_NUM_THREADS=4 "$PY" compare_candidates.py --data "$D" --exclude-train "$OLD/data-v3" \
  --save out-repeat/development.json "$AIR" "$OLD/out-v3-remote/ckpt.pt" \
  out-repeat/air-mixed/last.pt out-repeat/air-replay/last.pt out-repeat/v3-mixed/last.pt
```

[The comparison](../compare_candidates.py) uses the first checkpoint as the
reference. Additional candidates must complete more episodes without worsening
either answer measure to be eligible for human review. A more capable tool
specialist can be kept separately. No release, automatic routing or RL training
is enabled. Before trying reinforcement learning, record reward variation over
several sampled trajectories on new training problems. Exclude constant-reward
groups and keep generation and verification budgets fixed across comparisons.

## Architecture and hardware

The new `--input-skip` experiment adds the initial embedding back before each
subsequent block with a learned, zero-initialized gain. The six-layer model
adds five scalars. The starting logits match a seeded control. The approach
adapts the embedding skip in [upstream nanochat](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py).
Compare separately against the existing `--embed-bottleneck 192` experiment.
A two-update local MPS check with alignment, input skips and 0.25 observation
weight at 32 × 256 produced finite weights and usable checkpoints. This tests
the implementation. Its effect on final quality and throughput is unknown.

[PyTorch on Apple GPUs](https://developer.apple.com/metal/pytorch/) already uses
Metal and tuned MPS kernels. [MoltenVK](https://github.com/KhronosGroup/MoltenVK)
translates Vulkan to Metal. Keep the existing backend pending a profile on
the actual training shape, a compiled baseline, and numerical and gradient
checks. The [prior Metal result](METAL_EVAL.md) applies only to the measured
evaluation workload.
