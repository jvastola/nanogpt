# Training at the model's current skill level

This experiment continues the [practice specialist](CAPABILITY_UPDATE.md)
from its local `last.pt`. The base model, tokenizer, optimizer defaults and
release test remain untouched. The study is about allocating a small training
budget and measuring what transfers.

## Decision from the December 26 pilots

**Keep the earlier practice specialist for transfer and the Air base for
ordinary chat.** Use batched checks for training feedback after auditing
agreement. Leave adaptive scheduling and length grouping opt-in. None of
these continuations passed the combined quality checks.

| Schedule | Seed | Familiar /48 | Transfer /96 | New skill cases /48 | Chat bits/token ↓ | By document ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Starting practice specialist | — | 41 | 74 | 21 | 6.283 | 5.438 |
| Uniform | 1337 | 41 | 69 | 26 | 6.375 | 5.535 |
| Adaptive | 1337 | 41 | 64 | 24 | 6.412 | 5.587 |
| Uniform | 1338 | 38 | 73 | 29 | 6.376 | 5.555 |
| Adaptive | 1338 | 43 | 70 | 27 | 6.372 | 5.554 |
| Uniform, grouped by length | 1337 | 41 | 67 | 23 | 6.408 | 5.605 |

The two uniform runs averaged 27.5 of 48 new problems, up from 21.
Adaptive scheduling averaged 25.5. Mean transfer fell from 74 to 71 for
uniform and 67 for adaptive. The three suites measure different abilities.
Avoid summing them or choosing a winner on one score alone.

| Schedule and seed | Sort /12 | Agreement /12 | Primary and backup /12 | Pointer chains /12 | Missing file on transfer /8 |
|---|---:|---:|---:|---:|---:|
| Starting practice specialist | 0 | 7 | 2 | 12 | 8 |
| Uniform 1337 | 3 | 6 | 5 | 12 | 0 |
| Adaptive 1337 | 2 | 6 | 4 | 12 | 0 |
| Uniform 1338 | 3 | 8 | 6 | 12 | 7 |
| Adaptive 1338 | 2 | 6 | 7 | 12 | 0 |
| Grouped 1337 | 2 | 6 | 3 | 12 | 0 |

The new curriculum helped short sorts and backup reads. Both adaptive runs
lost the earlier missing-file skill. Grouping by length cost two transfer
successes and three new skill successes versus the same-seed uniform trial.
The identical 71/96 end-of-training check for both schedules missed this
difference. Two seeds for scheduling and one for grouping are exploratory.
All results use final diagnostic weights. The replay check kept step zero
in each run's `ckpt.pt`.

## Work saved on this Mac

For the prior specialist and 96 reserved training problems, checking known
answers in batches took a median **3.03 seconds**. Serial greedy generation
and verification took **15.90 seconds** on the same two CPU threads. The ratio
of medians was **5.25×**. Both paths agreed on the outcome of every episode,
with 41 passing. After warmup, the three batched runs took 2.28, 3.03 and
3.92 seconds. Greedy took 14.97, 15.90 and 49.81 seconds. The audit alternates
order and excludes one-time setup. Throughput varied substantially. This
result applies to the training diagnostic only. Greedy generation remains
the reference for task success.

The uniform seed 1337 control was repeated with other experiment jobs paused.
Immediately afterwards, `--bucket-updates` ran with the same setup. Both
used the same training-world digest and every bucket had the same draw count,
distinct examples and label count. Both scored 71/96 on the last training
check. The grouping reorganized the same supervision into different updates.

| Uniform schedule on Metal | Input positions including padding | Unpadded positions | Padding | Loop seconds |
|---|---:|---:|---:|---:|
| Original ordering | 285,834 | 155,458 | 45.6% | 85.46 |
| Grouped by length | 160,480 | 155,502 | 3.1% | 67.05 |

Grouping removed **43.9% of processed positions**. The 44 additional real
positions are from replaying context when different rows cross update
boundaries. This pair took 21.5% less time (1.27× labels/second).
Elapsed time covers the training loop through the final evaluation and
probe, excluding data preparation and the final checkpoint write.
The same ungrouped control took 65.42 seconds in a different run. Treat
the position count as the reproducible savings and the single timing pair
as an observation on one machine. This experiment changed the data order
and used standard PyTorch operations throughout.

## Run the experiment

From the repo root with the prepared data and prior weights available locally,
use a new output directory each time.

```sh
RUN=out-curriculum-repeat sh recipebook/curriculum.sh
```

The [script](curriculum.sh) accepts `PY`, `DEVICE`, `INIT`, `DATA`, `EXCLUDE`
and `RUN` through the environment. It runs the audit, four training jobs
and a length-grouped trial, then compares checkpoints. The default trainer
uses Metal. Development decoding uses CPU. To run only the independent
development benchmark or only the probe audit, use these commands.

```sh
INIT=out-capability/practice48/last.pt
OMP_NUM_THREADS=2 .venv/bin/python frontier_eval.py --checkpoint "$INIT"
OMP_NUM_THREADS=2 .venv/bin/python audit_curriculum.py --checkpoint "$INIT" --repeats 3
```

## How it works

1. [Generate training worlds](../skill_worlds.py) for signed numerical
   sorting, agreement across readings, conditional backup files and pointer
   following. Each skill has three levels. A separate check on each generated
   world verifies the answer against the instructions and observations.
   The environment is entirely in memory.
2. Reserve eight training probes per skill and level at indices 0–7. Never
   backpropagate through them. Train with indices 100–227, giving 1,536
   additional worlds and 2,880 assistant turns. Reject any duplicate
   tokenized prompt across these worlds, probes, core pools and validation.
   Fail if a reference exceeds 64 generated tokens or the model context.
3. [Check the 96 probes](../curriculum.py) before training and after every
   32 updates. The model receives correct earlier tokens under a causal
   mask. The check projects only the supervised positions and requires every
   predicted token ID, tool call and stop to match. This can check several
   trajectories in one forward pass. An alternate tokenization of the same
   answer, or a close logit tie, can disagree with the text grader.
   [Audit both paths](../audit_curriculum.py) before relying on a new setup.
4. Use equal weights for the uniform control. In the adaptive arm, for each
   skill let p be the current fraction correct on a level and q the lowest
   fraction correct on earlier levels (one at level 1). The relative weight
   is `0.1 + (1 - p) * (0.2 + 0.8 * q)`. This favors the first unsolved
   level and keeps a review floor. The coefficients are experimental choices.
   An easier level still gets practice when a harder one is beyond reach.
5. Within the answer and action quotas, keep 20% of labels for existing
   practice examples. Allocate the rest by skill and level, drawing from
   independent shuffled queues. Recovery and real replay stay on their
   original pools. Record actual labels, draws, distinct examples, the
   training-world digest, probe results, padding and elapsed time in
   `sft.json`. Both arms run identical probe schedules.
6. Each update grades 128 tokens. When an update splits a reply, the next
   update retains earlier tokens as context and masks their loss. Only the
   last row of a quota can have uncharged final tokens. In the optional
   `--bucket-updates` experiment, reserve one stage of rows, group by
   length, then shuffle the order of complete updates. This preserves
   supervised positions for a fixed stage and changes gradient order.
   A different model after that stage can change future adaptive decisions.
   Use the uniform sampler to separate this effect.

## What counts as improvement

All runs start from the same 16.91M model, 16,384-token vocabulary and
256-position context. The data seed is 7331. The training seeds are 1337
and 1338 with reversed trial order. Each trial spends 16,384 supervised
tokens over 128 updates, with 9,339 answers, 3,277 real replay, 2,785 tool
calls and 983 recovery labels. The learning rate peaks at 0.00008 after six
warmup steps, then follows a cosine schedule toward 0.00001. Dropout is 0.04.
Equal supervised counts still allow different padded work and timings.

The [independent skill benchmark](../frontier_eval.py) was frozen before
the trials. It has four examples at each of twelve skill levels, with
separate instructions, observations, signed lists and leading-zero file
names. Two backup worlds can share an initial prompt and require different
actions after the first read. Every development score uses actual greedy
generation with one shared 64-token limit and exact simulated calls. The
probe scoring shortcut is confined to training diagnostics.

Track the original 48 development tasks, the earlier 96 transfer tasks
(seed 8417), the 48 skill problems and answer prediction on the same
screened chat windows. The [comparison tool](../compare_candidates.py)
with `--frontier` adds the skill benchmark to the eligibility criteria.
It requires a gain on every enabled suite and no regression in either chat
measure. The trainer separately checks replay loss. A diagnostic `last.pt`
should never be assumed to have passed those gates.

## What to test next

* The training probes measure exact success on eight instances of one
  generator per level. Vary the instruction templates in the training
  pool independently from the probes. Reserve whole prompt families when
  checking transfer. Keep the existing development scores for comparison.
* Put the same missing observation into situations with no fallback,
  an allowed backup and a forbidden backup. Check the exact action and
  final answer in each. The first seed lost every missing-file response
  on the earlier transfer suite while retaining all four on the familiar
  suite. Track each separately.
* The largest sort level stayed at zero on all four final training probes.
  Separate ordering, counting duplicates and preserving signs. Only grow
  the list length after the smaller operations transfer. Do not spend a
  large rollout budget on groups that still never succeed.
* Repeat the timing comparison with the order reversed, fixed power and
  thermal conditions and more than one training seed before extrapolating
  to the Studio. Check that any speedup survives an equal-quality comparison.
