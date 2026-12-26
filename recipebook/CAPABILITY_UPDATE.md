# What the 16.91M model learned on December 26, 2026

**Use the refreshed Air base for ordinary chat.** The strongest improvement
in this study was on short, checkable tasks with unfamiliar inputs. The
specialist runs separately. Its entire tool world is a dictionary of synthetic
files. No model-generated command runs on the Mac.

The [follow-up curriculum experiment](CURRICULUM.md) uses this specialist
as its starting point. It measures how much work can be saved checking
answers and grouping similarly sized examples, and what transfers to
independent problems.

## Measured results

On the 96 new development cases the varied curriculum averaged **72/96
(75%)** against **63/96 (65.6%)** for the matched control, a gain of 9.4
percentage points. The previous Air specialist got 49/96. That earlier run
also differed in budget, mixture, batch size, learning rate and dropout.
Use the two 48k pairs to estimate the effect of changing the examples.

| Model | Training seed | Familiar /48 | Transfer /48 | New inputs /96 | Chat bits/token ↓ | By document ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Air base, 10k updates | — | 0 | 0 | — | **5.681** | **4.625** |
| Previous mixed 16k | 1337 | 34 | 25 | 49 | 6.181 | 5.192 |
| Rebalanced 16k | 1337 | 38 | 26 | — | 6.178 | 5.233 |
| Soft targets 16k | 1337 | 32 | 23 | — | 6.009 | 4.811 |
| Control 48k | 1337 | 42 | 31 | 64 | 6.308 | 5.447 |
| Practice 48k | 1337 | 41 | 39 | **74** | 6.283 | 5.438 |
| Control 48k | 1338 | 40 | 29 | 62 | 6.280 | 5.392 |
| Practice 48k | 1338 | 41 | 35 | **70** | 6.289 | 5.391 |

A dash means unmeasured or inapplicable. The two training seeds share one
base model, data seed, tokenizer and task set. The paired gains on new inputs
were +10 and +8. The average familiar score was unchanged at 41. The first
gain came from six additional Python slice corrections and four additional
successful fallback reads. The second included four extra slice corrections
and two extra three-read episodes, but one fewer fallback success. Both
practice models solved all eight three-read cases and **zero of eight sorts**.
This is evidence for better transfer on specific tasks. Two training seeds
and a small number of templates do not establish broad agent capability.

All six new trials reached their exact supervision budgets. The 48k controls
took 265 updates each and practice took 267 and 269. Every trial failed
the replay check on nine validation prompts and worsened both larger chat
measures relative to the base. The step-zero checkpoint stayed selected.
The measurements above use the diagnostic final weights for each fine-tune.
Keep these files opt-in.

The [SoFT paper](https://arxiv.org/abs/2609.32493) motivates the optional
[`--soft-fraction` objective](../soft_targets.py). A frozen base provides
probabilities. Each supervised row gets a probability floor for demonstrated
tokens, with other probabilities rescaled proportionally. At 0.55 the model
retained more ordinary answer accuracy than the 16k hard-label baseline,
but completed two fewer tasks on each 48-case set. This single setting is
insufficient to pick an optimal fraction. Validation always uses hard labels.

## Try an episode

From the repository root, using the local seed 1337 checkpoint, try this two-file
problem. The model sees the task and the tool syntax. Each requested value
becomes visible only after a well-formed read. The simulator receives no
expected answer.

```sh
.venv/bin/python sandbox_agent.py --checkpoint out-capability/practice48/last.pt \
  --task "Read f127349.txt, then read the file it names. Reply with the code only." \
  --file f127349.txt=f234710.txt --file f234710.txt=763918
```

In the local run the model read both names in order and answered `763918` in
41 generated tokens. Change the second value to try a new result. Omit a file
to simulate absence, or use `--file 'f234710.txt=permission denied'` for a
refusal. The trace shows what happened. An `answered` status only means that
the model returned text. The [separate grader](../sequence_eval.py) checks
the entire trace against a reference in development runs.

## Evidence behind the experiment

The video connected formal proof checking to learning from tool environments.
Two useful distinctions survive at this scale.

* **Verification and understanding are different questions.**
  [OpenAI's October release](https://openai.com/index/sharing-ai-progress-in-mathematics/)
  includes machine-checkable Lean formalizations. The [December 23 Clay
  Mathematics Institute update](https://www.claymath.org/news/millennium-prize-problems-update-2/)
  acknowledges the November 20 announcement while emphasizing the ongoing
  work of human understanding. Here an exact checker can verify a sequence
  on a small task. General skill requires other evidence.
* **A varied environment and a reliable grader matter.** [MiMo-V2.6](https://arxiv.org/abs/2610.11959)
  scales the range of environments and resources spent grading as well as
  generation. [Ai2's Olmicro](https://allenai.org/blog/olmicro) filters groups
  with constant rewards in the 275M and 450M runs. Even its smallest model is
  over 16 times this one's size. We measured reward variation before choosing
  how to spend the next update.

The [December study of on-policy distillation](https://arxiv.org/abs/2612.13544)
separates recovery, transfer and forgetting. We track familiar tasks, new
variants and general answer prediction separately. Our runs use supervised
labels. There is no external teacher, policy optimization or distillation
from another service. The [upstream source audit](UPSTREAM.md) and
[paired pretraining screen](AIR_EXPERIMENTS.md#results-of-the-paired-screen)
gave no reason to change the default optimizer, tokenizer or sampler here.

## What changed in training

The first [sampling probe](../rollout_probe.py) used the prior Air specialist
and 48 new **training** tasks with four attempts each at temperature 0.7.
It spent 3,179 generated tokens. Of 192 attempts, 120 passed. Only 12 groups
had both a failure and a success. Another 25 always succeeded and 11 always
failed, including all four sorting groups. Within-group binary reward
comparisons provide no direction on those 36 constant groups. The 37 groups
with at least one success describe oracle selection over four attempts.
Deployment uses a single attempt.

Repeating this diagnostic with practice seed 1337 gave **170/192** successes
in 3,636 generated tokens. Of 48 groups, 42 always succeeded, five always
failed and only one produced both outcomes. No probe prompt exactly matched
the practice pool. These are still familiar training templates. The reward
signal for within-group learning has become even sparser. Move the probe to
harder training situations before paying for a reinforcement learning run.

The opt-in [practice generator](../practice.py) pairs situations that require
different behavior. It swaps the target and distracting filenames without
moving them, removes both permissions, varies the length of a pointer chain,
and changes whether the primary file exists. Other examples vary the number
of readings, Python bounds, list lengths, signs, repeated values and fold
geometry. Successful and failed primary reads share their first action.
The generator teaches that identical prefix only once.

The option replaces part of the synthetic training pool at the same size.
It keeps train-only filename residues, recomputes answers using the task
rules, and preserves the original validation rows. Supervision includes
assistant stops and excludes tool observations. Of 48,000 supervised tokens,
16,320 cover answers, 5,760 replay ordinary chat, 22,080 cover calls, and
3,840 cover recoveries. Equal label budgets allow different sequence lengths,
step counts and execution times. Training time here is not a speed benchmark.

## Evaluation design

* [Familiar development tasks](../sequence_eval.py) use the original task
  distribution with reserved inputs. Their prompts are also part of SFT
  validation. They are useful for debugging.
* [Transfer development tasks](../transfer_eval.py) use separate wording and
  inputs, variable lengths, leading-zero names, three reads, changed evidence
  and paired relevance swaps. The 48 cases at seed 1337 guided development.
  The 96 cases at seed 8417 use new instances of those same templates.
  They measure transfer within these task families. Related cases are
  correlated. The final test split remains sealed.
* Every task gets one greedy attempt with a shared 64-token limit, including
  all intermediate calls and stops. A wrong file, malformed action, missing
  observation, extra call or wrong final answer fails the episode.
* Ordinary chat uses 10,054 answer tokens across 44 documents from 1,526
  screened windows out of 2,048. Both training snapshots are screened for
  exact suffix matches. The first score weights tokens equally. The second
  gives each represented document one vote. Lower is better. These are
  prediction losses with the correct prefix. Human preferences remain unmeasured.

## Where to spend the next run

1. Add independently written tasks from actual project workflows with
   reviewed expected outcomes. Keep entire projects out of training and
   include cases where no call is appropriate. Score calls, final outcomes
   and abstentions separately. Retain the present transfer set as development.
2. For the unsolved sorting family, start with two-item comparisons, duplicate
   preservation and sign handling. Check each independently. Increase length
   only after the model can produce some exact successes.
3. Expand reviewed ordinary-answer replay beyond the current 107 training
   prompts. Compare hard targets with a small soft-target sweep at the same
   48k budget. Require both pooled and per-document retention before any
   general-use promotion. Freeze the recipe before opening a release test.
4. For groups with real reward variation, compare verified successful-sample
   fine-tuning with a policy update at matched generation and grading cost.
   Track the cost of failed attempts and guard against shortcut solutions.

## Reproduce

These commands use a private prepared snapshot and existing local weights.
Keep outputs in a fresh directory. No private records or weights are in Git.
The examples use the original output names for the first seed and `-s2`
for the second. `ckpt.pt` is gated by validation replay and `last.pt` holds
the diagnostic trial regardless of the gate.

```sh
PY=.venv/bin/python
D=data-refresh-20261225/ready/data
AIR=out-air-refresh-20261225/ckpt.pt
OLD=../agent-lab/nanogpt-chat/data-v3
PRIOR=out-next/air-mixed-16k/last.pt
RUN=out-repeat-capability
mkdir -p "$RUN"

OMP_NUM_THREADS=2 "$PY" rollout_probe.py --checkpoint "$PRIOR" --count 48 --k 4 \
  --temperature 0.7 --max-tokens 64 --seed 1337 --data-seed 1401 > "$RUN/probe.json"

run_capability_trial() {
  name=$1
  shift
  "$PY" sft.py --init "$AIR" --out "$RUN/$name" --data "$D" --target mixed \
    --eval-mix answer=40,replay=20,action=25,recovery=15 --max-replay-regression 0 \
    --masked-head --warmup 10 --keep-last --device mps --data-seed 1337 "$@"
}
run_short_trial() {
  run_capability_trial "$@" --examples 1536 --batch-size 8 --max-iters 260 \
    --eval-iters 16 --eval-every 50 --graded-tokens 16000 --lr 1e-4 --dropout 0.1 --seed 1337
}
run_short_trial balanced16 --mix answer=35,replay=20,action=39,recovery=6
run_short_trial soft16 --mix answer=40,replay=20,action=25,recovery=15 --soft-fraction 0.55

run_matched_trial() {
  run_capability_trial "$@" --mix answer=34,replay=12,action=46,recovery=8 \
    --examples 4608 --batch-size 16 --max-iters 350 --eval-iters 8 --eval-every 100 \
    --graded-tokens 48000 --lr 0.00015 --dropout 0.04
}
run_matched_trial control48 --seed 1337
run_matched_trial practice48 --seed 1337 --practice
run_matched_trial control48-s2 --seed 1338
run_matched_trial practice48-s2 --seed 1338 --practice

OMP_NUM_THREADS=2 "$PY" rollout_probe.py --checkpoint "$RUN/practice48/last.pt" \
  --count 48 --k 4 --temperature 0.7 --max-tokens 64 --seed 1337 --data-seed 1401 \
  > "$RUN/practice-probe.json"

OMP_NUM_THREADS=3 "$PY" compare_candidates.py --data "$D" --exclude-train "$OLD" \
  --answers-only --windows 2048 --count 48 --transfer-count 48 --save "$RUN/study.json" \
  "$AIR" "$PRIOR" "$RUN"/balanced16/last.pt "$RUN"/soft16/last.pt \
  "$RUN"/control48*/last.pt "$RUN"/practice48*/last.pt

for model in "$PRIOR" "$RUN"/control48*/last.pt "$RUN"/practice48*/last.pt
do
  OMP_NUM_THREADS=2 "$PY" transfer_eval.py --checkpoint "$model" --seed 8417 --count 96 \
    > "$RUN/$(basename "$(dirname "$model")")-transfer96.json"
done
```

The [comparison](../compare_candidates.py) checks the embedded tokenizer and
scoring windows for all models. With `--answers-only`, it retains full
attention context and projects only clean answer positions for chat loss.
With `--transfer-count`, the review gate additionally requires more transfer
successes. Neither flag promotes weights.

To try the simulator with a reproduction, point its `--checkpoint` at
`"$RUN/practice48/last.pt"`. Weights and reports stay local to that run.
