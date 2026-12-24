# Learning to find parallel work

**Question for the model.** Which calculation do all these outputs share, when does its
result expire, and what must still be true after we reorganize the work?

## Start with the Seraph

Wrap a city around the viewer. Keep the central nine metres of ground flat in every
direction. A tower can tilt, but its roof must stay as wide as its base.

The transformation depends on the object. Sample the curved ground at each point.
For a fully grown tower, keep a local mesh and a single anchor at its foot. At a given
instant, the anchor determines a position and a rotation. Every corner can use them
independently. In the main city pass the shader evaluates the same rule per vertex.
Storing one transform per tower is a separate optimization to benchmark against recomputation.

    world_corner = folded_foot + rotation_at_foot × local_corner

Moving both corners with the same rotation preserves their distance. A different rotation
at each corner can taper the roof. Test at zero fold, the stage boundary and full fold.
Test multiple frames too. A stored transform expires when the anchor, viewer centre or
fold changes. Keep any deliberate growth or scaling separate from the rigid rotation.

This gives three useful fields for a training example. Describe the **data** (local
corners and anchors), the **contract** (flat stage and rigid tower) and the **operation**
(bend the foot, rotate local offsets). Include a case where the same shortcut fails.
For a ray whose next position depends on its last deflection, different rays can advance
in parallel while each individual trajectory still has ordered steps.

## Run the fold experiment

The [geometry checker](../fold_geometry.py) simulates a 2D section with constant curvature
beyond the flat stage. It simplifies the shader so the positions of all four corners can
be compared directly. [The generator](../fold_pilot.py) tries four choices per example.

- `frame` moves the whole panel in the tangent frame at its foot. `warp` bends each point.
- `reuse` reads the old corners for the chosen method. `refresh` recalculates them.
  A cache hit wins when the positions agree within 1e-9 m. This is a work-saving rule,
  with no measured claim about shader speed. Exclude ties between different methods.

Each scene gets both contracts and four single changes. Moving the anchor one metre
or increasing the bend by one milliradian per metre invalidates cached positions.
Changing paint or lighting leaves geometry alone. The prompt names the changed field.
The model learns to choose a plan. It never has to predict numerical coordinates.

Use a Nanochat checkpoint containing the tokenizer and at least 256 tokens of context.
Use fresh data and output directories. The following commands reproduce the varied
language run on Metal. Omit `--diverse` and use separate directories for the control.

```bash
base=out-v3/ckpt.pt
dataset=data-fold-repeat
run=out-fold-repeat
uv run --no-default-groups python fold_pilot.py build --init "$base" --data "$dataset" --diverse
uv run --no-default-groups python sft.py --init "$base" --data "$dataset" --out "$run" \
  --target assistant --device mps --batch-size 8 --max-iters 180 --lr 0.0002 --min-lr 0.00002 \
  --warmup 12 --dropout 0.05 --eval-every 30 --eval-iters 4 --masked-head --seed 17
uv run --no-default-groups python fold_pilot.py eval --init "$run/ckpt.pt" --data "$dataset" \
  --split test --report "$run/test.json"
uv run --no-default-groups python fold_pilot.py eval --init "$run/ckpt.pt" --data "$dataset" \
  --split challenge --report "$run/challenge.json"
uv run --no-default-groups python fold_pilot.py eval --init "$run/ckpt.pt" --data "$dataset" \
  --split values --report "$run/values.json"
```

The builder emits JSONL for inspection and only writes token binaries for training and
validation. The control uses three pairs of instructions. The varied run draws from twelve
pairs, varies the change statement and reverses clause order. Both see the same scenes in
the same sequence with the same labels. Widths are 4–13 m for training, 14 for validation,
15–16 for test and 17–18 for the challenge. The validation loss selects the checkpoint.

Evaluation feeds each prompt in isolation. **Greedy** requires the exact two-word plan and
the end marker within the maximum encoded plan length. **Ranked** chooses the most probable
complete reply among the four options, including the end marker. A perfect scene requires
all eight variants to pass. The reworded test uses the same scenes a second time. The
challenge has 32 fresh scenes with four new pairs of instructions.

### What the pilot learned

Both runs started at update 10,000 of the same 16.91M-parameter v3 GPT on a local M1.
Each used seed 17, 180 updates of 8 × 256 tokens, and about 1.2 minutes of training.
Both selected step 180. Each corpus had 1,024 examples with 4,608 assistant targets
including separators. The varied prompts took slightly more space (73,328 total tokens
versus 72,132), so the sampled windows can contain different numbers of graded tokens.
The original checkpoint ranked the right plan in 48 of 192 familiar-format tests.
None of its unconstrained replies met the strict two-word format and stop rule.

| Greedy joint accuracy | Three instruction pairs | Varied instructions |
|---|---:|---:|
| New widths, familiar prompt format | 192/192 | 192/192 |
| Same scenes, one new pair of instructions | 96/192 | 192/192 |
| Fresh challenge, four more pairs of instructions | 96/256 | 256/256 |
| Challenge with numerical readings replacing the named edit | Unmeasured | 128/256 |

The first rewording motivated the second training run. Use the fresh challenge for
comparing the two runs. All eight cases passed together on 0/32 challenge scenes for the
first model and 32/32 for the varied model. These cases share a few sentence templates.
One seed and a small number of templates limit how far the result can generalize.

**Failure case.** In the additional `values` probe the prompt contains readings such as
`anchor 82 -> 82. bend 1 -> 2. paint 3 -> 3. lighting 4 -> 4.` The varied model still
picked the right geometry method 256 times but always chose reuse. It missed all 128
required refreshes. For an application, check the actual cache key in code. In this
fixture the key is the selected method, anchor, bend, width and height. Any change
requires fresh positions. Paint and lighting can change without invalidating positions.

For the next learning experiment, train on paired before/after readings and reserve
unseen values, combinations of edits and field orders for testing. Compare to the
deterministic key check. Test transfer to another task such as token-window indexing
before drawing conclusions about general optimization ability. These local specialist
weights have no general chat regression score.

## Apply the same question to Nanochat

| Task | Work to share or skip | Property to test | When to recompute |
|---|---|---|---|
| [SFT batches](../sft.py) | Create sliding views once and gather the chosen rows together | Same shifted labels, masks and subsequent random draws | Token stream, mask or context width changes |
| [Document scores](../score_data.py) | Compute the window index once, group similar lengths, project valid rows and sum by document | Same document IDs, next-token pairs, counts, mean loss and share below the threshold | Rebuild the index for new boundaries, token cap or window size. Rescore for new weights |
| [Prompt ranking](../agent_evals.py) | Score independent choices from many prompts in one pass | Each candidate keeps its context budget. Each question keeps its winner and stop conditions | Prompt, choices, context width or model changes |
| [Decoding](../model.py) | Reuse prefix keys and values | Last-token logits match a fresh forward on the current window | Rebuild on a sliding window, prefix edit or new weights |

**Example counterexample.** One document has two windows with 5 and 1 targets. Their mean
losses are 1 and 7. Averaging the means gives 4. The correct answer is 2 because the
first window contributes five targets. The repair is to sum losses and counts separately
by document, then divide once. Reordering whole windows is safe if the document ID travels
with each one. Reordering tokens inside a window changes the context.

## Proposed distribution

Use 25,000 of every million supervised tokens in the [reviewed SFT plan](../COMPUTE_MULTIPLIERS.md#teach-the-model-to-find-parallel-work).
Replace an equal number of ordinary coding tokens. Keep chat, tool and other task weights fixed.

| Share of pilot | Example to collect | Supervised answer |
|---|---|---|
| 40% | Contract plus a straightforward reference | Identify a shared quantity, give a parallel implementation and explain what it preserves |
| 25% | Incorrect optimization and small failing input | Find the violated property, repair the code and add a regression test |
| 20% | Correct alternatives with timing, shapes and memory limits | Pick the best measured option for those conditions, or report a tie |
| 15% | Serial dependencies, stale caches or missing evidence | State what must remain ordered or name the measurement needed to decide |

Source examples from reviewed, permitted code and synthetic fixtures. Include coordinate
maps, gathers with masks, reductions over variable lengths and composable updates.
Split by original problem and repository before generating variants. Keep translations,
mutations, timings and repairs in the same split. Cap the share from any one family.
Count supervised tokens after masking. Keep failed code in the prompt or as a rejected
alternative and grade the verified correction.

Save the source revision, split, input generator and seed, allowed effects, reference output,
tolerances, candidate, first failing case, test outcome and timing environment with each record.
Only time passing candidates. Run reviewed fixtures in isolation, check gradients for
training changes, warm up and alternate the order of trials. Report medians, spread,
peak memory and total time including data movement. Passing sampled tests provides evidence
for those inputs. Label a formal proof only when a checker has verified the stated contract.

Evaluate on unseen problems and shapes. Score first-try correctness, detection of unsafe
reordering, and elapsed time among correct implementations under the same memory limit.
Compare with ordinary reviewed SFT on general coding and chat as well.

## Current checks

Run the [sampling](../tests/test_parallel_sft.py), [scoring](../tests/test_parallel_scoring.py),
[ranking](../tests/test_parallel_agent.py) and [cache replay](../tests/test_decode_contract.py)
tests with synthetic inputs. The cache test shrinks failing traces by deleting tokens.

```bash
uv run --no-default-groups --group dev python -m pytest -q tests/test_parallel_*.py tests/test_decode_contract.py
```

One local Apple M1 Metal check used 512 synthetic documents with 8, 16, 32 and 128 targets
repeated in order, a batch of 32, two layers, two heads, width 64, context 128 and vocabulary
512. Across five timed calls after warmup, median `score_docs` time was 185 ms (183–198)
at revision `37cd28d`, 176 ms (158–183) with vectorized packing and 112 ms (94–120)
with packing and length grouping. Compared arrays agreed at absolute and relative tolerances
of 1e-5. This measures scoring in memory, excluding file I/O and model loading. Remeasure on
the intended hardware and vocabulary before setting a batch size.
