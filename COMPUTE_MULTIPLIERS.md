# Nanochat roadmap — better answers and faster training

The [M1 Ultra capability plan](recipebook/M1_ULTRA.md) prioritizes evidence
retrieval and recovery from missing data, then compares three model sizes
at a fixed token budget. It includes first-day checks for the Studio.

**Current experiments** · The [Air run and follow-up checks](recipebook/AIR_EXPERIMENTS.md)
measure answer exposure, tokenizer compression, held-out response prediction and
complete generated tasks separately. The [curriculum comparison](recipebook/CURRICULUM.md)
measures the cost of checking known answers, adapting how labels are spent
and grouping similarly sized training examples.

**Goal — make nanogpt-chat more useful on real requests.** A good answer follows the instructions,
uses evidence from the conversation or repository, and stops when the task is done. Track how
often the model succeeds on the first try and what that costs in training time and inference latency.
Start on the Mac and use the same quality targets when comparing GPUs or custom accelerators
on time, money and energy.

**First comparison.** Save replies from one base checkpoint. Test a decoding change on those
same prompts, then compare the base with assistant-only supervised fine-tuning (SFT) using the
same decoder for both. This separates gains we can get today from gains that require training.
The proposed budgets, distributions and decision thresholds below are starting points for tests.

Use the [training cycle](recipebook/TRAINING_CYCLE.md) to choose between more data, a larger
base, assistant supervision and verified rollouts. It includes a reproducible AdamW/Muon
comparison and a [dated review of upstream changes](recipebook/UPSTREAM.md).

## What to build, in order

| When | Work | First deliverable | Decision |
|---|---|---|---|
| First | [Measure quality and cost](#1-measure-the-whole-development-loop) | Frozen prompts, baseline replies, replayable batch and timing breakdown | Which failures are most common and which stage costs the most? |
| Before rebuilding data | [Curate and balance the corpus](#2-data-quality-and-distribution) | Shared splits, source audit and token counts for each stream | Does better selection help at the same token budget? |
| With a base checkpoint | [Improve generated answers](#3-post-training-and-output-quality) | Paired results for decoding, SFT and the next experiment chosen from observed errors | Do users get more correct answers without losing existing skills? |
| In parallel | Remove wasted work and test latent prediction | Suffix-only scoring, a batched Muon update and a GPT + JEPA comparison, each isolated | Which saves time to a quality target or improves quality at equal cost? |
| On the first suitable GPU | [Establish a software baseline](#5-kernels-and-gpu-hardware) | Eager, compiled and mixed-precision results, then one custom kernel for the measured bottleneck | Does the gain survive compilation, evaluation and checkpoint costs? |
| As context, data or capacity grow | [Compare alternative architectures](#4-future-architectures) | One long-context test and one capacity test against a tuned dense GPT | Where does each design start paying for itself? |
| Before buying hardware | [Simulate a reusable FPGA tile](#6-fpga-development-before-a-board-purchase) | Bit-accurate reference, synthesis report and a cost model including transfers | Can any candidate board beat optimized software for a recurring workload? |

## 1. Measure the whole development loop

### What counts as a better answer?

Build a **100-prompt development set** from unseen work, with 20 prompts in each row below.
Keep a second, disjoint set with the same balance for the final comparison. Save the required
facts, constraints and acceptable outcomes before generating replies. Use the same prompt IDs,
context, chat template, token limit and decoding seeds within each comparison.

| Prompt family | A first-try pass requires |
|---|---|
| Everyday requests and writing | A direct, accurate answer in the requested voice, length and format |
| Multi-turn follow-ups | Carry forward the relevant facts and honor the latest correction |
| Code and debugging | Identify the cause or produce a patch that passes the specified tests in an isolated fixture |
| Tool use and recovery | Choose a suitable action, supply working arguments and use the result. Include cases that need no tool |
| Missing or conflicting evidence | Ask for the missing detail or state the uncertainty without inventing a file, result or completed action |

Report **first-try passes / prompts** overall and by family. For open answers, hide model names,
randomize left/right order and record wins, ties and losses. Score correctness and instruction
following before style. Track unsupported claims, repeated lines, answers cut off at the token
limit, median length and latency. A shorter answer that skips part of the request fails.

**Decision rule.** Pick the primary measure before each run. For the first SFT trial, look for
at least five additional passes per 100 development prompts. Average paired differences across
seeds for each prompt, then bootstrap prompts to get a 95% confidence interval. If the interval
includes zero, collect more independent examples. Investigate any family that gets worse.
After selecting the recipe, run the sealed comparison once. Keep the previous checkpoint and
decoder if the improvement fails to repeat or a regression remains unresolved.

### Cost and reproducibility

Use [the existing benchmark](recipebook/BENCHMARKS.md) for timing and
[`multipliers.toml`](multipliers.toml) for the initial training budget. Its `tiny` run is
1,200 updates × 32 rows × 128 tokens = **4,915,200 tokens**. Repeat promising results at
`small`. Keep the one-pass and repeated-data regimes separate.

| Question | Primary measure | What to include |
|---|---|---|
| Can we test more ideas? | Completed paired comparisons per day and cost per comparison | Queueing, setup, compilation, training, checkpoint I/O, evaluation and failed attempts |
| Does the model learn faster? | Elapsed time to a predeclared clean bits-per-character (BPC) target | Same held-out windows, stream weights and scoring intervals. Also report quality at fixed time and mark missed targets |
| Does a kernel help? | Complete update or evaluation time, peak memory | Sampling, transfers, forward, backward and optimizer where applicable. Report warm throughput separately |
| Does the agent improve? | Correct held-out tool or diff choices per second | Accuracy, tool-name exact match, prompt processing, candidate scoring and decoding time separately |

**What the training loop records now**

- [`train.py`](train.py) writes the revision, device, runtime versions, data signature and resolved
  flags to `run.json`. Explicit flags override recipe defaults. The completed record includes
  tokens drawn per stream and setup, training, evaluation and checkpoint times. [`ablate.py`](ablate.py)
  rejects stale results when its run identifier changes. Use a fresh `--results-dir` for new comparisons.
- Evaluation uses separate random generators. Add `--fixed-windows 120` to score the same windows
  at every evaluation and `--target-bpc 1.2` for an example time-to-target measurement.
  The benchmark's `score` is raw BPC. Clean BPC excludes scored suffixes found verbatim in
  training. A null `target_seconds` means no qualifying measurement.
- Alternate baseline and candidate on an idle device. Report median and spread across at least
  three timings. For changes to learning, run at least three paired seeds and show each delta.
  Extend [the matched-update tests](tests/test_benchmark.py) to each new device.
  Use synthetic inputs for portability and timing. Keep personal data, activations and trained
  weights on trusted machines.

**Rank by time saved.** If a stage takes 20% of a run, making it 4× faster yields
`1 / (0.80 + 0.20 / 4) = 1.18×` overall. Reprofile after each change. For a custom implementation,
estimate payback as engineering hours divided by hours saved per run. Favor changes that also
unlock a larger batch, longer context or a new experiment.

To isolate the optimizer, vocabulary head and attention changes on a prepared eight-stream
`data-v3` corpus, run the optional [ablations](multipliers.toml) against the same Muon control.
This launches four full 1,200-update runs. Compare the clean BPC and runtime in the report.

```bash
uv run --no-default-groups python ablate.py run --plan multipliers.toml --only stack,batched_muon,chunked_head,gqa_2
```

### Reuse a training prefix

With a prepared eight-stream `data-v3` corpus, run the control through step 1,200 and save the
start of decay at step 420. Each variant inherits the original schedule, evaluation weights,
live model, optimizer and sampler state. These three runs use **2,760 updates** per seed
(`420 + 3 × 780`) against 3,600 for independent runs. Measure wall time including I/O.

```bash
uv run --no-default-groups python train.py --data data-v3 --out out-control --preset tiny \
  --recipe nanochat-muon --sampling shuffle --strict-mix --max-iters 1200 \
  --warmup 100 --dropout 0 --eval-every 300 --eval-iters 10 --fixed-windows 120 --branch-at 420 --save-every 300 \
  --mix chat=.40,code=.10,history=.12,godot=.08,rust=.08,lean=.08,docs=.09,c=.05
uv run --no-default-groups python train.py --branch-from out-control/branch-420.pt --out out-chat \
  --mix chat=.43,code=.10,history=.12,godot=.08,rust=.08,lean=.08,docs=.09,c=.02
uv run --no-default-groups python train.py --branch-from out-control/branch-420.pt --out out-docs \
  --mix chat=.40,code=.10,history=.12,godot=.08,rust=.08,lean=.08,docs=.12,c=.02
```

Use fresh output directories and an unchanged dataset on the same device. Compare the final
`fixed_scores` entries in each `run.json` at step 1,200. Branch timings cover only their own
segment. For recovery during the control run, use `train.py --branch-from out-control/latest.pt
--out out-control` while there are updates left. The separate `--resume` option extends the best
checkpoint with a new schedule. See the [replay tests](tests/test_training_runtime.py).

## 2. Data quality and distribution

### Build a corpus we can audit

1. **Inventory the sources.** Extend [data preparation](prepare.py) with a local manifest for each
   snapshot. Record source and revision, permitted use, parent session or repository, content
   hash, stream, split and any rejection reason. Keep personal text and derivatives local.
   Report document and token counts before and after each filter.
2. **Split once across all stages.** Redact and normalize, merge shards, then group exact and
   near duplicates across streams. Keep conversation forks together, and link copied code,
   patches and their source files. Aim for 90% train, 5% development and 5% sealed test by
   group, reserving recent work for test. Screen training data for matches to benchmark
   prompts and solutions. Fit the tokenizer on training data only. Reuse the split map for
   SFT, teacher outputs and preference pairs. Today the GPT and Qwen builders split independently.
3. **Select examples worth learning from.** Prefer resolved conversations with complete calls
   and evidence for the final answer, focused commits with tests, maintained source files and
   version-matched docs with working examples. Remove generated copies, broken exports and
   boilerplate. A failed tool call followed by a good recovery is useful context. Supervise
   the successful correction and leave the failed action ungraded.
4. **Audit the filter.** Use [document loss](score_data.py) to sample ordinary examples and both
   extremes. Try `score_data.py --data data-v3 --out out-control --batch-size 32 --bucket --head-chunk-size 1024`
   to score similar-length windows together. Keep document IDs and review thresholds fixed.
   Extend [blind 1–5 review](label_docs.py) beyond chat and code. Start with 50 items
   per stream, including rejects. Quarantine 1–2, keep 3 for broad coverage and prioritize
   verified 4–5 examples for SFT. Inspect rare languages and difficult code before dropping
   high-loss material. Compare the filter on and off at the same token budget and stream weights.
   Keep redaction and evaluation exclusions active in both runs.

### Pretraining and the final 780 updates

The control comes from [the eight-stream plan](multipliers.toml). Each percentage is the expected
share of **training tokens** because each sampled row has the same length. Keep that control
distribution as the evaluation target in [`mixes.toml`](mixes.toml) throughout.

| Training mix | chat | code | history | godot | rust | lean | docs | c |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Control throughout | 40% | 10% | 12% | 8% | 8% | 8% | 9% | 5% |
| More chat during decay | 43% | 10% | 12% | 8% | 8% | 8% | 9% | 2% |
| More docs during decay | 40% | 10% | 12% | 8% | 8% | 8% | 12% | 2% |

Once checkpoint branching reproduces the control, run the first 420 updates identically.
For the remaining 780, move three percentage points from C to either chat or docs. That shifts
about 96,000 of the 3,194,880 decay tokens on `tiny`. Hold filtering, tokenizer, sampler and
total tokens fixed. Check for losses on C and general code in both variants.

- **Before training**, check the resolved weights against `meta.json`. [`train.py`](train.py)
  defaults to 70% chat and 30% code and renormalizes over available streams. Stop the comparison
  if a required stream is missing. Log actual tokens drawn, distinct positions visited and
  passes per stream (tokens drawn divided by eligible tokens). Flag any repeat in a one-pass run.
- **When scoring**, use the same validation windows and exclude suffixes that match training in
  *any* variant. [`fixed_windows.py`](fixed_windows.py) memory-maps validation streams and caches
  exact-match masks under `DATA/.overlap-cache/`. For comparisons across different corpora,
  combining the masks is still separate work.
  Compare fixed-target `score_clean`, `score_clean_reply` and first-try passes. Use the
  [mixture search](MIXING.md) for a wider sweep only after this test. Its fit uses raw BPC, so
  confirm candidates on clean windows and generated answers at `small`.

## 3. Post-training and output quality

Start with the [in-memory tool-use pilot](recipebook/AGENT_PILOT.md) for a task with a
deterministic outcome. Score when to avoid a tool, which file to read, how to use the
returned information and when to stop. Keep the broader chat prompts in the release test.

### Start with the same weights

Use `--keep-checkpoints` for [ablation runs](ablate.py) that will feed SFT or generation tests.
Compare min-p sampling with and without the DRY repetition penalty using
[`bpc_eval.py --gen 100 --samplers minp,dry`](bpc_eval.py). This samples validation turns for
repetition and length checks. For the separate 100-prompt test, save one reply per prompt and
seed with [`chat.py`](chat.py), toggling `--dry 0` and `--dry 0.8`. Check short replies and code
where repeated lines may be correct. Use [`diagnose.py`](diagnose.py) to locate where bad
samples diverge. Freeze the decoder before comparing checkpoints.

For the control above, these commands score the best validation checkpoint. The agent
evaluation needs held-out history and tool calls. Each batch of eight prompts scores 32
candidates together. Greedy decoding groups prompts with equal effective context length.
Compare against `--batch-size 1` on the same items and seed.

```bash
uv run --no-default-groups python bpc_eval.py --data data-v3 --out out-control --gen 100 --samplers minp,dry --kv-cache
uv run --no-default-groups python agent_evals.py --data data-v3 --out out-control --batch-size 8 --kv-cache
```

### Supervised fine-tuning for the scratch GPT

Start with [`sft.py --target assistant`](sft.py) on the base checkpoint's
matching chat binaries. With `prepare.py --tools`, assistant blocks include tool calls, any
thinking and the end marker. User turns and tool results supply context. Test the loss mask on
a full call → result → answer exchange. Next, compare ordinary SFT with reviewed replies at
equal supervised-token budgets. Add support for reusing the base tokenizer and masking individual
rejected turns before building that variant. Test omitting thinking separately.

**Proposed distribution for reviewed replies.** First preserve the original task mix to measure
the effect of review alone. Then try the weights below on the same reviewed pool. Assign one
primary task per target and count tokens that actually contribute to the loss.

| Primary task | Share of supervised tokens | What earns a place |
|---|---:|---|
| Direct answers and writing | 30% | Follows every constraint, matches the requested voice and finishes cleanly |
| Code and debugging | 25% | Explains a reproducible issue or supplies a tested change |
| Multi-turn work | 20% | Uses the latest correction and preserves earlier requirements |
| Tool use and recovery | 15% | Makes a complete call or interprets a result correctly, including after an error |
| Clarification and uncertainty | 10% | Identifies the missing fact and asks a specific question or gives a bounded answer |

Cap contributions from any one session. If a category runs short, record the deficit and
collect more independent examples before increasing its weight. Compare planned and observed
shares by task and reply length so long patches cannot silently dominate training.

### Teach the model to find parallel work

Try the [geometry and parallel programming pilot](recipebook/PARALLEL_DATA.md) inside the
code and debugging allocation. Reserve 10% of that category (2.5% of all supervised tokens)
for examples that identify shared work, preserve a stated property and test an alternative
implementation. Compare with ordinary reviewed code at the same token budget. This is
a proposed data experiment. The current sampler has no automatic category quotas.

The [first runnable pilot](recipebook/PARALLEL_DATA.md#run-the-fold-experiment) fine-tunes
two separate copies of the scratch GPT. It checks whether the model can choose a rigid
transform or pointwise warp and decide whether cached coordinates are still valid. Keep
these specialist checkpoints separate from general chat until a mixed-data trial checks
for regressions.

### LoRA fine-tuning for Qwen3.5-0.8B on MLX

Compare the untouched model with the four variants supported by the
[LoRA runner](posttrain/run_sft.sh). The [builder](posttrain/build_sft.py) aims for these
shares of **training examples** before final cleaning.

| Variant | Personal conversations and tools | General instructions | Math replay | Question |
|---|---:|---:|---:|---|
| `personal` | 100% | 0% | 0% | How much does personalization alone help? |
| `if` | 0% | 100% | 0% | How much comes from general instruction practice? |
| `mix` | 50% | 50% | 0% | Does general practice preserve instruction following? |
| `replay` | 40% | 40% | 20% | Does math practice preserve arithmetic without losing personal usefulness? |

Run [preflight](posttrain/check_sft.py) on every variant. Report retained examples, **supervised
tokens** after templating and masking, and counts for direct replies, tool calls and recoveries.
Equal example counts can give long answers more weight. Match supervised tokens for confirmation.
Evaluate on common personal prompts plus identical IFEval and GSM8K subsets using the
[MLX evaluator](evals/run_sota.sh). Each variant has its own validation mix, so its validation
loss alone cannot pick the winner.

### Choose the next experiment from the errors

These are follow-up experiments. Start with the most frequent error on the development set
and change one thing at a time. Distillation, DPO and GRPO need additional training workflows.

| Recurring failure | Next controlled test | What would justify keeping it? |
|---|---|---|
| Invented path or API | Supply a relevant repository excerpt within the context budget. Compare with no excerpt and a distracting excerpt | More correct file and symbol references when supported, fewer guesses when evidence is missing |
| Malformed calls or wrong arguments | Toggle [constrained decoding](sampling.py), then test one [validator](tool_validator.py) feedback pass on mocked tools | More tasks solved with correct arguments. Report first try, retries, unnecessary calls and latency separately |
| Weak explanations or fixes | Have a stronger local model rewrite a subset of training replies. Verify facts or run fixture tests, then replace the originals for a sequence distillation trial | Better unseen answers than reviewed SFT at the same token budget |
| Verbose, evasive or looping replies | Pair the model's failed sample with a verified answer to the same training prompt. Compare direct preference optimization (DPO) against SFT on the preferred answers alone | More blind wins after matching for length, without worse correctness or more cutoffs |
| Repeated failures on checkable tasks | On Qwen, compare SFT on passing samples with group relative policy optimization (GRPO) using isolated tests or exact answers as rewards. Keep SFT replay | Higher first-try success on unseen tasks at equal total cost, including sample generation, with instruction following preserved |

Use [tool-name and four-way choice scores](agent_evals.py) to diagnose errors. A model can pick
the right diff and still fail to write one. For example, ask it to fix a failing test, apply the
generated patch in a disposable copy and run the test plus a regression check. Count a pass only
if both succeed. For each new data version, use development failures to choose *categories*, then
source fresh training examples for them. Keep evaluation prompts and answers out of training.
See the [post-training recipes](recipebook/POST_TRAINING.md) for method details.

## 4. Future architectures

[`GPT.hidden`](model.py) now exposes contextual states before the vocabulary head. The evaluator
and the JEPA experiment share this interface. The sizes below come from tensor shapes and the
performance examples are hypothetical.

### First bet — JEPA for predicting actions and code changes

A Joint Embedding Predictive Architecture (JEPA) learns to predict a representation of a target
from the available context. [I-JEPA](https://arxiv.org/abs/2301.08243) motivates prediction in
representation space. [LLM-JEPA](https://arxiv.org/abs/2509.14252) explores paired views in
language. We already have two natural pairs in [`agent_evals.py`](agent_evals.py).

| Visible context | Target encoded separately | Test |
|---|---|---|
| Conversation up to the tool-call marker | The next complete tool call | Four-way `term` accuracy and greedy tool-name exact match |
| Commit message and repository | The corresponding diff | Four-way `swe` accuracy with same-repository distractors and diff BPC |

[`jepa.py`](jepa.py) implements a first experiment on complete training targets. Run
`uv run --no-default-groups python jepa.py --data data-v3 --init out-control/ckpt.pt --stream chat --mode true --out out-jepa-true`.
Repeat with `--mode token` and `--mode shuffled` in separate directories. Use `--stream history`
for short diffs. The frozen target cache lives in `data-v3/.jepa/`. Retrieval in `jepa.json`
uses training examples. Compare the checkpoints on held-out tasks before drawing conclusions.

1. **Build the pairs.** Use [`prepare.py`](prepare.py) with `--tools` and `--history REPO`. Split by
   conversation or commit before extracting pairs, remove duplicates across splits and freeze
   held-out choices. Exclude clipped calls. The context encoder must never see the target.
2. **Train a hybrid.** Keep the causal decoder and next-token loss. Feed the final visible state
   into a small MLP predicting a pooled target vector. For the first trial, encode targets with
   a frozen copy of a common starting checkpoint, cache them by checkpoint and example, and add
   `λ × (1 − cosine(prediction, target))` to the token loss. The target path receives no gradients.
   A moving-average target encoder is a later experiment and requires fresh targets.
3. **Isolate the signal.** Compare the same starting GPT on the same examples with token loss
   alone, with the auxiliary loss, and with shuffled target vectors. Track embedding variance
   and retrieval against distractors to detect collapse. Keep the original generative tests and
   clean reply BPC. Count teacher preparation, cache reads, predictor work and training time.
   If steps take 25% longer, matching total training time requires 20% fewer steps even before
   cache construction.
4. **Test two ways to save compute.** First ask whether the hybrid reaches the same tool accuracy
   in less training time. Separately, pre-encode a reusable candidate library, rank it with vector
   dot products of normalized embeddings and rescore only the shortlist with GPT. Compare against batched GPT scoring using the same
   choices, with cold and warm caches. Report shortlist recall and total latency. Keep open-ended
   generation as its own test. A latent similarity score cannot establish text quality.

**Higher-risk experiment — a two-level decoder.** If latent prediction proves useful, let a small
local encoder summarize every 16 completed tokens. A deeper planner predicts the next span's
embedding from past summaries. A shallow causal decoder uses the prediction to generate the
actual tokens. At 2,048 tokens the planner sees 128 positions. The local encoder and decoder
still process all 2,048. Train with the true future embedding only as a loss target. Compare
against both a shallow GPT and a full-depth GPT on reply BPC, tool accuracy and total latency.
Drop the planner if the shallow model matches it or exact arguments become less reliable.

**Longer term — an action-conditioned world model.** Following the idea of
[V-JEPA 2](https://arxiv.org/abs/2506.09985), train a predictor on recorded
`(context, tool call) → result embedding` transitions. Test whether it retrieves the recorded
result among similar alternatives and how prediction error grows over several steps. Only then
test whether it can prune candidate plans before expensive rollouts. Logs show the outcome of the
action actually taken. Validate alternative plans in a controlled environment before claiming
fewer tool calls per solved task.

### Other designs and the hardware they would need

| Trigger | Smallest useful experiment | Main cost and decision |
|---|---|---|
| Agent decoding dominates | Test `chat.py --kv-cache` on existing checkpoints. Once the window slides, [decoding](sampling.py) recomputes the full current window. Separately train `--preset small --n-kv-head 2` for [grouped-query attention](https://arxiv.org/abs/2305.13245). | Two K/V heads for six query heads use one third of the persistent cache elements. Temporary attention inputs still expand to six heads. Measure memory, latency and quality after training. |
| Longer histories make attention expensive | Replace alternate attention layers with a [Mamba-2 state-space mixer](https://arxiv.org/abs/2405.21060). Compare dense, local-window and [hybrid](https://arxiv.org/abs/2406.07887) models at 512, 2,048 and 8,192 tokens. | Measure scan kernels, recurrent state, time to first token and decode speed. Hold tokens per update fixed. Test retrieval of distant tool results and score the same target spans at every length. |
| More capacity is useful but dense layers are expensive | Replace one MLP with four [Switch-style experts](https://arxiv.org/abs/2101.03961), routing each token to one. Start on one device. | Match active MLP width, report total parameters and memory, then measure expert imbalance, dropped tokens and routing time. Expand only if quality per device-hour improves. |
| Memory limits depth | Use the existing `--recur 1-2x2` on `tiny`. Compare four distinct blocks, four blocks with six executions, and six distinct blocks. | Shared weights save parameter storage relative to six distinct blocks. Count all six executions and activation memory. Test keeping repeated weights resident on the accelerator. |

## 5. Kernels and GPU hardware

The first [measured M1 scorer](recipebook/METAL_EVAL.md) fuses softcap and per-token
cross-entropy only during fixed-window evaluation. Its 2.26× isolated gain translated to
1.10× for a complete 16 × 128 forward pass on synthetic inputs. It is opt-in. Profile
the body and repeat with the actual Studio configuration before targeting another kernel.

**Available now.** [`ablate.evaluate_model`](ablate.py) and [BPC evaluation](bpc_eval.py) use
the full context and project only the scored suffix. This halves projected rows for even
windows. [`sft.py --masked-head`](sft.py) selects supervised positions. Try
`--head-chunk-size 1024` in standard cross-entropy training, SFT or [document scoring](score_data.py)
to limit projected rows at once. Recomputing those chunks during backward trades time for memory.
Compare `--muon-batch-size 4` against the scalar default with the [Mac Studio tuner](README.md#mac-studio-setup).

**Then pick one kernel from a profile.**

| Hot stage | Prototype | Correctness and cost checks |
|---|---|---|
| Vocabulary projection and loss | Tile the tied projection, softcap and cross-entropy, keeping a running log-sum-exp and the target logit. Recompute tiles during backward. See [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009). | With the synthetic vocabulary of 16,384 tokens, one FP32 training logits tensor takes 256 MiB on `tiny` and 512 MiB on `small`. Check losses and both contributions to tied-weight gradients. Keep a fallback for auxiliary losses and callers requiring logits. |
| [Muon](optim.py) | Profile the existing batched Newton–Schulz updates on equal-shaped weights before trying a custom kernel. | Standard `tiny` has 4 layers × 4 matrices × 5 iterations × 3 matrix products = 240 products per update. Preserve per-matrix normalization, transpose and scaling. Include packing time and compare optimizer state after several updates. |
| Launches around attention | Keep the existing scaled dot-product attention. Try fusing Q/K normalization and rotary embedding on 64-wide heads, or residual addition and RMSNorm. | Compare to compiler fusion first. Check gradients, precision, epsilon, causal masking and noncontiguous layouts. Use [Triton's fusion tutorial](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) as a starting point. |

**Bring up new devices in stages.** [`train.py`](train.py) and the PyTorch worker in
[`bench_frameworks.py`](bench_frameworks.py) support CPU, MPS and CUDA. Use
`--backend pytorch --device cuda` in the benchmark for NVIDIA CUDA or AMD ROCm.
The benchmark synchronizes workers and labels the runtime because [PyTorch on ROCm also uses the CUDA API](https://docs.pytorch.org/docs/stable/notes/hip.html).
Compare eager FP32, [compiled execution](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)
and [BF16 autocast](https://docs.pytorch.org/docs/stable/amp.html) where supported, changing one
factor at a time. Keep sensitive reductions and Muon iterations in FP32 initially. Retain
[`mlx_train.py`](mlx_train.py) as the Apple comparison.

**Use more devices for independent questions first.** On identical workers, split jobs with
`ablate.py run --shard 0/2` and `--shard 1/2`. Sharding distributes individual runs. On mixed
hardware, assign whole comparison groups with `--only` so each worker runs its own control.
Use separate output paths and merge by full run configuration. When one run becomes the
constraint, test distributed training at fixed global batch size and report synchronization
time, turnaround and total device-hours.

## 6. FPGA development before a board purchase

**Build a matrix tile that can serve more than one model.** Start with frozen weights. A tiled
multiply-accumulate engine plus configurable reductions can serve a scoring head, an MLP or a
JEPA candidate search. Keep the interface explicit about layout, precision, scales and which
weights remain on the device. Training would also need backward passes and frequent weight updates.

### A. A small prototype for simulation

Use the `tiny` squared-ReLU MLP, **256 → 1,024 → 256**. Both matrices together need **256 KiB**
at four bits per weight plus **2.5 KiB** for one FP16 scale per output row. Add activation buffers
and accumulators separately. [`QLinear`](model.py) currently rounds weights in floating-point
tensors. Packed weights, activation quantization and quantization of the tied head are separate work.

1. Generate synthetic CPU reference vectors with [`int4_tile.py`](int4_tile.py). The reference
   uses packed signed INT4 weights, INT8 inputs, INT32 accumulators, scaling, squared ReLU and
   requantization. RTL simulation, synthesis and measurements on hardware remain future work.
2. Simulate one tile in RTL or high-level synthesis. Reuse the vectors in a
   [cocotb](https://docs.cocotb.org/en/stable/) testbench. Sweep tile sizes, stalls and buffer
   depths. Compare integer results exactly, then check model quality against FP32.
3. Synthesize for a candidate part. Record memory banks, DSPs, logic, clock, cycles per tile
   and sustained bandwidth required. Use [FINN](https://finn.readthedocs.io/en/latest/) as a
   quantized dataflow reference. Check post-route timing before relying on a clock estimate.

### B. Test whether scoring is worth offloading

For repeated checkpoint evaluation or [document scoring](score_data.py), keep the output matrix
resident. Send normalized hidden states and target IDs, apply softcap when enabled and return
one negative log-likelihood per position. This example needs an FP16 design with FP32 reductions.
Estimate its resources separately from the INT4 tile. Compare accuracy against the FP32 reference
and latency against the [optimized GPU scorer](#5-kernels-and-gpu-hardware).

| Example for one full `tiny` evaluation batch | Budget |
|---|---:|
| 16 windows × 64 scored positions × 256 features, FP16 | 512 KiB in |
| 1,024 uint16 targets and 1,024 FP32 losses | 2 KiB in, 4 KiB out |
| 16,384 × 256 FP16 head, loaded once per checkpoint | 8 MiB |
| 1,024 × 16,384 × 256 multiply-accumulates | 4.295 billion |

**Illustrative break-even.** At an assumed 10 GB/s effective link rate, 518 KiB takes about
53 µs. If the GPU stage takes 2 ms, a serial transfer-then-compute design must sustain more
than **2.2 trillion multiply-accumulates/s** before allowing for launch, staging, reductions
or the 0.84 ms head load amortized across batches. Replace both assumptions with measurements.
If the tile cannot meet this budget, try resident JEPA candidate search and return only the
top matches. Include index refresh time and compare with a batched GPU search.

**Board decision.** Advance only if the design fits and a recurring job plausibly wins on
end-to-end time or energy at the required quality. On hardware, measure host and board power,
weight reloads and all transfers. Avoid a host round trip per layer. If the workload is too
small or changes too fast, keep the simulator and test vectors for the next accelerator.
