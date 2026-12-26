# Research checkpoints · 26 December 2026

On December 26, the default branches of nanochat, modded-nanogpt and
autoresearch still matched the three December 24 revisions below. The
[capability study](CAPABILITY_UPDATE.md) adds newer research on verification,
training environments, soft targets and transfer, alongside our local trials.

These are source revisions and experiment notes. A model checkpoint stores weights
and sometimes optimizer state. A source revision records exactly which claims and
implementation we inspected. Use both when recording an experiment.

## What changed upstream

| Project and inspected revision | Relevant evidence | What to try here |
|---|---|---|
| [nanochat · July 3](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L249-L283) | The [March scaling rerun](https://github.com/karpathy/nanochat/commit/1cd94d768f14ac4a20249eedc89df568f3f4d50b) moved the [default](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/scripts/base_train.py#L58) to 12 tokens per scaling parameter. It counts transformer matrices plus the output head, excluding token lookups and value embeddings. Global batch scales roughly as training tokens raised to 0.383. | Refit with our vocabulary, tied weights, contexts and measured throughput. See their [fixed-compute sweep](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/runs/scaling_laws.sh) and [denominator experiment](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md#L502-L545). |
| [nanochat optimizer · July 3](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/optim.py#L138-L181) | Row equilibration, Polar Express iterations, Frobenius renormalization, variance reduction and cautious decay. The [author describes slight gains](https://github.com/karpathy/nanochat/commit/4e014d31b1d57a6c7f38c5db578a2292bc7c3429) from two changes together. | Our [Muon](../optim.py) uses five Newton–Schulz iterations and conventional decoupled decay. After tuning it, test [MuonEq](https://arxiv.org/abs/2603.28254) and [Muon+](https://arxiv.org/abs/2602.21545) separately. These change updates and need quality tests. |
| [autoresearch · March 26](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md#L23-L37) | A fixed five-minute search objective using validation bits per byte. The [recipe](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/train.py#L437-L447) has 524,288 tokens per update, matrix LR 0.04 and cautious decay 0.2. | Copy the budgeting discipline. Recheck any time winner on held-out seeds, post-training and our much smaller batches. |
| [modded-nanogpt · September 28](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/README.md#L226-L231) | [Track 1 entry 92](https://github.com/KellerJordan/modded-nanogpt/pull/360) bundles ANVIL, early sampled softmax, FP8, attention changes and graph capture. | Profile vocabulary work here. A bundled CUDA record gives no isolated optimizer effect on MPS. Sampled softmax changes the objective. |
| [Parameter Golf · May 4](https://github.com/openai/parameter-golf/blob/f5c079314c4877fbb0af378c0abade5a8ca33d3a/README.md#L12-L52) | Compression under a 16 MB artifact and 10 minutes on eight H100s. Leaderboard variants include score-first test-time training. | Keep adaptation experiments separate from frozen-model scoring. Check [nanochat's negative transfer results](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/dev/LOG.md#L19-L72) before porting. |

## What would change our decision?

- **Scaling.** [Chinchilla](https://arxiv.org/abs/2203.15556) linked model size and
  training tokens at fixed compute. Its 70B/1.4T example implies about 20 tokens
  per parameter. [Counting conventions and tuning](https://arxiv.org/abs/2406.12907)
  affect the fit. [Data-limited scaling](https://arxiv.org/abs/2607.25271) models
  the declining value of repetitions. [Training plus repeated inference](https://arxiv.org/abs/2604.01411)
  can favor a smaller model trained longer. Estimate those costs separately.
- **Optimizer.** [A paired A100 comparison](https://arxiv.org/abs/2610.21555)
  used 17.7M and 33.6M causal models, 23 candidates and five matched evaluation
  seeds. Muon used data better. AdamW won the language-model loss comparison
  integrated over time with those reference kernels. A [fine-tuning study](https://arxiv.org/abs/2611.03633)
  also observed reversals after SFT at larger pretraining budgets. Keep both
  optimizers through the [matched local runs](TRAINING_CYCLE.md).
- **Decay.** [A small MoE study](https://arxiv.org/abs/2611.02529) found that
  joint learning-rate and decay tuning removed much of an apparent scaled-decay
  gain. Our models are dense. Test the interaction before adopting a new rule.
- **Post-training.** For a checkable task, [RL sampling allocation](https://arxiv.org/abs/2603.12151)
  trades responses per problem against distinct problems and update count.
  Compare to filtering the same samples for SFT. Track all generated tokens,
  failed attempts and verifier time.

## Refresh before a significant training spend

Open the commit differences for [nanochat](https://github.com/karpathy/nanochat/compare/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd...HEAD),
[autoresearch](https://github.com/karpathy/autoresearch/compare/228791fb499afffb54b46200aca536f79142f117...HEAD),
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt/compare/4ea6b937337a4889b8cfe3f38a93d120048d8f71...HEAD)
and [Parameter Golf](https://github.com/openai/parameter-golf/compare/f5c079314c4877fbb0af378c0abade5a8ca33d3a...HEAD).
Search the actual diffs as well as commit subjects. A mention of Chinchilla
can be a historical comment alongside a different active ratio.

For a local clone with the relevant history, point `repo` to it and use the
latest reviewed revision as the lower bound. These commands read local Git history.

```bash
repo=~/corpora/reference/nanochat
pin=92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
pattern='chinchilla|target.param.data.ratio|scaling.params|muon|polar.express|weight.decay|warmdown|batch.size|chat.rl'
git -C "$repo" log -i --grep="$pattern" --extended-regexp --oneline "$pin..HEAD"
git -C "$repo" log -i -G "$pattern" --oneline "$pin..HEAD" -- scripts nanochat runs dev
git -C "$repo" grep -inE "$pattern" HEAD -- scripts nanochat runs dev
```

For each candidate record revision, code location, training and evaluation data,
parameter definition, token and tuning budgets, hardware, metric, uncertainty and
the simplest local experiment that could disprove it. Preserve negative results.
Advance a pin only after reviewing intervening changes. Commit frequency and star
counts do not measure training quality.
