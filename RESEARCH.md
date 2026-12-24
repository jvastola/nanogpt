# Research map: what to borrow, and in what order

**24 December 2026.** With a 16,384-token vocabulary, the tied presets span 7.34M to 97.54M
parameters. Our prepared v3 snapshot has 152.10M training positions across eight streams.
Start with the [current evidence and pinned revisions](recipebook/UPSTREAM.md) and
[local decision plan](recipebook/TRAINING_CYCLE.md). The older reading list below includes
optional checkouts and PDFs that may only be present on the training Mac.

## Reference repos (`~/corpora/reference/`)

| repo | why it matters here |
|---|---|
| **nanochat** (Karpathy) | Compare its tokenizer, pretraining, SFT, RL and evaluation. The local recipe predates several upstream optimizer changes. |
| **autoresearch** (Karpathy) | A fixed-time search with validation bits per byte. Keep a separate confirmation budget. |
| **modded-nanogpt** (Keller Jordan) | Bundled GPU speedrun records suggest experiments. Measure the contribution of each change here. |
| nanoGPT | The base our `model.py` came from: useful as a diff to see what changed since. |
| **regmix**, **olmix** | Choosing stream mix weights by training many tiny proxy models on random mixtures and regressing the result (we have 8 streams and hand-picked weights). |
| **rho** (Rho-1) | Selective token loss: train only on tokens a reference model says are learnable. We already have reference models and `score_data.py`. |
| smollm, OLMo-core, nanotron | How SmolLM2/3 and OLMo do data mixtures, annealing (a high-quality data phase at the end) and long schedules. |
| Moonlight | Muon at scale (the paper reports about 2× compute efficiency over AdamW in compute-optimal training). |
| **openpi** | Physical Intelligence's reference FAST tokenizer + π0/π0-FAST policies: compare against our `fast_tokenizer.py`. |
| **lerobot** | Robotics datasets/policies (ACT, diffusion policy, π0) and dataset format: a template for the VR motion data. |
| **vector-quantize-pytorch** | FSQ, residual VQ, lookup-free quantization: the building blocks for the planned motion codebook. |
| **AvatarPoser**, **AGRoL** (+ HMD-NeMo paper) | Head + hands → full-body pose: exactly the Quest data the movement recorder captures. |
| MotionGPT | Motion as tokens inside a language model (VQ-VAE motion codes + text): the motion↔caption idea in NEXT_GEN.md. |
| **SWE-smith**, **terminal-bench** | Agent trajectory data and the terminal benchmark: for the Qwen3.5 LoRA track, not the 14M model. |
| mlx-lm | LoRA/fine-tuning on Apple Silicon (already installed). |

## Techniques, ranked for our setup

Effort: S = an hour or two, M = a day, L = several days. "Where" is the file it touches.

### 1. An automated ablation loop on the Air (autoresearch) — M, enables everything below
Fixed small budget per experiment (e.g. `--preset tiny`, 5–10 min on the Air), one metric (val **bits/char**
on chat + code, which `train.py` now prints), keep/discard, log everything. Run each technique below as one
experiment instead of guessing. The Air sits idle between big runs: this turns that into progress.
Use [ablate.py](ablate.py) for fixed windows and [optimizer_sweep.py](optimizer_sweep.py)
for matched learning rates. Track training seconds and clean bits/char separately.

### 2. Muon optimizer for the weight matrices — S/M
Implemented in [optim.py](optim.py) with Newton–Schulz updates on 2-D block matrices and
AdamW on embeddings, head and scalars. [train.py](train.py) passes 0.1 decay by default to
the matrices. Tune the surrounding recipe before adding more optimizer variants.

### 3. Modern block details (nanochat `gpt.py`) — S each, test one at a time in the loop
- **QK-norm** (RMS-normalize q and k): stabilizes training, allows higher learning rates.
- **ReLU² MLP** instead of GELU.
- **Logit soft-capping** (`15·tanh(logits/15)`): stops logits from blowing up.
- **Untied embedding / output head**: nanochat unties them; at our size the embedding is 37% of
  parameters, so this one needs measuring, not assuming.
- **Value embeddings**, **learned residual / x0 scalars**, a **smear** gate: the newer, smaller wins.
- Zero-init output projections. Where: `model.py`.

### 4. Warmup–stable–decay schedule with a long decay — S
The local recipe warms up, holds the peak, then linearly decays for the last **65%**
of updates. A [shared prefix](COMPUTE_MULTIPLIERS.md#reuse-a-training-prefix) can test
different final mixtures. LR and optimizer sweeps must train independent prefixes.

### 5. Right-size model vs data (Chinchilla, nanochat) — S
The historical v3 run used about 4.84 tokens per total parameter. Neither 20 from the
Chinchilla example nor 12 from nanochat's later sweep determines the local optimum.
[Compare the token budgets](scaling_plan.py) with and without attention cost, account for
repeated positions by stream, and compare generated answers after equal-cost SFT.

### 6. Choose the stream mix with proxies (RegMix → DeMix/OLMix/OP-MIX) — M
Train ~30–60 tiny models (a few minutes each) on random mix weights over our 8 streams, fit a regression
from weights → target metric (chat bits/char + the agent evals), pick the best predicted mix. Our weights
(chat 0.40, history 0.12, …) are guesses. This fits two Macs well. Newer methods cut the proxy cost
(DeMix merges per-domain models instead of training per mixture; OP-MIX uses per-domain LoRAs).

### 7. Token-level data selection with a reference model (Rho-1, LaCy) — M
Score each token's loss under a reference model; train on the tokens with the highest *excess* loss
(current model loss − reference loss), skip noise and already-known tokens. We have the pieces:
`score_data.py` (per-document loss), the labels from `label_docs.py`, and v1/v3 checkpoints as references.
LaCy is specifically about what *small* models should learn. Our own labels showed memorized boilerplate is
the junk signal (AUC 0.94): token-level selection generalizes that.

### 8. A quality classifier from labels (FineWeb-Edu style) — M
Label a few thousand documents with a local LLM (Qwen3.5-4B on the Air) using the `label_docs.py` rubric,
spot-checked against your labels, then train a small classifier and filter or reweight every stream. This
is how FineWeb-Edu was built. Where: `label_docs.py` + `prepare.py --min-quality`.

### 9. Anneal on the best data at the end — S (with 4)
SmolLM2/OLMo finish with a decay phase that upweights the highest-quality data. For us: during the decay,
raise chat-with-tools and docs, lower Linux C. Where: `--mix` per phase in `train.py`.

### 10. Distillation from a stronger local model — M/L
Sequence-level: Qwen3.5 (on the Air) rewrites the heading-only reasoning into full reasoning traces for the
`<|ultra|>` voice, and writes paraphrases of your requests. Logit-level distillation needs a shared
tokenizer, so it fits the Qwen LoRA track rather than our own 16k tokenizer. Gate generated data with a
checker where possible (diagnose.py's oracle showed self-ranking doesn't work at 14M).

Lower priority at this size: multi-token prediction heads (DeepSeek-V3), MoE, FP8, long context.

## Agent skills (Qwen3.5 LoRA track)
- **SWE-smith**: 5k expert trajectories made a 32B model reach 40% on SWE-bench Verified; Kimi-Dev
  (ICLR 2026) used them as a cold start. Format: keep only trajectories that solved their task, convert to SFT.
- **daVinci-Dev**: adding agent trajectories already during *mid-training* (not only SFT) helped consistently:
  our `<|tool_call|>` chat stream is a small version of that.
- **CoderForge-Preview** (Together AI): a large open trajectory dataset (SWE-smith, R2E-Gym, SWE-Rebench).
- Evals: Terminal-Bench needs Docker: colima is now installed on the Air.

## VR / robotics (external motion-capture project)
- **FAST** (our `fast_tokenizer.py` follows it) → compare with the reference in **openpi**, and with the open
  **MolmoAct2-FAST** reproduction (trained on a documented 1M-sequence mixture).
- **NAT** (Nov 2026): a learned causal action tokenizer that reports beating FAST on unseen embodiments: the
  current candidate for the "learned codebook" step, alongside **FSQ** (vector-quantize-pytorch).
- **Head + hands → full body**: AvatarPoser (transformer), AGRoL (diffusion), HMD-NeMo (handles missing
  hands): directly applicable to Quest tracking, and a natural target task for the session captures.

## Papers (`~/corpora/reference/papers/`, all verified against arXiv)
FAST 2501.09747 · NAT 2611.28873 · MolmoAct2 2605.02881 · FSQ 2309.15505 · Rho-1 2404.07965 · LaCy 2602.12005 ·
RegMix 2407.01492 · DeMix 2602.00747 · OLMix 2602.12237 · OP-MIX 2605.15220 · Scaling data-constrained LMs
2305.16264 · Chinchilla 2203.15556 · MiniCPM (WSD) 2404.06395 · SmolLM2 2502.02737 · FineWeb 2406.17557 ·
Muon is scalable (Moonlight) 2502.16982 · SWE-smith 2504.21798 · daVinci-Dev 2601.18418 · AvatarPoser
2207.13784 · AGRoL 2304.08577 · HMD-NeMo 2308.11261

## Optimizers: Muon and the alternatives (tested in `experiments.toml`, code in `optim.py`)

| optimizer | idea | evidence | cost |
|---|---|---|---|
| **AdamW** (baseline) | per-parameter adaptive steps | Wen et al. 2025 ("Fantastic Pretraining Optimizers"): most claimed speedups over AdamW shrink once its LR is tuned, so tune it first | 2 states/param |
| **Muon** | orthogonalize matrix momentum with Newton–Schulz | [Matched small-model experiments](https://arxiv.org/abs/2610.21555) favor Muon at equal tokens and AdamW on time-integrated language loss in that implementation | Momentum plus iterative matrix products |
| **SOAP** | Adam in Shampoo's eigenbasis | overtakes Muon at high data/param ratios (Wen et al.); 35% less wall-clock than AdamW at 360–660M (SOAP paper, shorter schedules) | most memory and compute; not implemented yet: add if Muon wins |
| **Lion** | sign of interpolated momentum, found by program search | roughly AdamW-quality; smaller LR, larger weight decay | 1 state |

The [historical scores](recipebook/TRAINING_CYCLE.md#what-the-old-runs-show) motivate
a matched retest. There is no established local 1.3× wall-clock gain for Muon.

## Multi-token prediction (`--mtp`)
Gloeckle et al. 2024: MTP models are *worse* than next-token baselines at small sizes and better only at scale;
KORMo (1B) dropped DeepSeek-style MTP for the same reason; a 2025 paper proposes a curriculum (ramp the number of
predicted tokens) for small models. Expectation here: MTP hurts next-token bits/char at 7–17M params. Its other use,
speculative decoding (predicting several tokens per step at inference), still works even if the loss is slightly
worse: worth measuring separately if inference speed matters.

## Quantization-aware training (`--qat-bits`, `--qat-start`)
ParetoQ (2025): with QAT, 2–3-bit is roughly as good as 4-bit; a 2026 study maps LR schedule x bit-width
(INT8/6/4) for exactly our range (3M–350M, from scratch). Every ablation run reports int8 and int4 post-training
rounding, so QAT is judged on what matters: quality *after* quantization, vs the baseline quantized the same way.

Extra papers in `papers/`: Fantastic optimizers 2509.02046 · Benchmarking optimizers 2509.01440 · Optimizer memory
schedules 2609.04577 · Lion 2302.06675 · SOAP 2409.11321 · MTP (Gloeckle) 2404.19737 · MTP curriculum 2505.22757 ·
ParetoQ 2502.02631 · QAT schedule x bit-width 2605.25966
