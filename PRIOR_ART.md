# Prior art: who has done this, and what they're doing now (checked 2026-11-30)

Clones of everything below are in `~/corpora/reference/` on both Macs.

## How much of our project already exists

| piece of our project | closest prior art | status |
|---|---|---|
| Train a model **from scratch on your own agent transcripts** (Claude Code / Codex / OpenCode logs, tool calls) | nothing found; only history *viewers* (ccpeek, claude-code-history), a WhatsApp "clone yourself" fine-tune, and **awni/mylm** | **novel** as far as GitHub shows |
| Personalize an existing model on your conversations | **awni/mylm** (Awni Hannun, MLX lead, Mar 2026): Qwen3.5-4B-6bit chat; a "sleep" step has the model write Q&A pairs about past conversations and trains a LoRA on them | a different, complementary approach: memory in LoRA weights. Fits our Qwen LoRA track |
| autoresearch loop on a Mac | **trevin-creator/autoresearch-mlx** (1.9k★, MLX) + **Tiny-Lab** (Apple Silicon research control plane with a hypothesis queue); parthdave-ai / cheeann13 MPS ports | done before. Our `ablate.py` adds written predictions, per-stream metrics, int8/int4 PTQ for every run, and two-Mac sharding |
| nanochat on Apple Silicon | **awni/picochat** ("nanochat in MLX"), **scasella/nanochat-mlx** | exists in MLX; ours is PyTorch-MPS |
| Agent-trajectory data | **yzhao062/agentpile** (updated today): loads public agent-trajectory datasets into one record format | use it to add public trajectories to our tool-call stream |
| Action tokenizers beyond FAST | **Chaoqi-LIU/oat** (Ordered Action Tokenization, RSS 2026 finalist), ActionCodec, X-Tokenizer, VQ-VLA, RepWAM (Nov 27) | active; compare against `fast_tokenizer.py` |
| VR head+hands → body | eth-siplab AvatarPoser / EgoPoser; eth-siplab now on humanoid pose from video | mature baselines |
| Multi-token prediction | **JaydenTeoh/Soft-MTP** ("MTP done right", KL gradient recovery, Nov 2026), jwkirchenbauer/mtp-lm (self-distillation) | active research |

## The three leaderboards that matter for us

**openai/parameter-golf** (5.2k★): the best LM in a **16 MB** artifact, 10 min on 8×H100, scored in bits/byte. It's a ranked
list of tricks for tiny, quantized models, and it ships an **MLX starter for Macs**. Recurring winners:
QK-gain init ≈5, depth recurrence (loop layers 4–5), parallel attention/MLP residuals, LeakyReLU(0.5)², 3× MLP,
high weight decay (0.085–0.09), SmearGate, BigramHash embeddings, EMA weights, int6 QAT / late QAT at 15%,
GPTQ (Hessian-aware post-training quantization), Muon variants (MuonEq-R, Polar Express coefficients),
and score-first test-time training (LoRA TTT on already-scored text).

**qlabs-eng/slowrun** (590★, Karpathy-endorsed): **fixed data (100M tokens), unlimited compute**: our regime, since
your personal data is finite and we train on it for many epochs. Winners: very heavy weight decay (1.6; 0.8 on the
tiny track) plus dropout 0.1, shuffling every epoch, document-level shuffling, EMA and SWA weight averaging, averaging
the last epochs' checkpoints, SwiGLU, U-Net, per-head attention gates, layer repetition late in training, XSA,
**multi-token prediction (it helped here)**, MuonEq-R, weight-decay schedules, and (Sep 2026) a first-order
meta-gradient on the MLP matrices. **Latest (Oct 30):** checkpoint ensembles and weight "soups" of
trajectory averages.

**KellerJordan/modded-nanogpt**: **Latest (Nov 29):** Track 3 ("fewest updates") is now about **hyperball optimizers**:
MuonH / AdamH with an *adaptive radius* (weights constrained to a sphere whose radius follows the loss gradient),
each saving 2–4% of updates. This matches Wen et al.'s follow-up paper "Fantastic Pretraining Optimizers II:
Hyperball Optimization" (2606.16899). So the optimizer question isn't just "Muon or AdamW" any more: an Adam on
the hyperball is competitive.

## What this changes in our plan

1. **Noise.** autoresearch-mlx measured ±0.03 bits/byte run-to-run on 5-minute Mac runs and built `rigor.py`
   (multi-seed, bootstrap / paired tests) to stop chasing noise. Our baseline-only 3 seeds is weaker: next step is
   to re-run anything that looks like a win with 2 more seeds, paired by seed against the baseline.
2. **Dropout and weight decay depend on the regime.** Our ablations see < 1 epoch, where no dropout is right. Real runs on
   your chat data repeat it many times: there Slowrun says heavy weight decay + dropout win. Test both regimes.
3. **MTP:** hurts small models in the next-token-loss regime (Gloeckle), but helped in Slowrun's data-limited
   multi-epoch setting. Test it in the multi-epoch regime too, not only the one-pass ablation.
4. **Speed matters on Macs.** Fixed-time Mac runs favour smaller/faster models (autoresearch-mlx: depth 8 → 4
   was the biggest single win), and compiling the optimizer step gave 1.54× more steps. Our PyTorch-MPS path is
   slower than MLX: porting train.py to MLX (picochat / nanochat-mlx / parameter-golf's MLX starter as templates)
   could be the largest single speedup available.
5. **New hypotheses** (batch 2, after batch 1 finishes; most need small code changes):

   | hypothesis | source |
   |---|---|
   | QK-gain init 5 | parameter-golf (most top entries) |
   | LeakyReLU(0.5)² vs ReLU² vs GELU; SwiGLU | parameter-golf; slowrun |
   | 3× MLP instead of 4× (fewer params, same quality) | parameter-golf; autoresearch-mlx M4 Max |
   | weight decay 0.1 vs 0.4 vs 0.8 (multi-epoch) + dropout | slowrun |
   | EMA of weights / averaging last checkpoints | slowrun, parameter-golf |
   | depth recurrence (repeat middle layers) | parameter-golf, slowrun |
   | parallel attention/MLP residuals | parameter-golf |
   | document-level shuffling (no cross-doc windows) | slowrun |
   | AdamH / MuonH (hyperball, adaptive radius) | modded-nanogpt Track 3, Fantastic II |
   | int6 QAT / GPTQ vs our int4 fake-quant | parameter-golf |
   | MTP in the multi-epoch regime | slowrun |
