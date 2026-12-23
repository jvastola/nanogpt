# Post-training: what exists, what works at small scale, and our plan (2026-11-30)

Two tracks, because they need different tools:
- **Track A: our own model** (v3, 16.9M params, our 16k tokenizer, PyTorch-MPS). Finished pretraining:
  val loss 1.961; chat 0.666 bits/char.
- **Track B: Qwen3.5 0.8B / 2B** (already downloaded on the Air), with LoRA or full fine-tuning in MLX.

## The techniques

| family | method | what it does | evidence at small scale | where (local) |
|---|---|---|---|---|
| **SFT** | loss on assistant tokens only | base model → assistant that follows instructions/formats | Qwen3.5-0.8B: **+15 IFEval**, GSM8K strict ×3 (format), 100k Smol-SmolTalk chats, 1 epoch, lr 2e-5 | `small-llm-post-training/recipes/sft.yaml`, `nanochat/scripts/chat_sft.py`, our `sft.py` |
| | task mixture in SFT | nanochat mixes SmolTalk + MMLU (×3 epochs) + GSM8K (×4) to teach formats and tool use | nanochat recipe | `nanochat/scripts/chat_sft.py` |
| | model soup of SFT seeds | average 3 SFT runs' weights | Trillion 7B (Tülu-3 recipe) | |
| **preference** | DPO (β 0.1, lr 5e-7) | push up chosen, down rejected vs a reference | 0.8B: **74% reward accuracy, benchmarks ±2**, answers 60% longer (length bias of the data) | `small-llm-post-training/recipes/dpo.yaml`; mlx-lm-lora `--train-mode dpo` |
| | ORPO / CPO / SimPO / KTO | DPO variants: no reference model (ORPO, SimPO), unpaired good/bad labels (KTO) | similar; cheaper | mlx-lm-lora (ORPO, CPO), TRL (all) |
| | **on-policy pairs** | rejected = the model's own samples | the 0.8B study lists off-policy pairs as its main DPO limitation | our `diagnose.py` finds bad samples |
| | **FTPO / Antidoom** | preference at the single token where a repetition loop starts; MSE-anchored to the reference logits | built for repetition loops (Liquid AI) | mlx-lm-lora `trainer/ftpo_trainer.py` |
| **RL (verifiable rewards)** | GRPO / DAPO / Dr. GRPO / GSPO | sample a group per prompt, advantage = reward − group mean (variants differ in std-normalization, length bias, clipping) | 0.8B: **GSM8K 50.1 → 62.7** (3 seeds); a format-only reward *lowered* it to 43.4. Correctness signal is what matters. IFEval −3 (no KL) | `small-llm-post-training/recipes/grpo.yaml`; mlx-lm-lora GRPO/DAPO/Dr.GRPO/GSPO |
| | nanochat "GRPO" | really REINFORCE: no KL, no PPO clip, DAPO token-level normalization, advantage = r − mean | nanochat d20 on GSM8K | `nanochat/scripts/chat_rl.py` |
| **distillation** | **on-policy distillation** | student samples, teacher scores every token (reverse KL per token) | reaches teacher level ~7-10× cheaper than RL (Thinking Machines); SOD: step-wise OPD for small agent models | needs teacher + student with the **same tokenizer** |
| | sequence-level KD | teacher writes responses, student SFTs on them | works across tokenizers | |
| | self-distillation (OPSD/SDFT) | model distils from itself with extra context | in small models SDFT underperforms SFT (2.5× FLOPs) | |
| **memory / personalization** | LoRA "sleep" | model writes Q&A about past chats, LoRA-trains on them | awni/mylm (Qwen3.5-4B) | `mylm/mylm/sleep.py` |
| **after training** | weight averaging / merging | EMA, checkpoint soups, task-vector merges | slowrun, Trillion | our `--ema` |
| | PTQ / QAT fine-tune | GPTQ; QAT during SFT/DPO | parameter-golf; mlx-lm-lora QAT for SFT/DPO/ORPO | our `--qat-bits` |

Caveats from the sources: a 2026 paper argues small models' own rollouts alone aren't enough for sustained RL
gains (mix in teacher/off-policy data); GRPO on one domain costs a few points elsewhere without a KL anchor;
evaluation noise ~1 point on IFEval.

## Plan

Follow the [roadmap](../COMPUTE_MULTIPLIERS.md#3-post-training-and-output-quality) for the order of
experiments and acceptance criteria. Start each preference or reinforcement learning trial
from the same confirmed SFT checkpoint. Use training prompts only for rewrites, preference pairs
and reward optimization. Reserve development prompts for selection and sealed test prompts for
confirmation. Carry the [same split map](../COMPUTE_MULTIPLIERS.md#2-data-quality-and-distribution)
across stages.

### Track B first (the realistic win): Qwen3.5-0.8B → your assistant, on the Air in MLX (mlx-lm-lora)
1. **Baseline evaluation.** Match [the adapter runner](../posttrain/run_sft.sh) by running
   [the evaluator](../evals/run_sota.sh) on the untouched model with `TASKS_ONLY="ifeval gsm8k"`,
   `LIMIT_SCALE=2.71` and a fresh `EVAL_OUT`. Check the item IDs and counts before comparing scores.
2. **SFT on conversations with tool calls.** [Build](../posttrain/build_sft.py) and
   [check](../posttrain/check_sft.py) Qwen chat examples from the original sources. Compare
   `personal`, `if`, `mix` and `replay` on the same prompts. Record the tokens trained in each
   final assistant message, including calls. The runner fixes the seed at zero today. Expose
   the seed for paired confirmation runs.
3. **On-policy distillation 0.8B ← 9B** (same Qwen tokenizer; both on the Air): student samples on your prompts,
   9B-4bit scores each token. The strongest documented cost/quality trade for small students.
4. **GRPO with verifiable rewards.** Compare against SFT on passing samples. Use a task outcome
   from a training fixture, such as a tool call returning the required fact, a patch passing
   tests in isolation or the correct answer to a training math problem.
   Keep a KL anchor or mix SFT data to limit the IFEval-style regressions.
5. **Preference stage, on-policy**: DPO/ORPO with rejected = the model's own failed samples (step 4 gives them
   for free), chosen = the real reply / a passing sample. Plus **FTPO** on any repetition loops.
6. Then Terminal-Bench on the Air (Docker via colima) for the agentic number.

### Track A: our 16.9M model (cheap experiments, mostly to learn)
1. **Agentic SFT.** With `prepare.py --tools`, `sft.py --target assistant` already grades tool calls
   inside assistant turns and keeps tool results as context. Check the mask on an example and
   measure both `agent_evals.py` scores and generated task success.
2. **Antidoom / FTPO.** Use `diagnose.py` to identify loop patterns. Reproduce them on training
   prompts and pair the token that starts a loop with a verified continuation of the same prefix.
   Measure repetition with `bpc_eval.py --gen` (rep4, loops) and check that code remains correct.
3. **Sequence-level KD**: Qwen3.5-2B rewrites the heading-only `<|ultra|>` thinking into real reasoning; SFT on it.
4. RL at 17M: only on narrow, verifiable formats (tool-name, commit→diff choice); expect little: the 0.8B study and
   nanochat both run RL on models 30-100× larger.

## Evaluate every stage the same way
Fixed protocol (as the 0.8B study): same prompts, greedy, chat template, thinking off; report noise (re-run the eval).
For us: `evals/run_sota.sh` + held-out personal sessions + `agent_evals.py` + `diagnose.py` (loops, oracle).
