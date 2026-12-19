# Where to look in ~/corpora/reference (on both Macs)

| repo | read this for | files |
|---|---|---|
| **nanochat** | the reference small-model recipe (Karpathy, kept current) | `nanochat/gpt.py` (QK-norm, ReLU², value embeds, resid/x0 lambdas, smear gate, softcap 15), `nanochat/optim.py` (Muon + Polar Express, fused AdamW), `scripts/base_train.py` (WSD warmdown 0.65, Muon momentum schedule) |
| **autoresearch** | the loop we copy | `program.md` (agent protocol), `train.py` (the one file the agent edits) |
| **autoresearch-mlx** | the loop on Macs + noise control | `rigor.py` (multi-seed bootstrap keep/discard), `results.tsv` (what won on Apple Silicon), `train.py` (MLX model + optimizer) |
| **Tiny-Lab** | a Mac research control plane with a hypothesis queue | `bin/surface`, `research/` (queue, ledger, levers), `bin/research-trigger.sh` |
| **modded-nanogpt** | ranked list of what speeds up training (92 records) | `README.md` record table; `records/` per-record code and logs; Track 3 = optimizers (hyperball PRs #272, #410-412) |
| **parameter-golf** | tricks for tiny, quantized models (16 MB) + a Mac MLX starter | `README.md` leaderboard; `records/track_10min_16mb/*/README.md`; `train_gpt_mlx.py` (MLX trainer); `train_gpt.py` |
| **slowrun** | data-limited regime (our personal-data situation) | `README.md` record tables; `train.py`, `tiny/train.py` per record commit; PRs #102-105 (checkpoint soups, Oct 2026) |
| **picochat**, **nanochat-mlx** | MLX training patterns | model + optimizer in MLX |
| **mylm** | personalization by LoRA "sleep" on chat history (Qwen3.5-4B) | `mylm/sleep.py`, `mylm/chat.py` |
| **Muon**, **Moonlight** | Muon reference implementations | `muon.py`; Moonlight paper |
| **rho**, **regmix**, **olmix** | token selection; data-mixture regression | `rho/`, `regmix/` |
| **smollm**, **OLMo-core**, **nanotron** | data mixtures, annealing, long schedules | configs, recipes |
| **Soft-MTP** | MTP done right (KL gradient recovery) | training code |
| **agentpile** | public agent-trajectory datasets in one format | loaders |
| **openpi**, **lerobot**, **oat**, **vector-quantize-pytorch** | action/motion tokenization (FAST, OAT, FSQ/RVQ) | `openpi` FAST tokenizer; `oat/`; `vector_quantize_pytorch/finite_scalar_quantization.py` |
| **AvatarPoser**, **AGRoL**, **MotionGPT** | head+hands → body; motion as tokens | model code |
| **SWE-smith**, **terminal-bench** | agent training data / terminal benchmark (Qwen LoRA track) | docs |
| **mlx-lm** | LoRA / fine-tuning / evaluation on Apple Silicon | `mlx_lm/lora.py`, `mlx_lm/evaluate.py` |

Papers: `papers/` (30 PDFs, IDs checked against arXiv). Overviews: `RESEARCH.md`, `PRIOR_ART.md`.
