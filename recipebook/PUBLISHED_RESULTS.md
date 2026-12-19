# Results we can pull instead of running (checked 2026-12-01)

## Model benchmarks (official model cards)
Non-thinking mode is the setting our evals use (`enable_thinking=false`); the 0.8B post-training study re-measured
IFEval 52.3 against the card's 52.1, so these line up with our protocol.

| model | mode | IFEval | IFBench | MMLU-Pro | MMLU-Redux | BFCL-V4 (tool calling) |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | non-thinking | 52.1 | — | 29.7 | 48.5 | — |
| Qwen3.5-0.8B | thinking | 44.0 | 21.0 | 42.3 | 59.5 | 25.3 |
| Qwen3.5-2B | non-thinking | 61.2 | — | 55.3 | 69.2 | — |
| Qwen3.5-2B | thinking | 78.6 | 41.3 | 66.5 | 79.6 | 43.6 |
| Qwen3.5-4B | thinking | 89.8 | 59.2 | 79.1 | 88.8 | 50.3 |
| Qwen3.5-9B | thinking | 91.5 | 64.5 | 82.5 | 91.1 | 66.1 |
| SmolLM3-3B | (card, reasoning off) | 76.7 | — | — | — | 92.3 (BFCL v3) |

Sources: huggingface.co/Qwen/Qwen3.5-{0.8B,2B,4B,9B} and HuggingFaceTB/SmolLM3-3B model cards.
So the 5-model benchmark job was cancelled (`queue/cancelled/`): it would have spent most of a day re-measuring these.
We still run Qwen3.5-0.8B ourselves (job `...0002`), because the fine-tunes must be compared on the identical setup.

## Post-training on Qwen3.5-0.8B (maxencedbe/small-llm-post-training, 3 seeds for GRPO)
Base → +SFT (100k Smol-SmolTalk): IFEval prompt-strict 30.7 → 45.7; GSM8K strict 16.9 → 48.7.
+DPO (UltraFeedback): benchmarks ±2, answers 60% longer. +GRPO (GSM8K, correctness reward): GSM8K 50.1 → 62.7;
format-only reward: 43.4 (worse). Official post-trained 0.8B: IFEval 52.3 (theirs measured).
→ what our runs add on top: SFT on *your* sessions, and whether IF data protects IFEval while personalizing.

## Small-model training tricks (published deltas; different data/scale, so direction not size)
| technique | published effect | source | ours (tiny, 1 seed) |
|---|---|---|---|
| LeakyReLU(0.5)² | −0.0021 bpb | parameter-golf record 1.1194 | −0.039 (but plain ReLU² was better: −0.057) |
| EMA (0.997) | −0.0006 bpb | parameter-golf 11L EMA record | +0.022 at 0.995 over 1200 steps (lags) |
| longer warmdown | −0.0002 bpb | parameter-golf | WSD −0.039 |
| MLP 3x (+ seq/batch changes) | −0.029 bpb | parameter-golf | within noise at 7% fewer params |
| halve batch | 2.667 → 2.589 val_bpb (kept) | autoresearch-mlx (Mac) | queued (batch 4) |
| matrix LR 0.04 | → 2.534 (kept) | autoresearch-mlx (Mac) | Muon at 0.04: −0.269 |
| depth 8 → 4 (fixed 5 min) | → 1.808 (kept) | autoresearch-mlx (Mac) | our tiny preset is already 4 layers |
| lower weight decay 0.1 | discarded (worse) | autoresearch-mlx | wd 0 / 1.0 queued |
| logit cap | removed in M4 Max winners | autoresearch-mlx README | softcap 15: +0.015 (worse): agrees |
| multi-token prediction | hurts small (one-pass); helped slowrun (data-limited, 2.7B) | Gloeckle 2024; slowrun #16 | ±0.005: neutral |

Cheap to run ourselves (7 min each, our data), so the ablations stay; these columns tell us where to expect agreement.
