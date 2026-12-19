#!/usr/bin/env bash
# LoRA-SFT Qwen3.5-0.8B on one data variant (posttrain/data/<variant>), fuse, and benchmark it.
#   posttrain/run_sft.sh mix            # personal | if | mix | replay
# Evaluates instruction following (IFEval) and GSM8K with the same limits as evals/run_sota.sh, so results line up
# with the untouched model's numbers; plus the validation loss on held-out sessions/IF data (in the training log).
set -euo pipefail
cd "$(dirname "$0")/.."
V="${1:?variant: personal | if | mix | replay}"
[[ "$V" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid variant" >&2; exit 2; }
MODEL="${SFT_MODEL:-mlx-community/Qwen3.5-0.8B-bf16}"
ITERS="${SFT_ITERS:-160}"  # mlx-lm-lora counts microbatches, one example per microbatch
ACCUM="${SFT_GRAD_ACCUM:-8}"
if ! [[ "$ITERS" =~ ^[1-9][0-9]*$ && "$ACCUM" =~ ^[1-9][0-9]*$ ]] || (( ITERS % ACCUM )); then
  echo "SFT_ITERS must be a positive multiple of SFT_GRAD_ACCUM" >&2
  exit 2
fi
# Every invocation gets a fresh basename because the evaluation cache keys on it.
NAME="sft-$V-$(date -u +%Y%m%dT%H%M%SZ)-$$"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
echo "== SFT $NAME: $MODEL on posttrain/data/$V, $ITERS microbatches, $((ITERS / ACCUM)) optimizer updates"
"$UV" run python posttrain/check_sft.py "posttrain/data/$V" --model "$MODEL" --max-tokens 2048
# Keep MLX memory limits local to this process.
CAPPED=("$UV" run python posttrain/mlx_capped.py)
"${CAPPED[@]}" mlx_lm_lora.train --model "$MODEL" --train --train-mode sft --train-type lora --data "posttrain/data/$V" \
  --mask-prompt --iters "$ITERS" --batch-size 1 --gradient-accumulation-steps "$ACCUM" --max-seq-length 2048 \
  --learning-rate 1e-4 --num-layers 16 --grad-checkpoint --steps-per-eval 100 --val-batches 25 --seed 0 \
  --adapter-path "posttrain/adapters/$NAME"
"${CAPPED[@]}" mlx_lm.fuse --model "$MODEL" --adapter-path "posttrain/adapters/$NAME" --save-path "posttrain/fused/$NAME"
# full IFEval (541 prompts; at 200 the sampling error is ~3.5 points) and 677 GSM8K, in their own results folder
TASKS_ONLY="ifeval gsm8k" LIMIT_SCALE=2.71 EVAL_OUT=evals/results/sft MODELS="posttrain/fused/$NAME" evals/run_sota.sh
