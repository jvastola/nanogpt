#!/usr/bin/env bash
# Standard LLM benchmarks for small open models with MLX (lm-evaluation-harness via mlx_lm.evaluate).
#
#   evals/run_sota.sh                        # default models x default tasks -> evals/results/
#   MODELS="mlx-community/Qwen3.5-0.8B-bf16" LIMIT_SCALE=0.1 evals/run_sota.sh    # quick smoke test
#   TASKS_ONLY="ifeval gsm8k" MODELS=posttrain/fused/x evals/run_sota.sh            # a subset of tasks
#   ./remote.sh evals                        # same thing on the remote Mac, detached (evals.log)
#
# Tasks (lm-eval names). Multiple-choice tasks are scored by log-likelihood without a chat template (the
# standard setup); generative tasks use the chat template with thinking off, so answers stay short.
#   arc_challenge, hellaswag     reasoning / commonsense, multiple choice
#   mmlu_pro                     knowledge + reasoning, 14 subjects, CoT answer
#   gsm8k                        grade-school math, generated answer
#   ifeval                       instruction following (format constraints)
#   humaneval_instruct, mbpp_instruct  Python code (chat-model variants), generated and EXECUTED by the harness: runs model-written code
#                                on this machine (no sandbox). Small models write simple functions; still,
#                                only run these on a machine you're fine doing that on. SKIP_CODE=1 skips them.
# Limits keep a full pass to a few hours on an M1; LIMIT_SCALE multiplies them. Docker-based agent
# benchmarks (Terminal-Bench, SWE-bench) are not here: they need Docker installed on the machine.
set -uo pipefail
cd "$(dirname "$0")/.."
MODELS="${MODELS:-mlx-community/Qwen3.5-0.8B-bf16 mlx-community/Qwen3.5-2B-bf16}"
SCALE="${LIMIT_SCALE:-1}"
OUT="${EVAL_OUT:-evals/results}"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
lim() { python3 -c "print(max(1, int($1 * $SCALE)))"; }

# task  limit  mode(mc|gen|code)
TASKS="
arc_challenge 500 mc
hellaswag     500 mc
mmlu_pro      20  gen
gsm8k         250 gen
ifeval        200 gen
humaneval_instruct 164 code
mbpp_instruct 200 code
"
export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false
# the code tasks score with the `evaluate` library's code_eval metric: fetch it once (cached in ~/.cache/huggingface/modules)
"${UV:-uv}" run --group evals python -c "import evaluate; evaluate.load(\"code_eval\")" >/dev/null 2>&1 || true
for model in $MODELS; do
  name="$(basename "$model")"
  echo "$TASKS" | while read -r task limit mode; do
    [ -n "$task" ] || continue
    if [ -n "${TASKS_ONLY:-}" ] && [[ ! " $TASKS_ONLY " =~ " $task " ]]; then continue; fi
    [ "$mode" = code ] && [ "${SKIP_CODE:-0}" = 1 ] && continue
    dir="$OUT/$name/$task"
    if ls "$dir"/eval_* >/dev/null 2>&1; then echo "== $name $task: done already"; continue; fi
    mkdir -p "$dir"
    echo "== $name $task (limit $(lim $limit), $mode) $(date +%H:%M)"
    args=(--model "$model" --tasks "$task" --limit "$(lim $limit)" --output-dir "$dir" --seed 0)
    case $mode in
      mc)   args+=(--no-apply-chat-template) ;;
      gen)  args+=(--apply-chat-template --chat-template-args '{"enable_thinking":false}' --max-tokens 768) ;;
      code) args+=(--apply-chat-template --chat-template-args '{"enable_thinking":false}' --max-tokens 768 --confirm-run-unsafe-code) ;;
    esac
    "$UV" run --group evals python evals/mlx_eval.py "${args[@]}" > "$dir/log.txt" 2>&1 || echo "   !! failed, see $dir/log.txt"
    tail -n 3 "$dir/log.txt" | sed 's/^/   /'
  done
done
"$UV" run --group evals python evals/summarize.py "$OUT"
