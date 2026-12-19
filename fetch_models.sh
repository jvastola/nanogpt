#!/usr/bin/env bash
# Download every Hugging Face repo listed in models.txt (or the file given) into the HF cache.
# Resumable: finished repos are skipped quickly. Skips duplicate formats (ONNX, CoreML, TF/Flax, GGUF, and
# pytorch_model*.bin when the repo also has .safetensors).
#   ./fetch_models.sh [models.txt]          # here;  ./remote.sh models  runs it on the remote Mac
set -uo pipefail
cd "$(dirname "$0")"
LIST="${1:-models.txt}"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
"$UV" sync -q
EXCLUDE=()  # `hf download` takes one pattern per --exclude
for p in "*.onnx" "onnx/*" "*.msgpack" "*.h5" "*.tflite" "*.ot" "coreml/*" "*.mlpackage/*" "openvino/*" "*.gguf"; do
  EXCLUDE+=(--exclude "$p")
done
ok=0; failed=()
while read -r m; do
  case "$m" in ""|\#*) continue ;; esac
  echo "== $m $(date +%H:%M)"
  # PyTorch .bin weights are the same tensors as .safetensors: skip them when the repo has both (the Air had
  # 8+ GB of these, see REMOTE_MAC.md). Offline/listing failure -> no extra exclude, same as before.
  EXTRA=()
  if "$UV" run python -c 'import sys; from huggingface_hub import list_repo_files as l
sys.exit(0 if any(f.endswith(".safetensors") for f in l(sys.argv[1])) else 1)' "$m" 2>/dev/null; then
    EXTRA=(--exclude "pytorch_model*.bin")
  fi
  if "$UV" run hf download "$m" --quiet "${EXCLUDE[@]}" ${EXTRA[@]+"${EXTRA[@]}"} >/dev/null; then ok=$((ok + 1)); else failed+=("$m"); echo "   !! failed"; fi
done < <(sed 's/[[:space:]]*#.*//' "$LIST")
echo; echo "downloaded/verified $ok repos; failed: ${failed[*]:-none}"
du -sh ~/.cache/huggingface/hub
