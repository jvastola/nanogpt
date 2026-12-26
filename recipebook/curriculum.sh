#!/bin/sh
# Run from the repository root. Existing models, data and private outputs stay local.
set -eu

PY=${PY:-.venv/bin/python}
DATA=${DATA:-data-refresh-20261225/ready/data}
EXCLUDE=${EXCLUDE:-../agent-lab/nanogpt-chat/data-v3}
INIT=${INIT:-out-capability/practice48/last.pt}
DEVICE=${DEVICE:-mps}
RUN=${RUN:-out-curriculum-repeat}

test -f "$INIT" && test -f "$DATA/tokenizer.json" && test -f "$EXCLUDE/tokenizer.json" || {
    echo "Check INIT, DATA and EXCLUDE before starting" >&2
    exit 1
}
mkdir "$RUN"
export OMP_NUM_THREADS=2

run_trial() {
    trial="$1"
    mode="$2"
    seed="$3"
    shift 3
    "$PY" -u sft.py --init "$INIT" --data "$DATA" --target mixed --practice \
        --mix answer=57,replay=20,action=17,recovery=6 \
        --eval-mix answer=40,replay=20,action=25,recovery=15 --max-replay-regression 0 \
        --examples 1536 --data-seed 7331 --batch-size 64 --max-iters 128 \
        --eval-iters 1 --eval-every 32 --graded-tokens 16384 --labels-per-step 128 \
        --masked-head --warmup 6 --lr 8e-5 --min-lr 1e-5 --dropout 0.04 --keep-last \
        --device "$DEVICE" --seed "$seed" --curriculum "$mode" --out "$RUN/$trial" "$@"
}

"$PY" audit_curriculum.py --checkpoint "$INIT" --repeats 3 > "$RUN/audit.json"
run_trial uniform-1337 uniform 1337
run_trial adaptive-1337 adaptive 1337
run_trial adaptive-1338 adaptive 1338
run_trial uniform-1338 uniform 1338
run_trial bucket-1337 uniform 1337 --bucket-updates

"$PY" -u compare_candidates.py --data "$DATA" --exclude-train "$EXCLUDE" \
    --answers-only --windows 2048 --count 48 --transfer-seed 8417 --transfer-count 96 \
    --frontier --save "$RUN/results.json" "$INIT" "$RUN"/*/last.pt
