#!/bin/sh
# Run from the repository root. Neither mode starts a training job on the dataset.
set -eu
umask 077
PY=${PY:-.venv/bin/python}
DATA=${DATA:-data-refresh-20261225/ready/data}
mix=chat=.40,code=.10,history=.12,godot=.08,rust=.08,lean=.08,docs=.09,c=.05

usage() {
    echo "Usage: sh recipebook/ultra.sh [plan|calibrate] [small|medium|studio|studio-wide]" >&2
    exit 2
}

[ "$#" -le 2 ] || usage
mode=${1:-plan}
lane=${2:-medium}
case "$lane" in
    small)       preset=small;  rows=32; batches=8,16,32 ;;
    medium)      preset=medium; rows=16; batches=4,8,16 ;;
    studio)      preset=studio; rows=8;  batches=2,4,8 ;;
    studio-wide) preset=studio; rows=16; batches=4,8,16 ;;
    *) usage ;;
esac
case "$mode" in
    plan) set -- --plan ;;
    calibrate)
        run=$(mktemp -d "./out-ultra-$lane.XXXXXX")
        echo "Calibration directory $run"
        set -- --report "$run/timing.json" --out "$run/pilot" ;;
    *) usage ;;
esac
exec "$PY" studio.py --pilot --data "$DATA" --mix "$mix" --preset "$preset" \
    --device mps --memory-gib 80 --rows "$rows" --batches "$batches" \
    --muon-batches 1,4 --iters 12 --warmup 3 --repeat 3 "$@"
