#!/usr/bin/env bash
# A minimal sequential job queue for the training Mac: one GPU job at a time, in order, logged.
#
#   ./jobq.sh add "uv run python bench_frameworks.py"   # append a job (any shell command, run from this folder)
#   ./jobq.sh list                                       # pending / running / done
#   ./jobq.sh run                                        # worker loop (start once, detached: ./remote.sh queue-start)
#
# The worker waits while train.py (train.pid) or ablate.py (ablate.pid) runs, then takes the oldest job in
# queue/pending, runs it with caffeinate, logs to queue/logs/<id>.log, and moves it to queue/done (or failed).
set -uo pipefail
cd "$(dirname "$0")"
Q=queue
mkdir -p "$Q/pending" "$Q/running" "$Q/done" "$Q/failed" "$Q/logs"
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

busy() {  # another training job that must not share the GPU
  for f in train.pid ablate.pid; do
    [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && return 0
  done
  return 1
}

case "${1:-list}" in
  add)
    shift
    n=$(( $(find "$Q" -name '*.job' | wc -l) + 1 ))  # sequence number keeps jobs added in the same second in order
    id="$(date +%Y%m%d-%H%M%S)-$(printf %04d "$n")"
    printf '%s\n' "$*" > "$Q/pending/$id.job"
    echo "queued $id: $*" ;;
  list)
    for s in running pending done failed; do
      echo "== $s"
      for f in $(ls "$Q/$s" 2>/dev/null | sort); do echo "  ${f%.job}: $(head -c 140 "$Q/$s/$f")"; done
    done ;;
  run)
    echo $$ > jobq.pid
    echo "jobq worker $$ started $(date +%H:%M)"
    while true; do
      job="$(ls "$Q/pending" 2>/dev/null | sort | head -1)"
      if [ -z "$job" ] || busy; then sleep 30; continue; fi
      id="${job%.job}"
      mv "$Q/pending/$job" "$Q/running/$job"
      echo "$(date +%H:%M) start $id: $(cat "$Q/running/$job")"
      if caffeinate -is bash -c "$(cat "$Q/running/$job")" > "$Q/logs/$id.log" 2>&1; then
        mv "$Q/running/$job" "$Q/done/$job"; echo "$(date +%H:%M) done  $id"
      else
        mv "$Q/running/$job" "$Q/failed/$job"; echo "$(date +%H:%M) FAILED $id (see $Q/logs/$id.log)"
      fi
    done ;;
  *) echo "usage: $0 add <cmd> | list | run"; exit 1 ;;
esac
