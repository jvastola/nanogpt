#!/usr/bin/env bash
# Train on a second Mac over SSH (e.g. an idle MacBook Air on a Thunderbolt Bridge cable).
#
#   export NANOGPT_REMOTE=user@other-mac.local
#   ./remote.sh setup            # install uv + deps on the remote, check MPS
#   ./remote.sh train --preset small --mix chat=0.7,code=0.3   # push code+data, start training detached
#   ./remote.sh train --preset small --resume   # also pushes local out/ckpt.pt and continues from it
#   ./remote.sh status           # last log lines, thermal state
#   ./remote.sh dashboard        # live loss charts in your browser (tunnelled; Ctrl-C closes the tunnel)
#   ./remote.sh logs             # follow the log (Ctrl-C stops following, not training)
#   ./remote.sh pull [OUTDIR]    # fetch checkpoints into ./OUTDIR-remote (default out -> out-remote)
#   NANOGPT_DATA=data-v3 ./remote.sh train --data data-v3 --out out-v3 ...   # a second dataset/run side by side
#   ./remote.sh sft --init out/ckpt.pt --target ultra   # fine-tune one voice (ultra|assistant|user)
#   ./remote.sh pull-sft ultra   # fetch out-sft-ultra/
#   ./remote.sh sync-corpora ~/corpora/rust ...   # copy public repos to the remote's ~/corpora
#   ./remote.sh prep --no-chat --code rust=../corpora/rust --collect-only shards-air   # collect there
#   ./remote.sh sync-hf [MODEL...]   # HF models + datasets downloaded here -> remote cache (over the cable)
#   ./remote.sh setup-evals; ./remote.sh evals [MODELS=...]   # benchmarks there, offline, after training
#   ./remote.sh queue add "<cmd>" | list | start   # sequential GPU job queue on the remote (jobq.sh)
#   ./remote.sh ablate [--shard 1/2]   # autoresearch-style ablations (experiments.toml) after training
#   ./remote.sh models           # download everything in models.txt on the remote
#   ./remote.sh devsetup         # Homebrew tools, Rust toolchains, Lean, Docker (colima) like this Mac
#   ./remote.sh proxy            # lend this Mac's internet to the remote while it runs
#   ./remote.sh sync-chat        # your conversation sources -> remote ~/chat-sources (to prep chat there too)
#   ./remote.sh prep-status; ./remote.sh pull-dir shards-air   # then prepare.py --add-docs shards-air here
#   ./remote.sh stop
#
# Data prep stays on this machine (it has your conversation sources). Only data/ and the code are copied,
# over SSH. Nothing is pushed anywhere else.
set -euo pipefail

REMOTE="${NANOGPT_REMOTE:?set NANOGPT_REMOTE=user@host (see top of remote.sh)}"
RDIR="${NANOGPT_REMOTE_DIR:-nanogpt-chat}"      # relative to the remote home directory
DATA="${NANOGPT_DATA:-data}"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

SSH_OPTS="-o ConnectTimeout=10 -o ServerAliveInterval=30 -o IdentitiesOnly=yes ${NANOGPT_SSH_OPTS:-}"
SSH=(ssh $SSH_OPTS "$REMOTE")
export RSYNC_RSH="ssh $SSH_OPTS"
# non-interactive ssh doesn't load the user's shell profile, so locate uv explicitly
UV='$(command -v uv || echo $HOME/.local/bin/uv)'

push_code() {
  rsync -az --delete --exclude .venv --exclude data --exclude 'data-*' --exclude 'out*' --exclude '*.log' \
    --exclude __pycache__ --exclude .pytest_cache --exclude '*.pid' \
    --exclude 'ablations*/' --exclude 'evals/results*' --exclude posttrain/data --exclude posttrain/adapters --exclude posttrain/fused --exclude 'posttrain/failed-*' --exclude agent_ab.log --exclude smoke_models.log --exclude queue --exclude bench --exclude 'shards-*' --exclude labels --exclude '*_report.html' \
    ./ "$REMOTE:$RDIR/"  # results that only exist on the remote must survive --delete
}

push_data() {
  [ -f "$DATA/meta.json" ] || { echo "no $DATA/meta.json; run prepare.py first" >&2; exit 1; }
  # same folder name on the remote, so data/ (v1) and data-v3/ can live side by side: train with --data data-v3
  rsync -az --progress --delete "$DATA/" "$REMOTE:$RDIR/$(basename "$DATA")/"
}

running() { "${SSH[@]}" "cd $RDIR 2>/dev/null && [ -f train.pid ] && kill -0 \$(cat train.pid) 2>/dev/null"; }

cmd="${1:-help}"; shift || true
case "$cmd" in
  setup)
    # If the remote has no internet, borrow this Mac's for the duration of setup: a reverse SOCKS tunnel over
    # the same SSH connection (closes when the command ends).
    SETUP=("${SSH[@]}")
    PROXY=""
    if ! "${SSH[@]}" 'curl -s -o /dev/null -m 8 https://pypi.org/simple/'; then
      echo "remote has no internet; tunnelling downloads through this Mac"
      SETUP=(ssh $SSH_OPTS -o ExitOnForwardFailure=yes -R 18080 "$REMOTE")
      PROXY='export ALL_PROXY=socks5h://127.0.0.1:18080 HTTPS_PROXY=socks5h://127.0.0.1:18080 HTTP_PROXY=socks5h://127.0.0.1:18080;'
    fi
    push_code
    "${SETUP[@]}" "$PROXY set -e
      if ! command -v uv >/dev/null && [ ! -x \$HOME/.local/bin/uv ]; then
        curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
      fi
      cd $RDIR && $UV sync
      $UV run python -c 'import torch; print(\"torch\", torch.__version__, \"mps\", torch.backends.mps.is_available())'"
    "${SSH[@]}" 'sysctl -n machdep.cpu.brand_string hw.memsize | paste -sd" " -; pmset -g batt | tail -1'
    ;;
  push)
    push_code; push_data ;;
  train)
    if running; then echo "already training on $REMOTE (./remote.sh status | stop)"; exit 1; fi
    push_code; push_data
    if [[ " $* " == *" --resume "* ]]; then
      # continue a run started on this machine, but never overwrite a checkpoint the remote already has
      if "${SSH[@]}" "[ -f $RDIR/out/ckpt.pt ]"; then
        echo "resuming from the remote's own out/ckpt.pt"
      elif [ -f out/ckpt.pt ]; then
        rsync -az --progress out/ "$REMOTE:$RDIR/out/"
      fi
    fi
    # caffeinate -i keeps the Mac awake (no idle sleep) for as long as training runs; -s also on AC power
    args=$(printf '%q ' "$@")
    "${SSH[@]}" "cd $RDIR && { [ -f train.log ] && mv train.log train.\$(date +%Y%m%d-%H%M%S).log || true; } && nohup caffeinate -is $UV run python -u train.py $args > train.log 2>&1 < /dev/null & echo \$! > train.pid"
    sleep 5
    "${SSH[@]}" "tail -n 5 $RDIR/train.log"
    echo "started on $REMOTE; ./remote.sh logs to follow"
    ;;
  sft)
    # supervised fine-tuning on the remote, from a checkpoint already there (default out/ckpt.pt)
    if running; then echo "already training on $REMOTE (./remote.sh status | stop)"; exit 1; fi
    push_code; push_data
    args=$(printf '%q ' "$@")
    "${SSH[@]}" "cd $RDIR && { [ -f train.log ] && mv train.log train.\$(date +%Y%m%d-%H%M%S).log || true; } && nohup caffeinate -is $UV run python -u sft.py $args > train.log 2>&1 < /dev/null & echo \$! > train.pid"
    sleep 8
    "${SSH[@]}" "tail -n 6 $RDIR/train.log"
    echo "started SFT on $REMOTE; ./remote.sh logs | dashboard to follow, ./remote.sh pull-sft <target> to fetch"
    ;;
  pull-sft)
    T="${1:-ultra}"
    rsync -az --progress "$REMOTE:$RDIR/out-sft-$T/" "./out-sft-$T/"
    echo "pulled to out-sft-$T/ — try: uv run python chat.py --out out-sft-$T --role $T" ;;
  status)
    if running; then echo "running"; else echo "not running"; fi
    "${SSH[@]}" "grep '^\[eval\]' $RDIR/train.log | tail -n 3; tail -n 1 $RDIR/train.log; pmset -g therm | grep -i level || true"
    ;;
  logs)
    "${SSH[@]}" "tail -n 20 -f $RDIR/train.log" ;;
  sync-corpora)
    # ./remote.sh sync-corpora ~/corpora/rust ~/projects/godot ...: copy repos (with .git, for --history) to the
    # remote's ~/corpora/<name>. Public code only: your conversations never leave this Mac this way.
    for d in "$@"; do echo "== $(basename "$d")"; rsync -a --delete "${d%/}" "$REMOTE:corpora/"; done ;;
  devsetup)
    # make the remote a dev machine like this one (Homebrew packages, Rust, Lean, Docker via colima); log: devsetup.log
    push_code
    "${SSH[@]}" "cd $RDIR && nohup ./devsetup.sh > devsetup.log 2>&1 < /dev/null & echo started devsetup on $REMOTE, log devsetup.log" ;;
  models)
    # download everything in models.txt on the remote (resumable; skips duplicate formats). log: models.log
    push_code
    "${SSH[@]}" "cd $RDIR && nohup ./fetch_models.sh > models.log 2>&1 < /dev/null & echo started model downloads on $REMOTE, log models.log" ;;
  queue)
    # ./remote.sh queue add "<cmd>" | list | start   (the sequential job queue, jobq.sh, on the remote)
    push_code
    sub="${1:-list}"; shift || true
    if [ "$sub" = start ]; then
      "${SSH[@]}" "cd $RDIR && { [ -f jobq.pid ] && kill -0 \$(cat jobq.pid) 2>/dev/null && echo 'worker already running'; } || { nohup ./jobq.sh run > jobq.log 2>&1 < /dev/null & echo started jobq worker; }"
    else
      args=$(printf '%q ' "$@")
      "${SSH[@]}" "cd $RDIR && ./jobq.sh $sub $args"
    fi ;;
  ablate)
    # ./remote.sh ablate [--shard 1/2] [--only a,b]: run ablate.py on the remote after any training run ends;
    # log ablate.log. Pull results with: ./remote.sh pull-dir ablations
    push_code
    args=$(printf '%q ' "$@")
    "${SSH[@]}" "cd $RDIR && nohup caffeinate -is sh -c 'while [ -f train.pid ] && kill -0 \$(cat train.pid) 2>/dev/null; do sleep 60; done; $UV run python -u ablate.py run $args' > ablate.log 2>&1 < /dev/null & echo \$! > ablate.pid; echo queued ablations on $REMOTE, log ablate.log" ;;
  sync-hf)
    # Download on this Mac, copy over the cable: the remote's own internet is slow/unreliable.
    # ./remote.sh sync-hf [REPO_ID ...]: copies those models (default: all cached) + all cached datasets.
    "${SSH[@]}" "mkdir -p .cache/huggingface/hub .cache/huggingface/datasets"
    if [ $# -gt 0 ]; then
      for m in "$@"; do d="$HOME/.cache/huggingface/hub/models--${m//\//--}"
        [ -d "$d" ] && rsync -a "$d" "$REMOTE:.cache/huggingface/hub/" || echo "not cached here: $m"; done
    else
      rsync -a ~/.cache/huggingface/hub/ "$REMOTE:.cache/huggingface/hub/"
    fi
    [ -d ~/.cache/huggingface/datasets ] && rsync -a ~/.cache/huggingface/datasets/ "$REMOTE:.cache/huggingface/datasets/"
    [ -d ~/.cache/huggingface/modules ] && rsync -a ~/.cache/huggingface/modules/ "$REMOTE:.cache/huggingface/modules/"  # evaluate metrics (code_eval)
    "${SSH[@]}" "du -sh .cache/huggingface/hub .cache/huggingface/datasets" ;;
  proxy)
    # Lend this Mac's internet to the remote while this runs (Ctrl-C ends it): a reverse SOCKS proxy on the
    # remote's 127.0.0.1:18080 over the SSH link. On the remote: export ALL_PROXY=socks5h://127.0.0.1:18080
    # (uv, curl, git and pip honour it). For a full "hotspot" use macOS Internet Sharing to Thunderbolt Bridge.
    echo "remote can use: ALL_PROXY=socks5h://127.0.0.1:18080 HTTPS_PROXY=socks5h://127.0.0.1:18080"
    exec ssh $SSH_OPTS -N -o ExitOnForwardFailure=yes -R 18080 "$REMOTE" ;;
  evals)
    # run evals/run_sota.sh on the remote, detached and offline (models + datasets come from sync-hf);
    # waits for a running training job to finish first so they don't share the GPU.
    push_code
    env_args=$(printf '%q ' "$@")
    "${SSH[@]}" "cd $RDIR && $UV sync -q 2>/dev/null || echo 'uv sync failed: run ./remote.sh setup-evals'; nohup caffeinate -is sh -c 'while { [ -f train.pid ] && kill -0 \$(cat train.pid); } 2>/dev/null || { [ -f ablate.pid ] && kill -0 \$(cat ablate.pid); } 2>/dev/null; do sleep 60; done; env HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $env_args evals/run_sota.sh' > evals.log 2>&1 < /dev/null & echo \$! > evals.pid"
    echo "queued on $REMOTE (starts when training ends); progress: ssh, tail nanogpt-chat/evals.log; results: ./remote.sh pull-dir evals/results" ;;
  setup-evals)
    # install the evals dependency group on the remote through this Mac's internet (reverse SOCKS tunnel)
    push_code
    ssh $SSH_OPTS -o ExitOnForwardFailure=yes -R 18080 "$REMOTE" "cd $RDIR && export ALL_PROXY=socks5h://127.0.0.1:18080 HTTPS_PROXY=socks5h://127.0.0.1:18080 HTTP_PROXY=socks5h://127.0.0.1:18080 && $UV sync && $UV run --group evals python -c 'import mlx_lm, lm_eval; print(\"mlx-lm\", mlx_lm.__version__, \"lm-eval\", lm_eval.__version__)'" ;;
  sync-chat)
    # copy your conversation sources to the remote's ~/chat-sources/ so prep can run there:
    #   --claude-code ../chat-sources/claude-projects --codex ../chat-sources/codex-sessions
    #   --opencode ../chat-sources/opencode.db --antigravity ../chat-sources/antigravity
    #   --claude-jsonl "../chat-sources/session-exports/**/*.jsonl"
    #   + older transcripts from backups (~/llm-chat-archive; --claude-code/--codex repeat):
    #   --claude-code ../chat-sources/archive/dotfiles-2026-08/claude-projects
    #   --codex ../chat-sources/archive/dotfiles-2026-08/codex-sessions
    # These are your private conversations: only run this toward your own machine.
    "${SSH[@]}" "mkdir -p chat-sources/session-exports"
    rsync -a --delete ~/.claude/projects/ "$REMOTE:chat-sources/claude-projects/"
    rsync -a --delete ~/.codex/sessions/ "$REMOTE:chat-sources/codex-sessions/"
    [ -d ~/.gemini/antigravity ] && rsync -a --delete ~/.gemini/antigravity/ "$REMOTE:chat-sources/antigravity/"
    if [ -f ~/.local/share/opencode/opencode.db ]; then  # a consistent copy even while OpenCode is open
      tmp="$(mktemp -d)/opencode.db"; sqlite3 ~/.local/share/opencode/opencode.db ".backup '$tmp'"
      rsync -a "$tmp" "$REMOTE:chat-sources/opencode.db"; rm -f "$tmp"
    fi
    [ -d ~/llm-chat-archive ] && rsync -a --delete ~/llm-chat-archive/ "$REMOTE:chat-sources/archive/"
    for d in ~/Downloads/session-export-*; do [ -d "$d" ] && rsync -a "$d" "$REMOTE:chat-sources/session-exports/"; done
    "${SSH[@]}" "du -sh chat-sources" ;;
  prep)
    # ./remote.sh prep --no-chat --code rust=../corpora/rust ... --collect-only shards-air
    # runs prepare.py on the remote, detached, logging to prep.log (paths relative to the remote nanogpt-chat/)
    push_code
    args=$(printf '%q ' "$@")
    "${SSH[@]}" "cd $RDIR && nohup caffeinate -is $UV run python -u prepare.py $args > prep.log 2>&1 < /dev/null & echo \$! > prep.pid"
    sleep 3; "${SSH[@]}" "tail -n 3 $RDIR/prep.log"; echo "started; ./remote.sh prep-status" ;;
  prep-status)
    "${SSH[@]}" "cd $RDIR && { [ -f prep.pid ] && kill -0 \$(cat prep.pid) 2>/dev/null && echo running || echo 'not running'; }; tail -n 12 prep.log" ;;
  pull-dir)
    rsync -az --progress "$REMOTE:$RDIR/${1:?which dir}/" "./$1/" ;;
  pull)
    # ./remote.sh pull [OUTDIR]: the remote's OUTDIR (default out) -> ./OUTDIR-remote (out -> out-remote)
    o="${1:-out}"; dest="$o-remote"
    rsync -az --progress "$REMOTE:$RDIR/$o/" "./$dest/"
    rsync -az "$REMOTE:$RDIR/train.log" "./$dest/train.log"
    echo "pulled to $dest/ — try: uv run python chat.py --out $dest" ;;
  stop)
    # kill only the process tree we started (caffeinate -> uv -> python), children first
    "${SSH[@]}" "cd $RDIR && [ -f train.pid ] || { echo 'no train.pid'; exit 0; }
      kill_tree() { for c in \$(pgrep -P \$1); do kill_tree \$c; done; kill \$1 2>/dev/null; }
      kill_tree \$(cat train.pid); rm -f train.pid; echo stopped" ;;
  dashboard)
    # serve on the remote's localhost only, reach it through an SSH tunnel (no open port, no firewall prompt)
    PORT="${NANOGPT_DASH_PORT:-8765}"
    push_code
    # caffeinate keeps the remote awake while the dashboard is up (training's own caffeinate ends with the run)
    "${SSH[@]}" "cd $RDIR && kill_tree() { for c in \$(pgrep -P \$1); do kill_tree \$c; done; kill \$1 2>/dev/null; }
      if [ -f dashboard.pid ] && kill -0 \$(cat dashboard.pid) 2>/dev/null; then
        kill_tree \$(cat dashboard.pid); sleep 1; fi  # restart so code changes apply
      nohup caffeinate -is $UV run python dashboard.py --port $PORT > dashboard.log 2>&1 < /dev/null & echo \$! > dashboard.pid"
    sleep 3
    echo "dashboard: http://127.0.0.1:$PORT  (tunnel open; Ctrl-C to close it - the dashboard keeps running remotely)"
    (sleep 2; open "http://127.0.0.1:$PORT") >/dev/null 2>&1 &
    exec ssh $SSH_OPTS -N -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:$PORT" "$REMOTE"
    ;;
  ssh)
    exec "${SSH[@]}" -t "cd $RDIR; exec \$SHELL -l" ;;
  *)
    sed -n '2,15p' "$0" ;;
esac
