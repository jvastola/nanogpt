#!/usr/bin/env bash
# Clone open-source codebases (with recent git history) for training data, into $CORPORA (default ~/corpora).
#
#   ./fetch_corpora.sh                 # all of them
#   ./fetch_corpora.sh lean4 wgpu      # just these
#
# Each is a --depth clone: the current tree plus the last N commits, enough for commit-message + diff
# training docs (prepare.py --history). Godot and llama.cpp are used from ~/projects (full history already). Full histories are 2-5 GB each for linux and rust and add nothing
# a 14M-parameter model can use. Already-cloned repos are fetched to the same depth instead.
set -euo pipefail
CORPORA="${CORPORA:-$HOME/corpora}"
mkdir -p "$CORPORA"

# name  url  depth  [filter]   (docs: latest version only, images over 256 KB skipped)
REPOS="
godot-docs        https://github.com/godotengine/godot-docs.git                1 blob:limit=256k
rust-book         https://github.com/rust-lang/book.git                        1 blob:limit=256k
rust-by-example   https://github.com/rust-lang/rust-by-example.git             1 blob:limit=256k
lean-tpil         https://github.com/leanprover/theorem_proving_in_lean4.git   1 blob:limit=256k
mathlib4          https://github.com/leanprover-community/mathlib4.git         1 blob:limit=256k
bevy-website      https://github.com/bevyengine/bevy-website.git               1 blob:limit=256k
learn-wgpu        https://github.com/sotrh/learn-wgpu.git                      1 blob:limit=256k
lean4  https://github.com/leanprover/lean4.git  6000
wgpu   https://github.com/gfx-rs/wgpu.git       6000
bevy   https://github.com/bevyengine/bevy.git   6000
rust   https://github.com/rust-lang/rust.git    3000
linux  https://github.com/torvalds/linux.git    3000
"

want=("$@")
echo "$REPOS" | while read -r name url depth filter; do
  [ -n "$name" ] || continue
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " $name " ]]; then continue; fi
  dir="$CORPORA/$name"
  if [ -d "$dir/.git" ]; then
    echo "== $name: fetching (depth $depth)"
    git -C "$dir" fetch --depth "$depth" origin && git -C "$dir" reset -q --hard FETCH_HEAD
  else
    echo "== $name: cloning (depth $depth)"
    git clone --depth "$depth" --single-branch --no-tags ${filter:+--filter=$filter} "$url" "$dir" \
      || { echo "   !! $name failed, skipping"; continue; }
  fi
  echo "   $(du -sh "$dir" | cut -f1)  $(git -C "$dir" rev-list --count HEAD) commits"
done
