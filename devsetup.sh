#!/usr/bin/env bash
# Make a Mac a dev machine matching the main one: Homebrew packages, Rust toolchains/targets, Lean (elan),
# Docker via colima (no Docker Desktop, works over SSH). Idempotent: re-run any time.
#
#   ./remote.sh devsetup        # on the remote Mac (needs Homebrew already installed there)
#   ./devsetup.sh               # on this Mac
set -uo pipefail
export PATH="/opt/homebrew/bin:$HOME/.cargo/bin:$HOME/.elan/bin:$HOME/.local/bin:$PATH"
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1 NONINTERACTIVE=1
step() { echo; echo "== $* ($(date +%H:%M))"; }
LOCK="${TMPDIR:-/tmp}/devsetup.lock"  # two concurrent runs corrupt Homebrew's install staging
if ! mkdir "$LOCK" 2>/dev/null; then echo "devsetup already running ($LOCK); exiting"; exit 1; fi
trap 'rmdir "$LOCK"' EXIT

step "homebrew packages"
FORMULAE="apktool btop cmake colima direnv docker docker-compose docker-buildx ffmpeg flatbuffers fzf gh git git-lfs
          gradle lua molten-vk ninja nvm openjdk@17 p7zip ripgrep scons uv vulkan-loader jq wget"
brew update -q || true
rm -rf "$(brew --prefix)/var/homebrew/tmp/.cellar"  # leftovers from an interrupted/concurrent run
for f in $FORMULAE; do
  if brew list --formula "$f" >/dev/null 2>&1; then
    brew link -q "$f" >/dev/null 2>&1 || true   # installed but maybe never linked
    continue
  fi
  echo "-- $f"; brew install -q "$f" || brew reinstall -q "$f" || echo "   !! $f failed"
done
git lfs install --skip-repo >/dev/null 2>&1 || true
# docker CLI plugins from Homebrew live outside docker's default search path
mkdir -p ~/.docker/cli-plugins
for p in docker-compose docker-buildx; do
  src="$(brew --prefix)/opt/$p/bin/$p"; [ -x "$src" ] && ln -sf "$src" ~/.docker/cli-plugins/$p
done

step "rust"
if ! command -v rustup >/dev/null; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
fi
rustup toolchain install stable 1.95.0 1.93.0 nightly-2026-03-05 --profile minimal -c rustfmt -c clippy -c rust-src || true
rustup default stable
for t in aarch64-linux-android x86_64-apple-darwin; do
  # an interrupted install leaves files rustup then reports as a "conflict": clear them and retry
  rl="$(rustc --print sysroot)/lib/rustlib"
  rustup target add "$t" 2>/dev/null || { rm -rf "$rl/manifest-rust-std-$t" "$rl/$t"; rustup target add "$t"; } \
    || echo "   !! rust target $t failed"
done
rustc --version; cargo --version

step "lean (elan)"
if ! command -v elan >/dev/null; then
  curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain none --no-modify-path
fi
elan toolchain install leanprover/lean4:v4.36.0 || true
elan default leanprover/lean4:v4.36.0 || true
lean --version || true

step "shell PATH"
# non-login SSH shells don't read .zprofile: put the toolchains on PATH in .zshenv (once)
grep -q "devsetup.sh PATH" ~/.zshenv 2>/dev/null || cat >> ~/.zshenv <<'ZSH'
# devsetup.sh PATH
export PATH="/opt/homebrew/bin:/opt/homebrew/opt/openjdk@17/bin:$HOME/.cargo/bin:$HOME/.elan/bin:$HOME/.local/bin:$PATH"
export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
ZSH
# older runs wrote a PATH line without Java: upgrade it in place
grep -q "openjdk@17/bin" ~/.zshenv || sed -i '' 's|^export PATH="/opt/homebrew/bin:|export PATH="/opt/homebrew/bin:/opt/homebrew/opt/openjdk@17/bin:|' ~/.zshenv
grep -q "JAVA_HOME" ~/.zshenv || echo 'export JAVA_HOME="/opt/homebrew/opt/openjdk@17"' >> ~/.zshenv
export PATH="/opt/homebrew/opt/openjdk@17/bin:$PATH"

step "summary"
ver() {  # tools disagree on how to print a version
  case "$1" in go) go version ;; java) java -version 2>&1 ;; ffmpeg) ffmpeg -version ;; lua) lua -v ;;
    gradle) gradle -v | grep -m1 Gradle ;; *) "$1" --version ;; esac 2>/dev/null | head -1
}
for c in brew rustc cargo lean node go python3 uv cmake ninja gh git-lfs docker colima ffmpeg rg java gradle wget lua; do
  v="$(ver "$c")"; printf "%-8s %s\n" "$c" "${v:-MISSING}"
done
rustup target list --installed | tr '\n' ' '; echo
echo "Docker: 'colima start --cpu 4 --memory 6' starts the VM when needed (not started here: it reserves RAM)."
