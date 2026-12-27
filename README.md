# nanogpt-chat

A small GPT trained **from scratch** on your own LLM conversation history and code. It runs with PyTorch on
Apple Silicon (MPS), CUDA, or CPU. The same causal language model can complete code, answer in a chat
template or propose tool calls. An external runtime supplies observations and executes tools.
Measure [whole tasks](agent_tasks.py) before relying on the model as an agent.

The [Air experiments and next-run guide](recipebook/AIR_EXPERIMENTS.md) compares
the refreshed model to v3 on the same conversations and 48 generated tasks.
It includes the [paired sampling plan](recipebook/air_screen.toml), the tokenizer
comparison, and the post-training commands. Keep the refreshed base as the
general checkpoint. The candidate fine-tunes improved task completion but lost
accuracy on ordinary assistant text.

The [December 26 capability study](recipebook/CAPABILITY_UPDATE.md) tests
paired examples, unfamiliar instructions, longer tool chains, retention and
reward variation. Try the specialist with [sandbox_agent.py](sandbox_agent.py)
using synthetic files you supply. It never runs shell commands.

The [synthetic sample pack](recipebook/SAMPLE_PACK.md) adds 2,000 training
episodes and 200 review episodes for evidence, tool recovery, Python repairs,
Seraph geometry and compute planning. Build it locally with the checkpoint's
tokenizer. Training uses it only when you pass `--sample-pack`.

The [curriculum experiment](recipebook/CURRICULUM.md) checks a checkpoint
on separate training problems, then allocates a fixed number of labels to
each update. [Run the comparison](recipebook/curriculum.sh) to measure
adaptive scheduling, padding and generated-task performance.

For deterministic tasks, [Tiny Machine](machine/README.md) compiles short rules into
bytecode. It can follow a virtual file reference, update several registers on a shared
tick and decide when a cached result needs refreshing. It runs independently of the model.
For local reference lookup, run `python utility_search.py --build` once, then
`python utility_search.py Muon learning rate`. The read-only search returns
matching guide sections with source paths and line numbers.

The [project reader](recipebook/PROJECT_READER.md) runs locally in a browser.
Search the guides or paste a long document, see the cited passages and
inspect exactly what fits into a model prompt. To try the 512-token pilot,
run `.venv/bin/python reader_server.py --checkpoint out-context-512-stage2/ckpt.pt`
and open [the reader](http://127.0.0.1:8787/). Any compatible local
checkpoint with an embedded tokenizer can be supplied instead.

The [personal learning lab](learn/README.md) turns Seraph geometry, parallelism,
Nanochat experiments and agent traces into an offline course. Run
`python3 learn/build.py` and open `out-learning/JV-Learning-Lab.html`.

Your data stays local. `data/`, `out/` and `*.log` are gitignored, and secrets/emails are redacted during prep.

## Quickstart

```bash
cd nanogpt-chat
uv sync

# 1. build the dataset. No flags = every local chat source found on this machine.
uv run python prepare.py
#    everything, plus session exports and code repos:
uv run python prepare.py --claude-code --codex --opencode --antigravity \
    --claude-jsonl "~/Downloads/session-export-*/**/*.jsonl" \
    --chatgpt ~/Downloads/chatgpt-export/conversations.json \
    --claude-ai ~/Downloads/claude-export/conversations.json \
    --code ~/projects/example-project --code ~/projects/another-repo
less data/sample_chat.txt data/sample_code.txt   # eyeball exactly what the model will see

# 2. train (try the measured Muon recipe and shuffled blocks)
uv run python train.py --preset tiny                  # quick smoke test
uv run python train.py --preset small                 # 16.91M with the v3 vocabulary
uv run python train.py --preset small --recipe nanochat-muon --sampling shuffle
uv run python train.py --resume --max-iters 6000      # keep going

# 3. talk to it
uv run python chat.py                    # model plays the assistant (thinking shown dimmed)
uv run python chat.py --role user        # model plays *you*
uv run python chat.py --raw --prompt "func _physics_process(delta):"   # free-running text / code
uv run pytest
```

## Refreshing chat from two Macs and a PC

The default preparation discovers archives in `~/chat-archive/*` and
`~/llm-chat-archive/*` and uncompressed rollouts in `~/.codex/archived_sessions`.
For a refresh of the existing eight-stream v3 dataset, use the steps below.
They require the project environment, `zstd`, a mounted home directory on the
second Mac, and its original `shards-mac/chat.jsonl`. Choose a fresh run name.

```sh
umask 077
work="data-refresh-$(date +%Y%m%d-%H%M%S)"
mkdir "$work"
air="${AIR_HOME:?Set AIR_HOME to the other Mac account directory on the mounted drive}"
cp -R "$air/nanogpt-chat/data-v3" "$work/base"
cp "$air/nanogpt-chat/shards-mac/chat.jsonl" "$work/base/"
python pc_chat_archive.py --zip ~/Downloads/claude-gemini-codex-chats-past-year.zip --out "$work/pc"
python refresh_chats.py collect --air-home "$air" --pc "$work/pc" --work "$work/records"
python refresh_chats.py build --base "$work/base" --work "$work/records" --out "$work/ready"
python verify_training_data.py --base "$work/base" --data "$work/ready/data" --rebuilt-chat
```

The importer stages supported files only. It expands compressed Codex rollouts
and skips encrypted Gemini files. Collection includes live sessions, Claude
session exports, local archives on both Macs and the second Mac’s earlier
source mirror. It uses the plain rollout when a compressed copy also exists.
The builder checks the old validation split against the original v3 tokenizer,
rebuilds chat from available logs, keeps related prompts together, and copies
the remaining streams unchanged. Review `ready/counts.json` before training.
The output dataset is `ready/data`. The formatted sources are in `ready/chat`.
New builds also write `ready/provenance.jsonl` with split groups, source labels,
hashed identifiers, earlier matches and token offsets. Treat all three as private
even after automated redaction. Matching an opener keeps conversations on the
same side of the split. Replacing history requires stronger evidence.

The dedicated Air launcher in `air_run.py` assumes a separate run directory
with these data files, the training scripts and `mixes.toml`, next to the
original `nanogpt-chat` checkout. Its default `check` verifies the v3 files,
audits repeated passages and checks one forward and backward pass on Metal.
Only `start` launches training.

## Roadmap

The [Nanochat roadmap](COMPUTE_MULTIPLIERS.md) starts with a test of generated answers on unseen
requests. It lays out how to [curate and mix training data](COMPUTE_MULTIPLIERS.md#2-data-quality-and-distribution)
and [compare decoding, fine-tuning and preference training](COMPUTE_MULTIPLIERS.md#3-post-training-and-output-quality).
It also covers faster experiments, JEPA, GPU kernels and FPGA prototypes.
The [training cycle](recipebook/TRAINING_CYCLE.md) connects those decisions to a matched optimizer
sweep, fixed-compute model sizing and post-training checks. See the [dated GitHub and paper
review](recipebook/UPSTREAM.md) for the evidence behind those choices.

## Faster training

The `nanochat-muon` recipe combines Muon, QK normalization, a squared-ReLU MLP and a warmup/stable/decay
schedule with softcap 15. In historical 7.3M-parameter, 4.9M-token runs the plain AdamW
baseline averaged 1.6162 bits/char across three seeds. On the shared recipe, AdamW scored
1.3517 and Muon 1.2165 on one seed each. Both used zero dropout. These raw scores still
need [matched tuning and fresh seeds](recipebook/TRAINING_CYCLE.md#tune-the-optimizer).

`--sampling shuffle` traverses shuffled, non-overlapping token blocks before sampling the same data again.
On the saved 81.9M-token training configuration, a sampler replay estimates 79.8M distinct token positions
visited, versus 58.9M with random windows. This measures data coverage, not an established quality gain.

Evaluation has a separate sampler. Set `--eval-every` to change the default 1,000-step interval.
Use the [branching example](COMPUTE_MULTIPLIERS.md#reuse-a-training-prefix) to compare final data
mixtures from one checkpoint. The same mechanism can recover an interrupted run from `latest.pt`.

## Mac Studio setup

The [M1 Ultra capability plan](recipebook/M1_ULTRA.md) maps practical project
tasks to experiments on the 128 GB, 8 TB machine. Start with Medium. Use a
prepared dataset directory on the target Mac. Sizing reads metadata only.
Calibration measures synthetic tokens and prints a separate training command.

```bash
export DATA=data-refresh-20261225/ready/data
sh recipebook/ultra.sh plan medium
sh recipebook/ultra.sh plan studio
sh recipebook/ultra.sh calibrate medium
```

The last command compares microbatches and Muon batch sizes 1 and 4 at
**8,192 tokens per update**. The new calibration directory contains
`timing.json` and a suggested 256-update pilot command with a fixed eight-stream
mix. Use `studio-wide` to test 16,384 tokens per update separately. The tuner
caps its 80 GiB planning ceiling at 80% of the recommended Metal working set
when available. Watch memory pressure during calibration.

On the 8 TB SSD, keep each corpus under a separate `data-*` directory and each training run
under its own `out-*` directory. The pilot disk estimate covers best, best-clean
and latest checkpoints plus one temporary replacement. Budget separately for
corpora, branch files and retained runs.
See [framework benchmarks](recipebook/BENCHMARKS.md) for MLX comparisons and stage timings.
The [opt-in Metal scorer](recipebook/METAL_EVAL.md) sped up one synthetic M1 evaluation
forward pass by 1.10× over a passing compiled baseline. Recheck on the Studio before enabling it.

## Training on a second Mac

Data prep stays on your main machine (it has the conversation sources). `remote.sh` copies the code and
`data/` to another Mac over SSH, trains there detached (wrapped in `caffeinate` so it won't sleep), and
pulls checkpoints back. Keep the remote on macOS: PyTorch's GPU backend (MPS) only exists there, so under
Asahi Linux training would be CPU-only.

One-time setup on the other Mac:
1. System Settings → General → Sharing → **Remote Login** on.
2. Plug it into power. On a fanless Air, leave the lid open, or it may throttle or sleep.
3. Optional: connect a Thunderbolt/USB4 cable between the Macs. Both get a "Thunderbolt Bridge" network
   (169.254.x.x) and `.local` names resolve over it. A plain USB-C charging cable won't carry the network;
   Wi-Fi also works fine, since `data/` is ~100 MB.

To keep all traffic on the cable, use the remote's bridge address instead of its `.local` name (which can
resolve to Wi-Fi). On the remote, `ifconfig bridge0 | grep inet` shows it, e.g. `169.254.110.85`. If the
remote has no internet, `setup` notices and routes its downloads through this Mac over the same SSH
connection (a reverse SOCKS tunnel), so Internet Sharing isn't needed.

```bash
ssh-copy-id -o IdentitiesOnly=yes you@Other-Mac.local   # run in Terminal.app (it asks for a password)
export NANOGPT_REMOTE=you@Other-Mac.local
./remote.sh setup                                   # installs uv + torch there, checks MPS
./remote.sh train --preset small                    # push code + data, start training
./remote.sh status                                  # or: ./remote.sh logs
./remote.sh pull && uv run python chat.py --out out-remote
./remote.sh stop
```

## Sources

| source | where | what's kept |
|---|---|---|
| Claude Code | `~/.claude/projects/*/*.jsonl` + `*/subagents/*.jsonl` | your prompts, replies, plaintext thinking (most is stored redacted) |
| Codex | `~/.codex/sessions/**/*.jsonl` | prompts, replies, reasoning summaries (raw reasoning is stored encrypted) |
| OpenCode | `~/.local/share/opencode/opencode.db` | prompts, replies, full reasoning |
| Antigravity | `~/.gemini/antigravity/conversations/*.db` (protobuf, decoded without a schema), `brain/*/…/transcript.jsonl`, `brain/*/*.md` | prompts, replies, thinking, plan/task/walkthrough docs. The `conversations/*.pb` files are encrypted and skipped. |
| ChatGPT / Claude.ai | not stored locally; export from each site's settings | `--chatgpt` / `--claude-ai` with the export's `conversations.json` |
| code | any git repo via `--code` | git-tracked source/docs; skips `thirdparty/`, binaries, files >256 KB and minified/generated files |

Everything human-visible is kept, and harness-injected context (system reminders, `<environment_context>`,
AGENTS.md) is dropped. Pass `--tools` to keep Claude Code and Codex tool exchanges. Preparation
preserves complete calls and trims long results to `--max-tool-chars`, keeping the head and tail.

```
<|assistant|>
<|think|>
...<|/think|>
let me check
<|tool_call|>Bash
command: ls
description: list files<|/tool_call|><|end|>
<|tool|>
README.md<|end|>
<|assistant|>
one file<|end|>
```

Without tools, conversations are formatted as

```
<|user|>
...<|end|>
<|assistant|>
<|think|>
...<|/think|>
...<|end|>
<|endoftext|>
```

Code files become `<|file|>repo/path\n<source><|endoftext|>`. Use `--no-thinking` to drop thinking.

## Pipeline

| file | what it does |
|---|---|
| `sources.py` | One loader per source (above). |
| `prepare.py` | Cleans, redacts, dedups and formats. Trains a byte-level BPE tokenizer (8192 tokens by default) on your own corpus, then writes separate `chat` and `code` token streams (`{train,val}_{chat,code}.bin`). |
| `tokenizer_bench.py` | Compares tokenizers (ours at several vocab sizes, plus open-model tokenizer.json files) by chars/token on your held-out data, with the embedding cost of each vocab size. |
| `exposure.py`, `chat_sampling.py` | Replay a token budget, separate assistant text from calls and traces, and test complete exchanges without repeating target positions within a pass. |
| `sft.py`, `sft_mix.py` | Fine-tune ordinary replies by default, or choose action, stop, legacy or mixed objectives. Record supervised token quotas and compare against the base at step zero. |
| `verified_tasks.py`, `sequence_eval.py` | Generate disjoint tasks and grade complete greedy episodes with simulated tools, evidence and explicit stops. |
| `practice.py`, `transfer_eval.py` | Train on related situations where one detail changes the correct action. Check generalization on independently written development problems. |
| `rollout_probe.py`, `sandbox_agent.py` | Measure reward variation before RL or run a single simulated exchange with an in-memory file map. |
| `compare_candidates.py` | Screen development task gains against pooled and per-document answer retention on identical tokens. |
| `bpc_eval.py` | Scores a checkpoint on val streams, any Claude Code session, or a glob of code files, in nats/token and bits/char (comparable across tokenizers). |
| `transcript.py` | Renders one Claude Code session as Markdown, plus the exact tokens the model would train on. |
| `model.py` | Decoder-only transformer: RMSNorm, RoPE, `scaled_dot_product_attention` (causal), GELU MLP, tied embeddings, GPT-2 residual init. |
| `train.py` | AdamW, warmup + cosine LR, grad clipping. Each batch row samples a stream by `--mix` weight, and eval reports per-stream val loss. Saves `out/ckpt.pt` (with its tokenizer) whenever val loss improves and logs to `out/log.csv`. |
| `chat.py` | Streams samples with temperature/top-k and stops at `<\|end\|>`. Keeps a rolling chat history inside the context window (`/reset` clears it). |

## Presets

| preset | layers × heads × dim | context | params | iters |
|---|---|---|---|---|
| tiny | 4×4×256 | 128 | 5.3M | 1500 |
| small | 6×6×384 | 256 | 13.8M | 3000 |
| medium | 8×8×512 | 512 | ~30M | 6000 |
| studio | 12×12×768 | 1024 | ~97.5M with 16,384 vocabulary entries | 10000 |

Any field can be overridden, e.g. `--n-layer 8 --block-size 512 --batch-size 16`. Throughput on an idle M1
is roughly 11k tok/s (tiny) and 5k tok/s (small), and much lower when the machine is swapping.

Notes:
- Training defaults to FP32. Test `--precision bf16` and `--compile` separately where supported.
- Watch the train/val gap in the eval lines. When it opens up, stop, raise `--dropout`, or add data.
- Claude Code deletes transcripts after `cleanupPeriodDays` (default 30). Raise it in
  `~/.claude/settings.json` to keep accumulating training data.
- The loss covers both sides of each conversation. Use `chat.py --role` to pick which voice the model plays.
