# Recipebook

Everything needed to keep improving the small models on the training Mac (the Air), by measured A/B tests.

| file | what |
|---|---|
| [M1_ULTRA.md](M1_ULTRA.md) | Practical use cases, priorities, calibration and matched trials on the 128 GB Mac Studio |
| [PROJECT_READER.md](PROJECT_READER.md) | Local cited search, native context extension and matched-history evaluation |
| [SAMPLE_PACK.md](SAMPLE_PACK.md) | Generate, verify and sample 500 groups of four related training examples |
| [AIR_EXPERIMENTS.md](AIR_EXPERIMENTS.md) | Reproducing the paired sampler screen, eight-stream tokenizer sweep and post-training retention checks |
| [CAPABILITY_UPDATE.md](CAPABILITY_UPDATE.md) | Paired training runs, new transfer problems, ordinary chat regression and a runnable specialist |
| [CURRICULUM.md](CURRICULUM.md) | Training-only skill checks, adaptive label allocation and length grouping at fixed update counts |
| [TRAINING_CYCLE.md](TRAINING_CYCLE.md) | Optimizer selection, data coverage, model sizing and the path to post-training |
| [UPSTREAM.md](UPSTREAM.md) | Research checkpoints, GitHub revisions and when to reconsider a decision |
| [AGENT_PILOT.md](AGENT_PILOT.md) | A tool-use experiment on in-memory files with exact episode scoring |
| [Tiny Machine](../machine/README.md) | A compact task language, native runner and deterministic reference for the tool-use pilot |
| [METAL_EVAL.md](METAL_EVAL.md) | Measured fixed-window loss, numerical checks and the compiled baseline |
| [program.md](program.md) | **the loop**: rules + steps for an agent (or you) to follow |
| [features.toml](features.toml) | **the idea list**: 52 features mined from nanochat, modded-nanogpt, parameter-golf, slowrun, autoresearch-mlx and papers, each with source, cost, flag and status |
| [../experiments.toml](../experiments.toml) | the A/B queue: hypotheses with predictions, run by `ablate.py` |
| [../ablations/REPORT.md](../ablations) | results: scores, verdicts vs noise, paired-seed stats (generated) |
| [REFERENCES.md](REFERENCES.md) | where to look in `~/corpora/reference` (20+ repos, 30 papers) |
| [BENCHMARKS.md](BENCHMARKS.md) | PyTorch-MPS vs MLX, external references, model-quality evals |
| [PARALLEL_DATA.md](PARALLEL_DATA.md) | A coding SFT pilot on geometry, reuse, parallelism and counterexamples |
| `../RESEARCH.md`, `../PRIOR_ART.md` | background: techniques ranked for our setup; who else does this |

## Quick start on the Air
```bash
cd ~/nanogpt-chat
./jobq.sh list                         # what's queued / running / done (also on the dashboard)
uv run python ablate.py report         # current results
cat recipebook/program.md              # then follow the loop
```
From the main Mac: `./remote.sh queue add "<cmd>"`, `./remote.sh queue list`, `./remote.sh pull-dir ablations`,
dashboard at http://127.0.0.1:8765 (`./remote.sh dashboard`).

## Letting an agent run the loop on the Air (optional)
Claude Code isn't installed on the Air yet. To set it up (needs you, once, for the login):
```bash
ssh air        # or sit at the Air
npm install -g @anthropic-ai/claude-code && claude      # log in when it asks
cd ~/nanogpt-chat && claude "read recipebook/program.md and run one iteration of the loop"
```
Keep the agent on the rules in program.md: flags default off, prediction before running, confirm with seeds.
