# M1 Ultra capability plan

**Build a local engineering assistant that finds the source for a decision
and knows when the evidence is missing.** Start with
guide search and a read-only collection of project examples. Use the scratch
model to select a small action or decide whether it has enough information.
Keep the source text, tests and arithmetic in deterministic tools.

**Calibrate Medium at 8,192 tokens per update first.**
It doubles context from 256 to 512 at about twice the parameters of Small.
Use Studio as the next comparison only if the extra context or capacity
pays for itself on held-out work. Keep the [Air base](AIR_EXPERIMENTS.md)
for ordinary chat prediction and [practice specialist](CAPABILITY_UPDATE.md)
for simulated tasks. Neither is a validated autonomous coding agent.

The [synthetic sample pack](SAMPLE_PACK.md) supplies practice for the
first two priorities, including missing files and cited project notes.
Measure transfer on Small before spending an Ultra run on the mix.

## Where the next hour of work goes

Try the [local project reader](PROJECT_READER.md) for the first evidence
workflow. Run the same-width 256 to 512 continuation before changing
parameter count if the goal is to isolate the effect of longer history.

| Priority | Reason | Next controlled change | How to decide |
|---|---|---|---|
| 1. Preserve correct behavior | On the 96-case transfer suite, the prior specialist passed 74. Uniform continuation averaged 71 and adaptive averaged 67. Both adaptive runs lost all eight missing-file answers. | Pair the same observation with no backup, a permitted backup and a forbidden backup. Add reviewed ordinary replies to replay. Start on Small. | Recover missing-file performance while gaining on backup decisions. Check both chat losses and the unchanged [development gates](CURRICULUM.md). |
| 2. Get useful evidence into the answer | Only 2.82% of targets in the reconstructed Air run were ordinary chat replies. The current short replay pool has 107 training and nine validation prompts. | Test retrieval on real project questions first. Improve the reviewed reply pool and change one training share at a time. Separate whole projects and related conversations before generating variants. | Measure evidence retrieval, supported answers and time to a verified answer against plain search. Count the cost of checking wrong answers. |
| 3. Spend less on feedback | The batched training check agreed on 96/96 outcomes and was 5.25× faster by median time on the 16 GB M1. Length grouping cut positions 43.9% but lost task successes. | Audit the batched check again for each new tokenizer and context. Keep real generation for evaluation. Leave grouping and adaptive weighting experimental. | Reject any mismatch in the audit. Repeat timing with training order reversed and compare at equal quality. |
| 4. Fit the workload to the Ultra | The trial sizes fit on paper. The limiting factors may be data, memory traffic or time. | Calibrate microbatch, accumulation and Muon batching first. Compare Small, Medium and Studio at equal labels, then equal elapsed time. | Use total time to a quality threshold, including evaluation and checkpoint writes. Retime the exact model shape after any architecture change. |
| 5. Buy harder tasks before RL | Only 1 of 48 groups on the prior practice model gave both success and failure across four samples. | Add new tasks at the ability boundary. Compare training on verified successful samples with an RL update only once rewards vary. | Count all generated tokens, failed attempts and verification time. Keep a separate test split sealed. |

The [training cycle](TRAINING_CYCLE.md) covers LR and weight-decay sweeps.
Run a fresh sweep if width or effective batch changes substantially. Keep
the existing tokenizer and Muon recipe for the first controlled comparison.

## Practical capability map

| Use case | First version | Proposed evaluation | Where the model can help |
|---|---|---|---|
| **Find a decision** | Search the local guide for why a sampler stayed off, then show path, line and passage. | On 12 reviewed questions record whether the correct passage is in the first three and whether the final claim is supported. | Rank evidence or choose to abstain. Keep plain SQLite search as the baseline. |
| **Recover from a missing project asset** | Given a sandbox manifest, locate an asset, follow a redirect, use a permitted fallback, or report missing or denied. | Use 12 situations with changed evidence and wording. Reject any unauthorized read or fabricated value. | Choose the next permitted action. File resolution and permissions belong to the runtime. |
| **Review a Seraph geometry change** | Decide which cached corners can be reused after a paint, anchor or bend change. Check the answer with [fold geometry](../fold_geometry.py). | Use 12 unseen scenes and compare plans against the numeric reference. Track stale reuse separately. | Translate a request into a proposed plan. Keep numeric geometry in the existing implementation. |
| **Choose a training run** | Given a deadline and measured tokens/s, compare two run budgets and cite the trial log. | Use 12 unseen configurations with some missing measurements. Score unit conversion, evidence and refusal to invent throughput. | Extract constraints and explain the tradeoff. Leave sizing to [the calculator](../scaling_plan.py). |

These 48 proposed project cases are a **new collection target**. They have
not been scored. The existing 48 synthetic skill cases are different. For
each project case, record a source revision, permitted evidence, expected
action sequence, acceptable answer and stop condition. Keep actual private
fixtures and human reviews under an ignored `data-*` directory. Start with
search alone, then compare search plus a model on the same questions. A
larger pretrained local assistant with retrieval is also a useful control
before investing in another scratch run.

### Try the first two workflows today

From the repository root, these commands build a fresh index of tracked
guide sections in an ignored directory and query it. No personal chat
archive is indexed. The second command uses the local practice checkpoint
and a simulated file map, with no shell access for the model.

```sh
umask 077
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from utility_search import build_index, search
db = Path(mkdtemp(prefix="out-guide-", dir=".")) / "guide.sqlite"
build_index(Path.cwd(), db)
for row in search(db, "aligned turns", limit=3):
    print(*row)
PY
.venv/bin/python sandbox_agent.py --checkpoint out-capability/practice48/last.pt \
  --task "Read f127349.txt, then read the file it names. Reply with the code only." \
  --file f127349.txt=f234710.txt --file f234710.txt=763918
```

## Hardware map

The target is the [2022 Mac Studio with M1 Ultra](https://support.apple.com/en-us/111900)
configured with 128 GB unified memory and an 8 TB SSD. Apple lists 20 CPU
cores, 48 or 64 GPU cores and 800 GB/s memory bandwidth. Both GPU variants
are possible here. Bandwidth is a specification. No throughput numbers in
this guide were measured on the Ultra.

| Resource | Assignment | Limit to check on arrival |
|---|---|---|
| CPU | Generate and verify cases, build the guide index, deduplicate data, run independent decoding checks. | Start with two CPU threads for evaluation. Run CPU-heavy preprocessing separately during timing. |
| Metal GPU | Run one PyTorch MPS training job at a time. Batch the known-answer probes and use sparse vocabulary projection. | Measure actual throughput, memory pressure and sustained speed. The driver allocation snapshot can miss the peak. |
| 128 GB shared memory | Start with an 80 GiB planning ceiling. The tuner also caps estimates at 80% of the [recommended Metal working set](https://docs.pytorch.org/docs/stable/generated/torch.mps.recommended_max_memory.html) when available. | CPU, GPU and other processes share memory. Leave space for macOS, cached data and evaluation. Reduce microbatch before reducing the effective batch. |
| 8 TB SSD | Keep private originals apart from reproducible data snapshots. Put each calibration and training run in its own fresh `out-*` directory. Retain the input manifest, tokenizer, config, metrics, chosen checkpoint and one restart state. | Check actual free space on the output volume. Reserve extra for branches, checkpoints during atomic replacement and separate backups. A larger local disk alone provides no backup. |

### Candidate runs

All estimates use the refreshed 16,384-entry vocabulary, tied FP32 model
and unchunked head. The ranges cover the three microbatches on each row.
Storage is a planning allowance for four checkpoint-sized files including
replacement space. It excludes corpora, evaluation logs and retained branches.

| Plan | Params | Context × rows | Microbatches | FP32 estimate | Pilot disk | Tokens in 256 updates |
|---|---:|---:|---|---:|---:|---:|
| `small` | 16.91M | 256 × 32 | 8, 16, 32 | 2.6–6.1 GiB | 0.8 GiB | 2,097,152 |
| **`medium`** | **33.56M** | **512 × 16** | **4, 8, 16** | **3.6–9.3 GiB** | **1.5 GiB** | **2,097,152** |
| `studio` | 97.54M | 1,024 × 8 | 2, 4, 8 | 7.7–21.4 GiB | 4.4 GiB | 2,097,152 |
| `studio-wide` | 97.54M | 1,024 × 16 | 4, 8, 16 | 12.3–39.7 GiB | 4.4 GiB | 4,194,304 |

The last plan changes only the effective batch of Studio. Hold the first
three at 8,192 tokens per update for a data-matched screen. Studio costs
approximately three times as many FLOPs per token as Medium including
causal attention. Run a separate comparison at matched wall time. Use
the measured rate for the exact configuration to estimate update time,
then add measured evaluation, setup and save costs.

## First day on the Studio

1. Use a local checkout at the same commit and a separately transferred
   private data snapshot. Verify the tokenizer, split manifest and
   checksums against the source. Keep the Air run intact. Install only
   the required runtime and test dependencies on the new machine with
   `uv sync --no-default-groups --group dev`.
2. Run the estimates below. `plan` reads the dataset metadata and checks
   the mix. `calibrate` runs synthetic workers in isolated processes with
   three repetitions, alternating order, two Muon settings and three
   microbatches. Each worker runs 12 updates, excluding the first three
   from timing. It writes a new `timing.json` and prints a suggested command.
   Neither mode launches private-data training.

```sh
export DATA=data-refresh-20261225/ready/data
sh recipebook/ultra.sh plan medium
sh recipebook/ultra.sh plan studio
.venv/bin/python scaling_plan.py --data "$DATA" --attention --tokens 81920000
sh recipebook/ultra.sh calibrate medium
```

3. Review the suggested trial command before launching it. It uses 25
   training warmup steps, two validation batches per stream, 64 fixed
   windows per stream and an evaluation and save interval of 128 updates.
   The two warmup settings serve different purposes. Record elapsed time
   through the final save. Stop for persistent swapping, nonfinite loss,
   a missing stream or a failed restart check. Use `--branch-from` with
   `latest.pt` to continue an interrupted schedule. A new longer schedule
   is a separate experiment.
4. Repeat with Small as a control. The 256-step run is only a smoke test.
   Compare longer matched trials on two seeds with identical follow-up
   supervision. Try Studio after the Medium trial establishes a cost and
   a quality baseline. Use `studio-wide` only to test batch scaling.
5. Compare on a shared context before crediting additional context length.
   Set `SMALL` and `MEDIUM` to the matching evaluation checkpoints and
   `OLDER_DATA` to the prior data root if that snapshot was used by one
   of the candidates. With no extra training root, omit `--exclude-train`.

```sh
EVAL=$(mktemp -d ./out-ultra-eval.XXXXXX) || exit 1
.venv/bin/python compare_candidates.py --context 256 --data "$DATA" \
  --exclude-train "$OLDER_DATA" --answers-only --windows 2048 --count 48 \
  --transfer-count 96 --transfer-seed 8417 --frontier \
  --save "$EVAL/comparison.json" "$SMALL" "$MEDIUM"
```

The context cap applies to both scoring and generation. A second evaluation
on genuinely longer questions is needed to value 512 or 1,024 positions.
Promotion requires better task outcomes without loss on either chat
retention measure. Recheck per-family failures and blinded project outcomes
even if the aggregate gate passes.

## Why the largest run can wait

The refreshed snapshot contains **188,122,745 training positions**. At the
control weights, 10,000 updates of 8,192 spend 81.92M tokens with at least
2.12M repeated positions. At 16,384 per update, the same schedule spends
163.84M tokens and can cover at most 144.19M positions. At least 19.65M
repeat while 43.93M remain unused. Code would get 2.70 passes and docs 1.61
while chat gets 0.90 and Lean 0.41. These are ideal position counts before
block tails, repeated content or sampling noise. A higher coverage fraction
does not guarantee more useful training.

Before scaling, test a lower code share or obtain more high-quality code
examples. Keep evaluation weights fixed. Use [exposure replay](../exposure.py)
to check ordinary-answer share separately. The most useful outcome is
more independently verified work per hour on the projects above.
