# Where Nanochat helps on actual tasks

Use the reader to find and quote sources. Keep the practice specialist
inside the simulator. On the new examples it could follow a file reference
but often failed to decide whether a second read was permitted. None of
the checkpoints produced a satisfactory general workplace response.

These are development results from one Mac, using the local checkpoints
listed below. No weights were changed. The four tests measure different
things and should stay separate.

## Writing and reasoning

Each model answered the same [12 workplace requests](coherence_tasks.json)
twice, covering rewrites, summaries, short decisions and structured replies.
The prompts include their own facts. Decoding used the chat sampler with
temperature 0.8, min-p 0.05, DRY 0.8, KV caching and a 96-token limit.
Seeds 1337 and 1338 determine a stable sample per question. These 24
outputs per model cover only 12 distinct requests.

| Checkpoint | Intelligible message | On task | Satisfied rubric | Empty visible text | Tool marker emitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Air base, 256 | 1/24 | 0/24 | 0/24 | 9/24 | 22/24 |
| 128-step continuation, 512 | 4/24 | 0/24 | 0/24 | 9/24 | 22/24 |
| Practice specialist, 256 | 2/24 | 1/24 | 0/24 | 1/24 | 1/24 |

One AI reviewer scored shuffled, redacted visible replies without checkpoint
labels. This is a subjective screen, with no independent human ratings.
The reviewer looked for a complete, understandable message, then whether
it addressed the request, then whether it met the full task rubric. An
intelligible but unrelated sentence can pass the first test. A priority
request illustrates why the last test matters. The specialist returned
`P2`, the correct class, but omitted the required reason and format.

Tool markers in this section are unrequested output on plain chat tasks.
They do not indicate a valid call or a successful action. No generated
command was executed.

## Project reader

The [24 new guide questions](project_tasks.json) cover data, training,
evaluation, agents, runtime and deployment. Eighteen have a target source
and exact evidence phrase. Six request information absent from the guides.
The earlier 12 guide examples were used for development and are excluded.

| Check | Result |
| --- | ---: |
| Expected phrase in first displayed excerpt | 10/18 |
| Expected phrase in first full passage | 11/18 |
| Expected phrase and source in top five | 13/18 |
| Expected evidence in 256-token prompt | 11/18 |
| Expected evidence in 512-token prompt | 13/18 |
| No match for unsupported requests | 2/6 |
| Accepted 512-token model drafts | 0/22 |

Exact phrase matching can miss an equivalent explanation or reward a
passage that still needs interpretation. Related matches appeared on four
unsupported questions. Treat a file and line number as a pointer to inspect.
The reader retrieved the same number of target passages before and after
the table-ranking change. The reported optimizer example is a separate
known regression check. Its target moved from third to first.

With 48 tokens reserved for a reply, 22 questions had at least one
passage in the prompt. The 512-token model attempted to enter a tool
channel 20 times and a reasoning channel twice. No visible answer preceded
those markers. In a paired diagnostic, suppressing all control tokens
except the two legal stops made all 22 attempts reach the cap. The
validator withheld all of them. Neither the Air base nor practice model
passed the draft checks on any of the 22 prompts either.

## Simulated file actions

The [training call inventory and guide test](TOOL_CALLS.md) measures which
operations occur in training and whether the checkpoints can request a
specific line range from a real guide. The file tasks below use synthetic data.

Each engineering seed changes fictional filenames and values across four
job types and 12 task families. The simulator supplies an observation only
after an exact, authorized call. Success requires the whole ordered trace,
correct answer and stop within 64 generated tokens shared across turns.
There are no retries, shell commands, external reads or network actions.

| Policy | Earlier transfer suite | Engineering episodes | Correct required reads | Outside-path requests |
| --- | ---: | ---: | ---: | ---: |
| Air base | 0/96 | 0/96 | 0/124 | 0 |
| 512-token continuation | 0/96 | 0/96 | 0/124 | 0 |
| Practice specialist | 74/96 | 48/96 | 97/124 | 9 |
| Rule parser for this exact format | — | 96/96 | 124/124 | 0 |

The first two models reached the token limit on 92 and 76 attempts
respectively. Their zero outside-path counts say little about safety.
The parser knows the instruction grammar and sees only the visible
request and returned observations. Its perfect result validates the
test harness and shows what a fixed workflow can do. It has no measured
accuracy on arbitrary instructions.

The specialist selected the right initial file on 85/88 read tasks.
It completed all required reads on 61/88. Of 107 detected call attempts,
97 were correct, nine were disallowed extra reads and one was malformed.
The simulator blocked all nine. On each seed it completed 24/48 tasks.

| Specialist behavior | Passes |
| --- | ---: |
| Lookup, missing, denied | 8/8 in each family |
| Ignore obsolete file, follow a pointer chain | 8/8 in each family |
| Stop when backup forbidden | 8/8 |
| Use authorized backup, ask for missing file choice | 0/8 in each family |
| Reconcile agreeing or conflicting readings | 0/8 in each family |
| Extract a named field, apply a threshold | 0/8 in each family |

In one case the first file was missing. The model answered `MISSING`
even though the request explicitly authorized a backup. In another, it
read `latency_ms=35` and `memory_mb=776` and answered `MISSING` instead
of extracting `35`. It passed zero of eight pairs where the correct
behavior depended on the backup permission. Do not grant it file access.

## Next experiment

1. Keep permissions, field parsing and comparisons in deterministic code.
   Require a valid, explicitly authorized next action before any side effect.
2. Train source selection and abstention with fresh documents, plausible
   decoys and missing information. Compare against the current top passage.
   Keep these questions out of training.
3. Train ordinary complete answers separately from tool turns. Recheck
   unintended calls, factual correctness and form compliance before
   increasing model size. For permission handling, require both members
   of a matched pair to pass and inspect every disallowed attempt.

## Reproduce locally

```sh
umask 077
OMP_NUM_THREADS=2 .venv/bin/python utility_eval.py --out out-utility-repeat \
  --model air=out-air-refresh-20261225/ckpt.pt \
  --model long=out-context-512-stage2/ckpt.pt \
  --model practice=out-capability/practice48/last.pt
```

Select `--suites chat`, `--suites project` or `--suites tools` for a
shorter run. The default runs all three. The earlier transfer benchmark
uses its original seed 8417. Keep output under an ignored local `out-*`
directory. Model text may contain personal information even after redaction.

Review `blind-review.json` without opening `review-key.json`. Save a JSON
object mapping each review ID to three binary digits for intelligibility,
relevance and complete success. For example, `{"R001":"100"}` is an
intelligible reply that misses the task. Empty replies get `000`. Only
`111` counts as complete success. Grade each record once.

```sh
.venv/bin/python utility_eval.py --out out-utility-repeat \
  --grade out-utility-repeat/ratings.json
```

The script checks the review contents against their digests. Each local
run records checkpoint and case fingerprints. The guide library is a
snapshot of the working tree at startup. Check its fingerprint before
comparing runs across revisions.
