# What the training calls can teach us

The [action controller study](ACTION_POLICY.md) trains a small head on
verified guide tasks and compares its decisions with deterministic rules.

For exact phrases, use **Exact text** in the [Project Reader](../recipebook/PROJECT_READER.md).
For a question, use **Project guides** and expand **Show nearby lines** on a
citation. Both operations read from the same masked snapshot of tracked
Markdown files. The browser has no access to past calls or chat logs.

## What was in the training split

The December 25 refresh contains **131,224 complete calls** across 1,234
documents in `train_chat.bin`. The scanner found 114 distinct first-line
labels. Unknown labels get local aliases. A label can refer to a wrapper,
an integration, a malformed name or a single operation.

| Outer tool | Calls |
| --- | ---: |
| `exec_command` | 36,799 |
| `exec` | 31,149 |
| `Bash` | 25,665 |
| `apply_patch` | 6,581 |
| `Read` | 6,415 |
| `Edit` | 6,147 |
| `write_stdin` | 3,905 |
| `PowerShell` | 2,627 |
| `wait` | 2,541 |
| `Write` | 2,381 |

The first three labels cover 71.3% of calls. Only 842 use `Grep` directly.
Including search words such as `rg` and `grep` in shell and wrapper input
raises that count to 39,264. Combining search, read and listing signals
gives 78,910 distinct calls (60.1%). The signals overlap and include
quoted examples and compound commands. They can miss aliases and indirect
calls. These counts estimate demand and cannot authorize an operation.

Preparation flattens argument values and loses call IDs. We found 94,755
single calls immediately followed by one nonempty result. Of those, 37,214
results had an explicit clipping marker. Another 36,368 calls shared an
assistant block with other calls, 35 had multiple results and 66 lacked an
adjacent result. No parallel result was assigned by order. An adjacent
result can contain an error. A response without a clipping marker can still
be incomplete. Literal markers pasted into a transcript can imitate roles.

## What fits in context

Of the single calls with a result, 94,259 had an adjacent complete assistant
block afterward. The table counts spans starting at the call marker, assuming
we could place a window there. A real question or earlier context would
require additional space. A following assistant block may itself call tools.

| Target tokens | Complete call | Through result | Through following assistant block |
| ---: | ---: | ---: | ---: |
| 256 | 108,952 | 29,997 | 15,107 |
| 512 | 119,442 | 68,419 | 40,490 |
| 1,024 | 125,227 | 88,429 | 77,639 |
| 2,048 | 128,723 | 92,325 | 88,216 |
| 4,096 | 130,352 | 93,914 | 92,280 |

The Air run drew 32,829,696 of 72,489,623 chat tokens. Reconstructing its
shuffled 256-token targets on this local copy gives 32,578 complete calls,
6,471 through the result and **2,451 through the following assistant block**
across 2,035 distinct blocks. Of these last 2,451 spans, 2,437 continued with
another call and 14 had no call in the next block. Brief turns are much
more likely to fit. Longer answers can still receive partial supervision.
These figures cannot establish why a model stopped or how many answers it
learned.

The replay matched every one of the 128,241 selected chat blocks from
`train.Batches` and every stream's recorded token total. NumPy, tokenizer
digest and chat byte length matched the run record. The local file timestamp
differs and that record has no content digest for the chat file. Treat the
results as a reconstruction.

## What works today

The local adapter understands a small read-only grammar. It accepts 7,141
historical call shapes (6,492 reads, 625 searches and 24 listings). Many
reference other projects. This checks syntax only. Historical arguments
never enter the live reader.

```sh
printf 'Glob\npattern: recipebook/*TRAIN*.md\n' | .venv/bin/python reader_tools.py
printf 'Grep\npattern: AdamW\npath: recipebook/TRAINING_CYCLE.md\n' | .venv/bin/python reader_tools.py
printf 'Read\nfile_path: recipebook/TRAINING_CYCLE.md\noffset: 23\nlimit: 7\n' | .venv/bin/python reader_tools.py
```

`Grep` is case-sensitive and literal. `Glob` matches full guide names.
`Read` starts at line one by default. Outputs are capped at 12 rows and
480 characters per line. The CLI also parses simple `Bash` and `exec_command`
spellings for listing, `cat` and fixed-string grep. It never starts a shell.
Paths must match loaded guide names. Browser requests accept a phrase or
a guide with a line number. Model output cannot select a tool in the server.

On the 18 [guide questions](project_tasks.json) with known evidence, we gave
each policy the top ranked source and line and requested one `Read` of 12
lines starting there. Greedy decoding had a 64-token cap. We resolved only
the independently constructed reference call after matching all arguments.
The six unsupported questions are outside this test.

| Policy | Supported call syntax | Correct read | Expected source and phrase |
| --- | ---: | ---: | ---: |
| Direct read from citation | constructed | 18/18 | 12/18 |
| Air 256 | 0/18 | 0/18 | 0/18 |
| Continued 512 | 0/18 | 0/18 | 0/18 |
| Practice checkpoint | 11/18 | 0/18 | 0/18 |

This is an argument-copying and retrieval check. It does not grade an
answer or a decision about whether to use a tool. The nearby-lines browser
view starts up to three lines earlier to show preceding context.

For the next run, compare 512 and 1,024 tokens at equal supervised token
budgets. Include short, verified search → read → cite → stop examples,
failed searches, and questions requiring no tools. Preserve IDs upstream
before using parallel examples. Score the whole task and unnecessary calls
on fresh documents. Keep direct lookup as the control.

## Reproduce locally

```sh
.venv/bin/python tool_corpus.py --data data-refresh-20261225/ready/data \
  --run out-air-refresh-20261225/run.json --out out-tool-audit
rg -c '"search"' out-tool-audit/calls.jsonl
rg -c '"tool":"Grep"' out-tool-audit/calls.jsonl
rg '"sampled_continuation":true' out-tool-audit/calls.jsonl | head -3
.venv/bin/python tool_corpus.py --data data-refresh-20261225/ready/data --contains 'rg -n'
OMP_NUM_THREADS=2 .venv/bin/python -m evals.reader_calls \
  out-air-refresh-20261225/ckpt.pt out-context-512-stage2/ckpt.pt out-capability/practice48/last.pt
```

Use a new ignored `out-*` directory. With `--out`, `summary.json` contains
the tool breakdown and `calls.jsonl` holds one metadata row per closed
assistant call. Document and block numbers are local ordinals. Keys come
from a fixed list and multiline values can obscure field boundaries. Keep
these files private. `--contains` filters by literal text in call bodies
in memory and leaves the boundary totals unfiltered. Omit `--run` for a
corpus-only scan. The scanner reads only the training chat stream and
tokenizer. It never loads a checkpoint or searches the validation split.
