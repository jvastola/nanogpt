# Reading long documents with a small model

Use the **Project reader** for source lookup. Keep the original Air
checkpoint for general chat. The reader can search material that exceeds
the checkpoint window because the search runs outside the transformer.
Only the question, formatting and selected excerpts go through attention.

## Run locally

```sh
OMP_NUM_THREADS=2 .venv/bin/python reader_server.py \
  --checkpoint out-context-512-stage2/ckpt.pt --port 8787
```

Open [the local reader](http://127.0.0.1:8787/). Substitute
`out-air-refresh-20261225/ckpt.pt` to try the original 256-token model.
The CPU serves the interface and optional draft by default. Stop it with
Control-C. The server is intended for local use on a trusted Mac.

Choose **Exact text** for a literal, case-sensitive search across the guides.
Try a command flag, filename or short phrase. Use **Show nearby lines** to
read the surrounding source with line numbers. The viewer shows up to 12
matches and clips long lines. Select one guide to narrow a common search.
Exact search and nearby lines work without generating a draft. The
[tool call study](../evals/TOOL_CALLS.md) covers the offline command format,
the separate private training inventory and the checkpoint tests.

1. Ask about a project decision, or choose **Paste text** and supply up
   to 160,000 characters of notes, logs or specifications. Pasted text
   replaces the library for that request. Switching back clears the input.
2. Read the passages and their file and line references. The links between
   the claim and the source are yours to check. A lexical match can be
   relevant without answering the question.
3. Adjust **Reply budget** and open **Inspect exact prompt**. The meter
   uses the checkpoint tokenizer. Complete passages are considered in rank
   order. A skipped passage may leave room for a shorter one. Questions
   too large to fit produce an error.
4. Use **Copy excerpt** on a source card or **Copy matching row** for a
   highlighted table row. **Copy citations** copies every displayed passage.
   Check the file and line number before relying on a value. When several
   sources disagree, filter to one guide or paste a specific revision.
5. **Experimental text draft** is an optional diagnostic. The reader stops
   on tool requests and never executes them. It withholds empty, repetitive,
   cut-off, uncited or numerically unsupported drafts. A passing draft can
   still be wrong. The [task evaluation](../evals/UTILITY_REPORT.md) covers
   writing, source lookup and simulated actions.

The reader uses the Markdown selection and local-path masking in
`utility_search.py`. It loads a snapshot of the current guide files at
startup, including the machine guide. Restart it after source changes.
It never indexes chat archives, accepts a filesystem path through HTTP,
executes a model command or saves pasted documents. Other local processes
can access this unauthenticated service. Keep it on loopback.

## Request path

`GET /api/status` lists source names, the active model and the window.
`POST /api/search` returns up to five ranked passages, line ranges, which
ones were packed, the prompt and its token accounting. `POST /api/draft`
rebuilds the same prompt, decodes greedily with a KV cache and applies the
draft checks. All three endpoints use JSON. Besides `question`, an optional
`source` selects a listed guide or `document` supplies text. `reserve`
defaults to 48. The two source options are mutually exclusive.

```sh
curl -s http://127.0.0.1:8787/api/search -H 'Content-Type: application/json' \
  -d '{"question":"When is a backup allowed?","document":"A backup is allowed only when the main source is missing.","reserve":48}'
```

## Extend a checkpoint without changing model size

The original Small model uses rotary positions and a 256-token training
window. `--extend-context-from` rebuilds the rotary tables for the new
length, loads the existing weights and starts a fresh optimizer, schedule
and sampler. The tokenizer and model settings must match. Choose a new
output directory. Existing `--resume` and `--branch-from` retain their
original window. Tokens per update are sequence length times microbatch
times accumulation on one device.

| Window | Example microbatch | Accumulation | Tokens per update | Status |
| ---: | ---: | ---: | ---: | --- |
| 256 | 32 | 1 | 8,192 | Original Air model |
| 512 | 16 | 1 | 8,192 | Local continuation trials |
| 1,024 | 8 | 1 | 8,192 | Next experiment if 512 earns it |
| 2,048 | 2 | 2 | 8,192 | Unmeasured plan |

Longer sequences increase the per-token cost of dense attention. Holding
the number of tokens fixed does not hold elapsed time or memory fixed.
Measure the chosen shape on the target machine. The following reproduces
the first local trial in a fresh directory.

```sh
DATA=data-refresh-20261225/ready/data
BASE=out-air-refresh-20261225/ckpt.pt
MIX=chat=0.40,code=0.10,history=0.12,godot=0.08,rust=0.08,lean=0.08,docs=0.09,c=0.05
OMP_NUM_THREADS=2 .venv/bin/python train.py --extend-context-from "$BASE" \
  --data "$DATA" --out out-512-repeat --block-size 512 --batch-size 16 \
  --max-iters 64 --recipe nanochat-muon --lr 0.0001 --min-lr 0.00002 \
  --muon-lr 0.001 --warmup 4 --eval-every 32 --eval-iters 2 --save-every 64 \
  --sampling shuffle --strict-mix --mix "$MIX" --device mps
```

The second experiment restarted from the same base with 128 updates,
8 warmup steps, AdamW LR 0.00025, minimum LR 0.000025, Muon LR 0.0025
and evaluation every 64 steps. More than one variable changed. These are
pilot recipes and cannot isolate the effect of training duration or LR.

## Check the longer window

```sh
OMP_NUM_THREADS=2 .venv/bin/python context_probe.py \
  --checkpoint out-context-512-pilot/ckpt.pt \
  --baseline out-air-refresh-20261225/ckpt.pt \
  --data data-refresh-20261225/ready/data --short 256 --windows 4096
.venv/bin/python reader_server.py --checkpoint out-air-refresh-20261225/ckpt.pt --evaluate
.venv/bin/python reader_server.py --checkpoint out-context-512-pilot/ckpt.pt --evaluate
.venv/bin/python reader_server.py --checkpoint out-context-512-stage2/ckpt.pt --evaluate
```

The probe scores the same assistant text near the end of each validation
window. It excludes document crossings and exact training matches on the
scored tail and the longer validation suffix. The last 32 positions
receive 225–256 or 481–512 preceding tokens. Lower bits per token is
better. This measures prediction with known preceding tokens. Separately,
the reader check scores whether a required phrase from a designated
source appears in the top five and fits in the prompt. These development
questions were visible during tuning. Neither check measures autonomous
task completion or guarantees that the model understands a citation.

## Local results

The 16.91M-parameter Small trials ran on this Mac using MPS. The 64-step
pilot processed 524,288 training tokens in about three minutes. The
128-step trial processed 1,048,576 in about six and a half minutes.
These times include evaluation and concurrent local work. No Ultra
timings were taken. Each trial started from the original Air weights.

The 4,096-window check kept 423 windows covering 6,806 assistant tokens
in 48 documents. Both runs have the same target digest. The baseline
value at length 512 uses original weights with longer rotary tables.

| Weights | 256 input | 512 input | 256 by document | 512 by document |
| --- | ---: | ---: | ---: | ---: |
| Air step 10,000 | 5.9205 | 6.3341 | **4.6006** | 4.9124 |
| 64 steps, `out-context-512-pilot` | **5.9137** | 5.9590 | 4.6094 | **4.6299** |
| 128 steps, `out-context-512-stage2` | 5.9553 | **5.9379** | 4.6606 | 4.6428 |

The 128-step checkpoint gained 0.0173 bits per token from the extra
history compared with its own cropped input. It still trailed the Air
baseline at 256 by 0.0174. The 64-step checkpoint was better by document
at 512. Use the 128-step model as a reader experiment. Leave the Air
model in place for general chat. For the next comparison, include
long, coherent documents and short chat replay, then evaluate matched
answers, document-level loss and source selection before moving to 1,024.

The guide questions are a small development set. The leading passage
contained the requested evidence on 10 of 12 questions. The top five
contained it on all 12. The 256-token prompt held the required passage
on nine questions and the 512-token prompt held it on all 12 at a
48-token reply budget. The three unsupported questions returned no match
after filtering unfamiliar identifiers. The first implementation returned
an irrelevant result on one of the three, which informed that change.
Fresh questions are needed to estimate how often the reader abstains in use.

The draft checks withheld **12 of 12 drafts for each checkpoint**. The
current usable output is the cited passage. The reader does not claim
to have generated a correct answer when it displays a source.

**Next training target** — train on selecting a passage ID or declining
when none support the answer. A deterministic renderer can quote the
selected span. Hold out whole source documents and vary passage order,
conflicting figures and the distance to the evidence. Compare against
the current search ranking before adding free-form explanation.
