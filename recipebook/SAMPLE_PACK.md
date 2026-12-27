# A synthetic practice set for the small model

The first question to test is whether the model can recover a missing file
**without inventing permission to read a backup**. In the [prior
experiment](CURRICULUM.md), both adaptive runs fell from 8/8 to 0/8 on
missing files. Here each tool group puts the same observation under three
policies. A fourth example changes the observation while keeping the request
fixed. Other groups teach when to cite a source, abstain, or change a plan.

## Distribution

These are proposed weights for one supervised fine-tuning experiment.
Each of 500 training groups has four variants. The 50 review groups use
separate inputs and alternate wording, but share the same rules. Use them
to inspect the data. They are unsuitable for measuring generalization.

| Skill | Training | Review | Supervised training tokens | What changes |
| --- | ---: | ---: | ---: | --- |
| Evidence | 600 | 60 | 15,255 (33.1%) | Quality threshold, project or metric, approval status, confounding variable |
| Tools | 480 | 48 | 10,418 (22.6%) | Absent, forbidden or permitted backup, file contents or denial |
| Python repairs | 360 | 36 | 4,406 (9.6%) | Inclusive slices, signed range steps, incomplete batches |
| Seraph geometry | 320 | 32 | 8,486 (18.4%) | Rigid or flexible, appearance or geometry change |
| Compute planning | 240 | 24 | 7,459 (16.2%) | Accumulation, pauses and whole updates under a token cap |
| **Total** | **2,000** | **200** | **46,024** | |

The counts use the Air 16,384-entry tokenizer and seed 20261226. Assistant
stops count toward the budget. User messages and tool observations do not.
The 2,480 distinct training prompts have 1,489 distinct completions. For
example, 114 completions are `MISSING` and 88 are `DENIED`. Short code
repairs account for 18% of episodes and only 9.6% of labels. The largest
training row is 139 tokens. The longest episode generates 40 of the 64
allowed tokens across all assistant turns.

## Build and check

From the repo root, use a new output directory. The builder refuses to
overwrite an existing directory.

```sh
TOK=data-refresh-20261225/ready/data/tokenizer.json
.venv/bin/python sample_pack.py build --tokenizer "$TOK" --out data-quality-v1
.venv/bin/python sample_pack.py verify --tokenizer "$TOK" --out data-quality-v1
.venv/bin/python -m pytest -q tests/test_sample_pack.py
```

`samples.zip` contains the two JSONL files, `PREVIEW.md` and
`manifest.json`. Each JSONL line has an ID, group ID, family, episode kind
and a list of role/content messages. Tool calls use the repo's assistant
markers. All filenames, measurements and project notes are fictional. The
builder only needs the tokenizer and code. No conversations, model weights
or tokenizer vocabulary are included in the archive.

The verifier rebuilds the files and compares both the loose and archived
bytes. It checks tokenizer round trips, context, stops, action syntax and
exact prompt overlap across splits and against 392 distinct development
prompts from the standard 48, transfer 48 and 96, and frontier suites.
The release test stays sealed. Template overlap is intentional. An exact
prompt check cannot rule out a shortcut based on wording.

Tests independently read the rendered inputs and check answers against
the supplied evidence, allowed reads, Python sequence behavior, corner
coordinates and arithmetic. The tools are simulated. No generated Python
or shell command is executed. This is automatic checking, with no human
quality ratings or measured model improvement yet.

## Use a separate output for a one-pass experiment

```sh
OMP_NUM_THREADS=2 .venv/bin/python sft.py \
  --init out-capability/practice48/last.pt --target mixed \
  --sample-pack data-quality-v1 --batch-size 16 --max-iters 155 \
  --eval-every 31 --masked-head --keep-last --out out-quality-v1-seed1337 \
  --seed 1337
```

With no explicit `--mix` or `--graded-tokens`, the sampler spends 34,617
labels on answers, 8,160 on calls and 3,247 on recovery. It consumes each
distinct turn once, collapsing 120 identical first calls. Validation keeps
the usual development data and 60/25/15 mix. Training checks the tokenizer
and training file against a deterministic rebuild and never opens the review
file. `--examples` controls the standard development pool. `--practice`
and `--curriculum` select other training data and cannot be combined with
the pack. An explicit `--mix` uses the usual mixed sampler. Set a label cap
too if you want a bounded comparison.

For a comparison at equal label budgets, run the same starting checkpoint
and seeds 1337 and 1338 with separate outputs. For the control, replace
`--sample-pack data-quality-v1` with `--practice --examples 384`. Give
**both** arms `--mix answer=34617,action=8160,recovery=3247
--eval-mix answer=60,action=25,recovery=15 --graded-tokens 46024`.
Use `--max-iters 336` on both arms so neither stops early. For a first
screen, use the same constant learning rate in both arms by setting
`--warmup 0` and `--min-lr` equal to `--lr`. This removes the different
fractions of the decay schedule that the two arms would otherwise see.

The dry run with batch size 16 took 336 batches for practice and 155
for the pack at both seeds. Short practice answers need more rows to
spend the same label budget. The control partially grades one terminal
row at seed 1337 and two at seed 1338. The pack has no partial rows.
Verify that both reached the label budget. A second comparison at
equal updates can help separate the effect of optimizer step count.
Compare final diagnostic checkpoints using the [existing
gates](CURRICULUM.md), reporting elapsed time and optimizer steps too.
Track missing-file and backup scores separately, and check both ordinary
chat losses before promoting any checkpoint. This initial pack contains
no ordinary conversation replay.
