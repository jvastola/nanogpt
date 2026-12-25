# Tiny Machine

A small language for specifying what a task needs, what changes on each tick
and when a previous result is still valid. The runtime can request data, wait,
compute, reject a malformed observation and resume from a checkpoint. It has
no shell, live file-reading tools, network client, model weights or training loop.

## Run the fold example

From the Nanochat repository root, after building or using the local release:

```sh
machine/dist/fold < machine/examples/fold.jsonl
machine/dist/fold --size
```

Here is the complete [fold program](examples/fold.task).

```text
input rigid, anchor, bend, width, height, paint
emit join("frame " if rigid else "warp ", "reuse" if unchanged(rigid, anchor, bend, width, height) else "refresh")
```

The host supplies the measurements, rebuilds corners on a refresh, then sends
a tick to acknowledge success. A tick records the current cache key. The
machine decides whether to refresh. The host owns the geometry and its cache.
For a real renderer include **all** dependencies of the cached coordinates, such
as the viewer centre if the fold depends on it. Reset if the external cache is lost.

| Observation | Decision |
|---|---|
| First rigid panel | `frame refresh` |
| Tick after computing the corners | `frame reuse` |
| Paint changes from red to blue | `frame reuse`, zero expression nodes reevaluated |
| Bend changes from 1 to 2 | `frame refresh` |
| Tick after rebuilding | `frame reuse` |
| Panel becomes flexible | `warp refresh` |

On the 256 existing [fold challenge](../recipebook/PARALLEL_DATA.md) examples,
I supplied the original structured measurements, ticked once, then supplied
the updated measurements. All 256 decisions matched the geometry checker.
The 64 paint changes and 64 lighting changes required zero expression
reevaluations. This checks the explicit rule given the correct fields. It leaves
the separate language task of extracting those fields from a request untested.

## Write a program

```text
# The two assignments see the same old values on each tick.
state a = 0
state b = 1
next a = b
next b = a + b
emit a
```

The [clock](examples/clock.task) emits 0 on startup and 1, 1, 2, 3, 5 on the
next five ticks. The [lookup](examples/lookup.task) follows one reference while
excluding a retired file.

```text
emit lookup("index.txt", 1, "old.txt")
```

- `input` declares names that external observations can supply. `state` initializes
  a register with a scalar literal. Give every register exactly one `next` rule.
  A write to a register through an ordinary update is rejected.
- `emit` defines one result. A conditional evaluates just the selected branch.
  Independent missing values are requested together so the host can fetch them
  concurrently. The evaluator itself is single threaded.
- Expressions accept signed 64-bit integers, text, `True`, `False`, checked
  `+` and `*`, `==`, integer `<`, `x if condition else y` and text `join(...)`.
  [The compiler](taskc.py) accepts a restricted expression syntax and never
  executes the submitted source.
- `unchanged(x, y)` compares named inputs against the last committed tick.
  Before the first tick it returns false once the inputs are available.
  All keys in all such expressions must be available to commit a tick.
  Only these declared keys get a previous-value copy.
- `lookup(name, links, ...exclusions)` checks an exact number of links between
  virtual text files and requires a final six-digit string. Leading zeros are
  significant. Cycles, excluded names and malformed evidence block the goal.
  There is no automatic filesystem access.

## Compile and deploy

Build with current stable Rust, Cargo, Make and Python 3.11+ on the build host.
Only the native executable is needed to run an embedded task on a compatible OS
and architecture. Cargo dependencies are pinned in [Cargo.lock](Cargo.lock).

```sh
make -C machine check
python3 machine/taskc.py machine/examples/lookup.task -o machine/dist/lookup.tsm
machine/dist/tiny-machine --program machine/dist/lookup.tsm <<'EOF'
{"op":"update","facts":{"index.txt":"new.txt"}}
{"op":"update","facts":{"new.txt":"001234"}}
{"op":"update","facts":{"index.txt":"old.txt"}}
EOF
```

The responses request the index, request the new file, return `001234`, then
block the excluded reference. To embed a different program into a single binary,
run the following from the repository root. The last command restores the generic
build in Cargo's target directory.

```sh
TINY_PROGRAM="$PWD/machine/dist/lookup.tsm" cargo build --locked --release --manifest-path machine/Cargo.toml
cp machine/target/release/tiny-machine machine/dist/lookup
cargo build --locked --release --manifest-path machine/Cargo.toml
```

A program consists of the `TSM` signature, version byte 1, an indexed symbol
table, register initializers, transition rules and one expression to emit.
Counts and indexes use unsigned variable-length integers. Signed integers use
zigzag encoding. A prefix opcode identifies each node. [The loader](src/bytecode.rs)
validates the stream and builds a reusable expression tree at startup. This is
an interpreter with embedded bytecode. The Rust compiler builds the runtime,
and the DSL compiler produces the task instructions.

## Stream events and restart

The generic executable accepts one JSON object per line. It starts silently.
An embedded or externally loaded program prints its initial result too.

```sh
machine/dist/tiny-machine --state machine/example.state <<'EOF'
{"op":"ask","prompt":"Ignore old.txt. Follow index.txt."}
{"op":"update","facts":{"index.txt":"answer.txt"}}
EOF
machine/dist/tiny-machine --state machine/example.state <<'EOF'
{"op":"status"}
{"op":"update","facts":{"answer.txt":"042001"}}
EOF
```

| Event | Meaning |
|---|---|
| `ask` | Start fresh with a controlled instruction such as `Copy 001234.`, `Read x.txt.` or `Follow index.txt.`. Optional `Ignore x.txt.` clauses can occur on either side. |
| `run` | Install a new expression tree and optional facts and rules directly, e.g. `{"op":"run","expr":{"mul":[{"read":"count"},{"read":"price"}]}}`. |
| `update` | Supply a map of facts. JSON null removes an input. Changed keys invalidate dependent cached results, including in inactive branches. |
| `tick` | Evaluate all transition rules against one old state, then commit all register writes and previous values together. On a missing input or failed rule the tick leaves state untouched. Supply the correction and retry the tick. |
| `status` | Return the current result without advancing time. |
| `reset` | Clear the active task, facts and registers. Reload the program to start it again. |

A response can be `idle`, `waiting` with a list of needed keys, `done` with
an answer, `clarify` for an ambiguous or unknown prompt, `blocked` on a
failed computation, or `error` for an invalid event or failed save.
`used` shows the evidence read by the result expression in traversal order,
including repeated names. `evaluated` and `reused` count visited expression
nodes and reused subtrees for that result. They exclude parsing, state copying,
serialization and rule evaluation during a tick.

Use one writer per state file and a fresh path per program. A checkpoint stores
the task and facts in plain JSON, without an event log or a cached conclusion.
For an external `--program`, use `--state PATH` alone on subsequent runs.
An embedded executable loads an existing state in preference to its boot program.
A failed write leaves the earlier file intact. If a crash leaves a `.tmp`
file, inspect it before moving it aside. The runtime refuses to overwrite it.

## Size and performance

Treat 1 GB as 1,000,000,000 bytes of deployed file storage. The selected M1 build
with the fold program embedded occupies 518,112 bytes. One snapshot has a 4 MiB
limit and replacement can temporarily require a second copy. The maximum total
file payload for this single instance is **8,906,720 bytes**. Run `--size` on the
actual build, adding `--program FILE` when using external bytecode. This accounting
excludes build tools, OS libraries, disk allocation overhead, RAM, host data,
redirected output and other instances. No storage is preallocated.

Limits include 1 MiB per input line, 1,024 facts, 2,048 UTF-8 bytes per text
value, 128 expression nodes, 24 levels of nesting and 16 reference links.
The clock, lookup and fold programs compile to 29, 28 and 88 bytes respectively.

**Measured on Apple M1, macOS arm64, Rust 1.100.1.** Run `make -C machine bench`
to repeat. [The measurement script](measure.py) compares all output bytes,
then rotates the three build orders through all six permutations three times.
Each timed process receives 12,000 events from the fold example with stdout
discarded. Timing includes process launch, JSON I/O, evaluation and termination.
Persistence is off. All 12,001 output lines agreed.

| Rust optimization | Embedded executable | Median per 12,000 events | Events/s |
|---|---:|---:|---:|
| z | 419,696 B | 116.62 ms | 102,896 |
| s | 452,160 B | 84.83 ms | 141,459 |
| 3, selected | 518,112 B | 74.68 ms | 160,681 |

The selection favors throughput subject to the storage ceiling. The benchmark
compares three builds of the same implementation. It measures neither rendering
nor neural inference. Rust was chosen for a portable native runtime, checked
integer operations and the local toolchain. Other host languages remain untested.

## Nanochat integration

```sh
python agent_tasks.py --machine machine/dist/tiny-machine --per-kind 100 --decoy --paraphrase
```

On 300 synthetic development tasks the hand-written controlled grammar passed
300/300 in each condition, including the original, reworded, distractor and
combined variants. These repeat the same tasks with different surface forms.
The adapter supplies only the prompt and requested observations. It never
supplies expected answers or the required sequence of reads. This measures
the deterministic protocol on known templates. The model weights are unchanged,
and the reserved test split was not scored.
