# JV’s Learning Lab

Open **JV-Learning-Lab.html** in a browser. The page works offline on its own.
The extra material in the kit is for experiments on your Mac.

## First session

1. Select **Start baseline** before opening the labs or guide. Give your first
   answer on 12 short problems. Choose **I’m not sure** when you would be guessing.
   You can pause and return.
2. Pick a topic or let the lab choose a missed skill. Read the explanation,
   then try a new problem. Start with one or two skills if time is tight.
3. Open **Project exercise** after a new case. Write a prediction, test it in
   the matching lab or your project, then save a measured result. Mark the
   check yourself. A useful note might read “I expected repainting to leave the
   roof at 8 m. Repainting kept it at 8 m. Switching to warp shortened it.”
4. Return after 24 hours and again at least six days after that review. Each
   skill has its own schedule starting from its new case. Check **Today** for
   due times. Try new cases from memory before opening your notes.

For a project beyond this course, use the same test. Pick a new example in a
different project, write down what you predict, and check the result a week
later. A correct prediction and a working change give you stronger evidence
than remembering a multiple-choice answer.

## What Progress measures

Every question counts once. **Same skills, new cases** compares each round
against the baseline for just the skills attempted in that round. An unsure
answer counts as a miss. Project checks are self-reported and tracked separately.

For the time estimate, take all skills missed on the baseline that have a day
review. Sum their measured time through that review, including failures, then
divide by how many of those day problems you got right. For example, 12 minutes
across four initial misses with three successful day reviews gives 4 minutes per
success. Week results show whether you can apply the idea again. The lab waits
for three matched misses, at least one success and a minute of measured time.
Those are display thresholds. A small sample can still vary widely.

The clock runs on questions and worked examples. It pauses on hidden pages and
after about 90 seconds without interaction. Labs, outside work, project notes and
guide reading are excluded. The number describes these particular timed tasks.
Questions can differ in difficulty, guesses can be right and prior experience
matters. You cannot infer a general learning ceiling or a causal effect from this.

The design draws on [retrieval practice in vocabulary learning](https://pubmed.ncbi.nlm.nih.gov/18276894/)
and a [review of distributed practice](https://pubmed.ncbi.nlm.nih.gov/16719566/).
The intervals here are starting points chosen for this kit.

## Your files

The browser stores answers, time, focus and notes locally where available.
Use **Progress → Export backup** before closing a session in private browsing,
moving the page or changing browsers. Keep one copy of the page open at a time.
Use **Restore backup** to move your record. Confirming replaces the current
record. Treat the JSON as private. Slider settings and simulated lab trials
reset when you leave a lab. Record important results in the project notes.

The built-in field guide includes selected Nanochat repository excerpts as plain
text with paths and line numbers. The excerpts describe the project at build
time. Some commands and links refer to the full repository. The kit contains
no personal training examples, model weights or account credentials.

## Extra experiments

The core browser labs need no installation. From the extracted kit directory,
use the following optional exercises.

**Seraph.** This one requires Python 3.11+ and NumPy. Run it in an environment
where NumPy is already installed, such as the project's virtual environment.

```sh
python3 - <<'PY'
from math import dist
from fold_geometry import corners

for bend in (0, 4, 8):
    for rigid in (True, False):
        p = corners(82, bend, 6, 20, rigid)
        width = dist(p[2], p[3])
        print(bend, rigid, round(width, 6))
        if rigid:
            assert abs(width - 6) < 1e-9
PY
```

**Shared clock and cache.** A kit built with `--native` includes a local build
of Tiny Machine in `machine/dist` for the build machine’s OS and architecture.
On the matching Mac, predict the next outputs and run the examples below.
The browser labs also let you explore both rules without the executables.

```sh
machine/dist/fold < machine/examples/fold.jsonl
printf '%s\n' '{"op":"tick"}' '{"op":"tick"}' '{"op":"tick"}' | machine/dist/tiny-machine --program machine/dist/clock.tsm
```

The first clock outputs are 0, 1, 1 and 2. In the fold stream, try editing
paint without changing geometry. Then change the height and restore it before
a tick. [Tiny Machine](machine/README.md) explains the rules.

## Rebuild from the Nanochat repository

From a Git checkout with Python 3.11+, run `python3 learn/build.py` for the
portable page and source exercises. To add the native exercises, first run
`make -C machine all` with the Rust toolchain available, then
`python3 learn/build.py --native`. Files go in `out-learning/`. The build checks
the standalone page, archive and expanded files together against one decimal GB.
The browser, OS, developer tools and your own backups are outside that payload.
The builder uses an allowlist of project material. It never scans personal data folders.
