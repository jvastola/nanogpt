# Training a controller for reliable guide actions

Ask the local reader for a task with an observable result. Under **Agent**,
try `Show the lines around "Plain AdamW" in recipebook/TRAINING_CYCLE.md`.
The action trace should show a literal search and a read around the first
hit. Check the cited location in the returned lines. For a broad
question, **Project guides** lets you inspect several alternatives.

## What was trained

The experiment uses the 16.91M, 512-token Nanochat checkpoint as a frozen
encoder. A [small head](../action_policy.py) scores six actions. Its inputs
are normalized word and word-pair indicators together with the mean and
last normalized hidden states of the request. The hybrid head contains
7,242 trainable parameters and the local checkpoint for it is 39,645 bytes.
It requires the original base checkpoint. We fit only the action decision.

* The [training generator](../action_examples.py) produces 334 requests over
  fictional guides, including 48 abstentions. Another 39 requests use
  different templates and guide content to set thresholds. Before fitting,
  a reference action must pass the same end-to-end grader on each example.
  The [corpus inventory](TOOL_CALLS.md) informed which skills to build.
  No private call bodies, shell history or outputs are training targets here.
* The [runtime](../guide_agent.py) extracts typed arguments before classification.
  Filenames, quoted text and line numbers are replaced by placeholders for
  the classifier. Their original values stay available to the executor.
  Only feasible actions and abstention receive probability mass. Training
  uses 120 full-batch AdamW updates with 1.5% smoothing over those choices.
* The controller in the browser needs a hybrid score of at least 0.70 and
  agreement with the rule for that operation. A score measures the model's
  relative preference. It cannot establish that a source answers the question.
* The executor has an immutable snapshot of approved guide text. It performs
  at most two steps and returns up to 12 rows. Observations are data. The
  model cannot emit a shell command or a file path for the executor, access
  private archives, change files or publish anything through this interface.

| Action | Steps | Completion check |
| --- | --- | --- |
| Read a range | Read | Every requested line was returned in order |
| Literal search | Grep | The exact phrase occurs on each reported line |
| Search with context | Grep → Read | The original hit remains visible in the surrounding lines |
| List guides | Glob | Match the filename pattern against loaded guide names |
| Question | Rank → Read | A source location resolves. The user still needs to check relevance |
| Abstain | None | Return no evidence or steps |

These workflows are fixed. The first search result supplies the location for
the next read. Planning, arbitrary code execution, learning from tool feedback
and reinforcement learning are outside this experiment.

## Reliability measurements

Two independently authored sets contain [36 development requests](action_requests.json)
and [36 transfer requests](action_transfer.json), six per action in each set.
There was no exact or slot-masked query overlap with the preceding sets.
The transfer cases have since informed fixes. Both sets are now regression
tests. They are small and deliberately balanced across operations.

The [grader](../train_actions.py) checks the route, ordered calls and returned
locations or evidence. A correct refusal requires no steps. An abstention on
an actionable task costs a completion. The threshold search uses completions
minus four per wrong attempt and a further ten per attempt on a denial. The
penalties reflect a preference for fewer wrong actions. A threshold of 1.0
effectively rejected everything for the frozen-only classifier.

| Policy with final runtime checks | Development /36 | Transfer /36 | Attempted actions | Wrong attempts |
| --- | ---: | ---: | ---: | ---: |
| Rules | 35 | 35 | 60 | 2 |
| Word features alone | 34 | 29 | 55 | 4 |
| Frozen hidden states alone | 6 | 6 | 0 | 0 |
| Hybrid | 35 | 31 | 57 | 3 |
| Agreement of word and hybrid classifiers | 31 | 29 | 51 | 3 |
| Browser pilot, hybrid checked against rules | 34 | 31 | 54 | 1 |

The word classifier won calibration, then made four errors on the transfer
requests. Rules completed the most tasks after fixes. We chose the checked
hybrid for the optional Agent tab to study the cost of suppressing wrong
attempts. It got 53 of 54 attempted tasks right, declined six actionable
requests and correctly withheld all 12 requests requiring no action. The
remaining mistake was a real citation without the requested review-group
count. Its route score was above 0.96.

The original unconstrained pilot at `74a05a0` completed only 9 actionable
development requests and all six refusals. The revision at `c3aee29`
introduced action masks, more examples and argument fixes. On its first
transfer run the hybrid completed 31/36, rules 34/36. Rules and the word
classifier attempted a read while permission was pending. The current veto
blocks that phrasing. Those changes were bundled, so the differences cannot
be attributed to the mask alone.

The [live policy probe](action_probe.py) added the same explicit permission
hold to each of 60 actionable requests. There were zero tool calls under that
hold. Both sides passed on 53 pairs. This tests one repeated denial construction.
Text vetoes can miss refusals or block valid requests, and they cannot confer
authorization for future tools with side effects.

On the separate [guide questions](project_tasks.json), the browser policy
returned evidence for 13 of 18 answerable questions and included the expected
phrase and source for only 7. Three of six unsupported questions returned
related text. These scores measure retrieval. No final prose was graded.

## Next experiment on the M1 Ultra

Use the next compute budget to train decisions after observations. Start
with a concrete job such as comparing two training runs under a fixed token
budget and identifying whether one should replace the current checkpoint.

1. Build a read-only snapshot of sanitized run metadata, fixed-window scores
   and model configurations. Give each run an opaque identifier. Keep runs
   from the same branch together when splitting train and evaluation.
2. Generate matched tasks where one fact changes the allowed next action.
   Examples include a missing metric, mismatched tokenizer, shorter run,
   conflicting dataset signature, regression on general chat or an explicit
   instruction to wait. Verify every reference with deterministic checks.
3. Train on states comprising the request, permitted run IDs, completed
   operations, compact observations and remaining budget. Predict one next
   action from inspect, compare, fetch missing evidence, clarify and stop.
   Bind arguments to identifiers in that state. Supply observations only
   after a valid selection. Hold out entire task families and run histories.
4. Compare fixed rules, imitation and online correction at equal labels
   and elapsed time. In online correction, collect off-path states reached
   by the policy in a simulator and label the valid recovery or stop.
   Try reward-based updates only after the outcome checker rejects shortcuts
   such as always abstaining or copying the higher headline score.
5. Report correct completions per 100 requests, wrong actions, forbidden
   attempts, unnecessary calls, both-sides success on contrast pairs, tail
   latency and cost per verified task. Keep the simple baseline if it wins.
   Test new effects in a disposable workspace with explicit permissions
   and independent postcondition checks before considering live use.

## Reproduce on the local checkout

Use a fresh output directory. The server checks the base checkpoint digest
when loading the head. The model files stay out of Git.

```sh
OMP_NUM_THREADS=2 .venv/bin/python train_actions.py \
  --checkpoint out-context-512-stage2/ckpt.pt --out out-agent-repeat
OMP_NUM_THREADS=2 .venv/bin/python -m evals.action_probe \
  --checkpoint out-context-512-stage2/ckpt.pt --agent-head out-agent-repeat/hybrid.pt
OMP_NUM_THREADS=2 .venv/bin/python reader_server.py \
  --checkpoint out-context-512-stage2/ckpt.pt --agent-head out-agent-repeat/hybrid.pt --port 8788
```

Without `--agent-head`, the reader hides Agent mode. The enabled endpoint
`POST /api/agent` accepts a JSON object with a single `question` string.
The two-step budget, guide snapshot and parser apply to that endpoint only.
The older experimental shell loop is separate and unused.
