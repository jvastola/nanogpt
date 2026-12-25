# A bounded tool-use pilot

The 16.91M v3 checkpoint is a language model trained on chat and code. A small
experiment asks if it can learn when to call a tool, follow a returned filename,
copy the result and stop. All files in this experiment are entries in a Python
dictionary. No generated command reaches a shell, a real file or a network.

## Protocol

[The generator](../agent_pilot.py) builds 512 demonstrations of each task type
for training and 64 per type for validation. It excludes exact prompts from both
evaluation splits and keeps validation prompts out of training. The model sees the
answer to a lookup only in simulated tool output. [Assistant SFT](../sft.py)
grades the call, the assistant response and their stop markers. The train stream
has 103,936 tokens with 36,864 supervised targets in 3,072 assistant turns.

[The evaluator](../agent_tasks.py) uses greedy decoding and a maximum of 48 new
tokens per assistant turn. Each development condition uses the same 24 tasks.
The final test split was reserved. Every required read must occur in order and
the final response must match the six-digit code and terminate correctly.

| Kind | Required behavior |
|---|---|
| Direct | Return the given code without making a tool call. |
| Lookup | Read the named file exactly once and return its code. |
| Follow | Read the index and then the file named by the index. Return the second result. |

The paraphrase check changes instructions while preserving files and tool syntax.
The decoy check adds an irrelevant filename before or after the instruction,
balanced within each task type. It was designed after inspecting the initial
development results. Treat all three conditions as development evidence.

## Results on one M1

Both SFT runs start independently from iteration 10,000 of the same v3 base.
The original checkpoint is unchanged. Both use seed 17, 180 updates of 8 × 256
tokens and a 15-update warmup. The lower LR run was a follow-up chosen after
seeing the first run's regression.

| Peak LR | Familiar wording | Reworded | Irrelevant filename | Clean chat BPC | Clean reply BPC |
|---|---:|---:|---:|---:|---:|
| Base | 0/24 | 0/24 | 0/24 | 0.7212 | 0.8480 |
| 0.0003 | 24/24 | 24/24 | 14/24 | 1.0126 | 1.1064 |
| 0.0001 | 24/24 | 24/24 | 9/24 | 0.8047 | 0.9323 |

The higher LR pilot passed 6/8 direct, 4/8 lookup and 4/8 follow cases with
decoys. Its errors were two wrong answers and eight wrong files. The lower LR
pilot had a smaller increase in chat loss, but passed 8/8 direct, 0/8 lookup
and 1/8 follow with decoys. All fifteen failures chose the wrong file.
Both runs selected update 180 on synthetic validation loss. The base failed
the ordinary cases with eight invalid responses and sixteen limits. The chat
comparison scored the same 64 fixed v3 validation windows at context 256,
excluding 11 exact suffix overlaps. The reply comparison has 2,616 clean
assistant and call tokens. Lower BPC is better. This is a language-model
retention check, with no human assessment of generated chat answers.

**Keep the pilots separate from chat.** One seed and three scripted task types
give no evidence for autonomous repository work. Next, mix in reviewed general
replies and fresh tasks with distracting filenames, missing files, reordered
instructions and ambiguous references. Include expected abstentions. Match
supervised tokens, keep the current development cases out of training, and test
new task families before considering a replacement checkpoint.

## Reproduce

For a rule-based reference, [Tiny Machine](../machine/README.md#nanochat-integration)
implements the supported instruction forms as a state machine. Use the same development
episodes and record its results separately from the trained checkpoints.

Use a v3 checkpoint with embedded tokenizer. Choose new output directories for
each run. The data builder refuses to overwrite a directory.

```bash
base=out-v3-remote
python agent_pilot.py --init "$base/ckpt.pt" --data data-agent-pilot
python sft.py --init "$base/ckpt.pt" --data data-agent-pilot --target assistant \
  --out out-agent-pilot --batch-size 8 --max-iters 180 --warmup 15 \
  --eval-every 60 --eval-iters 4 --lr 0.0003 --min-lr 0.00003 --masked-head --device mps --seed 17
python sft.py --init "$base/ckpt.pt" --data data-agent-pilot --target assistant \
  --out out-agent-pilot-low --batch-size 8 --max-iters 180 --warmup 15 \
  --eval-every 60 --eval-iters 4 --lr 0.0001 --min-lr 0.00001 --masked-head --device mps --seed 17
for out in "$base" out-agent-pilot out-agent-pilot-low; do
  python agent_tasks.py --out "$out" --split dev --per-kind 8
  python agent_tasks.py --out "$out" --split dev --per-kind 8 --paraphrase
  python agent_tasks.py --out "$out" --split dev --per-kind 8 --decoy
done
```

For the retention comparison set `data` to the original v3 validation directory.
Only aggregate scores are printed.

```python
from ablate import evaluate_model
from chat import load
from tokenizers import Tokenizer

data = "data-v3"
for out in ("out-v3-remote", "out-agent-pilot", "out-agent-pilot-low"):
    model, tok, checkpoint = load(out, data, "mps")
    assert tok.get_vocab() == Tokenizer.from_file(data + "/tokenizer.json").get_vocab()
    scores = evaluate_model(model, data, ["chat"], 64, "mps", batch_size=8)
    print(out, checkpoint["iter"], scores)
```
