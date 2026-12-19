"""Does each model load and generate in the installed mlx-lm? `uv run python evals/smoke_models.py id ...`"""

import sys
import time

from mlx_lm import generate, load

for m in sys.argv[1:]:
    t0 = time.time()
    try:
        model, tok = load(m)
        msgs = [{"role": "user", "content": "In one sentence, what does a Godot RigidBody3D do?"}]
        try:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except TypeError:
            prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        out = generate(model, tok, prompt=prompt, max_tokens=60)
        print(f"OK   {m}  ({time.time() - t0:.0f}s)  {out.strip()[:160]!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {m}  ({time.time() - t0:.0f}s)  {type(e).__name__}: {str(e)[:200]}", flush=True)
