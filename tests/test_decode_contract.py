"""A cached decoder must match the uncached model after every append.

The trace is (initial prompt, subsequent token IDs). Replay uses fixed weights
and teacher-forced tokens so an early sampling difference cannot hide an error.
"""

import random

import pytest
import torch

from model import GPT, GPTConfig, KVCache


@torch.no_grad()
def mismatch(model, prompt, tail):
    width = model.cfg.block_size
    cache = KVCache(width)
    ids = torch.tensor([prompt + tail])
    for stop in range(len(prompt), ids.shape[1] + 1):
        prefix = ids[:, :stop]
        reference, _ = model(prefix[:, -width:])
        actual = model.decode_logits(prefix[:, -cache.input_length:], cache)
        try:
            torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
        except AssertionError as exc:
            return f"prefix length {stop}: {exc}"
    return None


def shrink(fails, prompt, tail):
    """Delete one token at a time while retaining the failure and a nonempty prompt."""
    trace = [prompt, tail]
    while True:
        for i, part in enumerate(trace):
            if i == 0 and len(part) == 1:
                continue
            for j in range(len(part)):
                candidate = trace.copy()
                candidate[i] = part[:j] + part[j+1:]
                if fails(*candidate):
                    trace = candidate
                    break
            else:
                continue
            break
        else:
            return tuple(trace)


@pytest.mark.parametrize("seed", range(16))
def test_cached_decode_contract(seed):
    rng = random.Random(seed)
    width = rng.randint(3, 12)
    cfg = GPTConfig(n_layer=2, n_head=4, n_embd=16, vocab_size=19, block_size=width,
                    n_kv_head=rng.choice([0, 1, 2]), qk_norm=bool(seed % 2),
                    recur="0-1x2" if seed % 3 == 0 else "", softcap=5 if seed % 4 == 0 else 0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = GPT(cfg).eval()
    tokens = rng.choices(range(cfg.vocab_size), k=width + 4)
    start = rng.choice([1, width - 1, width, width + 1])
    prompt, tail = tokens[:start], tokens[start:]
    if mismatch(model, prompt, tail):
        prompt, tail = shrink(lambda p, t: mismatch(model, p, t), prompt, tail)
        pytest.fail(f"{seed=}, {prompt=}, {tail=}\n{mismatch(model, prompt, tail)}")


def test_shrinker_keeps_the_trigger():
    # A simulated bug that appears only when an append crosses the window boundary.
    def overflow(prompt, tail):
        return len(prompt) <= 4 < len(prompt) + len(tail) and 7 in tail

    p, t = shrink(overflow, [0, 1, 2, 3], [4, 5, 6, 7, 8, 9])
    assert overflow(p, t) and len(p) + len(t) == 5
