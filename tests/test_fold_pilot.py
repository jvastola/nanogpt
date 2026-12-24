"""Exercise the synthetic data, scoring protocol and masking without personal weights."""

from collections import Counter
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

import fold_pilot as pilot
from prepare import ASSISTANT, END, EOT, USER
from sft import build_sft_stream


def test_held_out_scenes_and_matched_counterfactuals():
    seen = set()
    for split in pilot.WIDTHS:
        rows = pilot.examples(split, 12, seed=17)
        varied = pilot.examples(split, 12, seed=17, diverse=True)
        if split == "train":
            assert rows != varied
            assert [dict(r, prompt=None) for r in rows] == [dict(r, prompt=None) for r in varied]
        else:
            assert rows == varied
        scenes = {r["scene"] for r in rows}
        assert len(scenes) == 12 and not scenes.intersection(seen)
        seen.update(scenes)
        for scene in scenes:
            group = [r for r in rows if r["scene"] == scene]
            assert Counter(r["answer"] for r in group) == dict.fromkeys(pilot.PLANS, 2)
            for r in group:
                method, cache = r["answer"].split()
                assert (method == "frame") == r["rigid"]
                assert (cache == "reuse") == (r["change"] in ("paint", "lighting"))
    with pytest.raises(ValueError, match="unique plan"):
        pilot.best_plan((40, 0), (40, 0), 6, 8, True)


def tokenizer():
    vocab = [USER, ASSISTANT, END, EOT, "frame", "warp", "reuse", "refresh", "alpha", "?"]
    tok = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens([USER, ASSISTANT, END, EOT])
    return tok


def test_only_assistant_answers_are_graded(tmp_path):
    tok = tokenizer()
    source = tmp_path / "base.pt"
    torch.save(dict(config={"block_size": 256}, tokenizer=tok.to_str()), source)
    data = tmp_path / "data"
    pilot.build(source, data, 17)
    assert sorted(p.name for p in data.glob("*.bin")) == ["train_chat.bin", "val_chat.bin"]
    sp = {s: tok.token_to_id(s) for s in (USER, ASSISTANT, END, EOT)}
    raw = np.fromfile(data / "train_chat.bin", dtype=np.uint16)
    ids, mask, spans = build_sft_stream(raw, sp, "assistant", 0)
    assert len(spans) == 1024 and mask.sum() == 3 * len(spans)
    assert set(ids[mask == 1]) == {tok.token_to_id(t) for t in ("frame", "warp", "reuse", "refresh", END)}
    with pytest.raises(FileExistsError):
        pilot.build(source, data, 17)


def test_greedy_and_ranked_read_different_length_prompts():
    tok = tokenizer()
    n = tok.get_vocab_size()
    transition = torch.full((n,), tok.token_to_id(END))
    for source, target in [(ASSISTANT, "frame"), ("frame", "reuse"), ("warp", "refresh")]:
        transition[tok.token_to_id(source)] = tok.token_to_id(target)

    def hidden(x):
        # Select the next token at the assistant marker from a detail in the prompt.
        next_token = transition[x]
        flag = (x == tok.token_to_id("alpha")).cumsum(dim=1) > 0
        next_token[flag & (x == tok.token_to_id(ASSISTANT))] = tok.token_to_id("warp")
        return torch.nn.functional.one_hot(next_token, n).float() * 10

    model = SimpleNamespace(cfg=SimpleNamespace(block_size=32, vocab_size=n), hidden=hidden, head=lambda x: x)
    prompts = ["a small test", "alpha"] * 9
    answers = pilot.predict(model, tok, prompts, "cpu")
    assert answers["greedy"] == answers["ranked"] == ["frame reuse", "warp refresh"] * 9
    transition[tok.token_to_id("reuse")] = tok.token_to_id("reuse")
    assert pilot.predict(model, tok, prompts[:1], "cpu")["greedy"] == [None]


def test_metrics_distinguish_stale_and_wasteful_cache_use():
    rows = [dict(scene=str(i // 2), answer=a) for i, a in enumerate(pilot.PLANS)]
    scores = pilot.metrics(rows, ["frame refresh", "frame reuse", None, "warp refresh"])
    assert scores["method"] == 3 and scores["cache"] == scores["exact"] == 1
    assert scores["invalid"] == scores["stale_reuse"] == scores["unnecessary_refresh"] == 1
    assert scores["refresh_required"] == 2 and scores["perfect_scenes"] == 0


def test_values_probe_exposes_only_readings():
    for row in pilot.examples("challenge", 4, seed=17):
        text = pilot.values_prompt(row)
        assert "changed" not in text
        readings = re.findall(r"(\w+) (\d+) -> (\d+)\.", text)
        assert [name for name, _, _ in readings] == list(pilot.CHANGES)
        assert [name for name, a, b in readings if a != b] == [row["change"]]
