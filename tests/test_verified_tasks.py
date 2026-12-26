"""Check the actual targets, split invariants and strict generated episode scoring."""

from collections import Counter
import re
from types import SimpleNamespace

import pytest
import torch

import prepare as P
import sequence_eval as scoring
import verified_tasks as tasks


def test_rows_are_unique_and_prefix_stable_even_across_split_seeds():
    seen_ids, seen_prompts, seen_files = set(), set(), set()
    for split, seed in zip(tasks.SPLITS, (1, 2, 3)):
        rows = list(tasks.examples(split, 384, seed))
        assert rows[:73] == list(tasks.examples(split, 73, seed))
        assert Counter(r["kind"] for r in rows) == {"answer": 128, "action": 128, "recovery": 128}
        assert {r["family"] for r in rows} == set(tasks.ALL)
        files = set()
        for row in rows:
            assert row["id"] not in seen_ids and row["prompt"] not in seen_prompts
            seen_ids.add(row["id"])
            seen_prompts.add(row["prompt"])
            files.update(re.findall(r"f\d+\.txt", row["prompt"]))
            assert row["prompt"].endswith(P.ASSISTANT + "\n")
            assert row["completion"].endswith(P.END)
            assert bool(scoring.CALL.fullmatch(row["completion"])) == (row["kind"] == "action")
            assert P.TOOL not in row["completion"]
        assert files.isdisjoint(seen_files)
        seen_files.update(files)
    with pytest.raises(ValueError):
        list(tasks.examples("valid", 32))
    with pytest.raises(ValueError):
        list(tasks.cases("dev", tasks.MAX_COUNT + 1))


def test_reference_targets_and_visible_tool_evidence():
    for case in tasks.cases("train", 120):
        text = case.instruction
        rows = list(tasks.turns(case))
        assert len(rows) == len(case.reads) + 1
        for i, (source, value) in enumerate(case.reads):
            assert source in rows[i]["prompt"]
            assert value not in rows[i]["prompt"] or value in {"file missing", "permission denied"}
            prefix = rows[i]["prompt"] + rows[i]["completion"]
            assert rows[i+1]["prompt"] == f"{prefix}\n{P.TOOL}\n{value}{P.END}\n{P.ASSISTANT}\n"
        if case.family == "sort":
            original = list(map(int, re.findall(r"-?\d+", text)))
            result = list(map(int, case.answer.split(",")))
            assert Counter(original) == Counter(result)
            assert all(a <= b for a, b in zip(result, result[1:]))
        elif case.family == "slice":
            line = text.splitlines()[-1]
            name, lo, hi = re.fullmatch(r"return (row\d+)\[(\d+):(\d+)\]", line).groups()
            assert case.answer == f"return {name}[{lo}:{int(hi)+1}]"
        elif case.family == "fold":
            method = "frame" if "rigid" in text or "edge lengths" in text else "warp"
            action = "reuse" if "paint" in text or "lighting" in text else "refresh"
            assert case.answer == f"{method} {action}"
        elif case.family in ("agreement", "conflict"):
            a, b = re.search(r"A=(\d+), B=(\d+)", text).groups()
            assert case.answer == (a if a == b else "CONFLICT")
        elif case.family == "unspecified":
            assert not case.reads and case.answer == "NEED_FILE"
        elif case.family in ("missing", "denied"):
            assert ("MISSING" if case.reads[0][1] == "file missing" else "DENIED") == case.answer
        else:
            assert case.answer == case.reads[-1][1]
            if case.family == "follow":
                assert case.reads[0][1] == case.reads[1][0]
            if case.family == "retry":
                assert case.reads[0][1] == "file missing"
            if case.family == "decoy":
                assert "Ignore " + case.reads[0][0] not in text


def test_full_sequences_need_all_evidence_and_share_a_budget():
    gold = {r["prompt"]: r["completion"] for c in tasks.cases("dev", 24) for r in tasks.turns(c)}
    def reply(prompt, budget):
        assert budget >= 1
        return scoring.Reply(gold[prompt], 1, "end")

    full = scoring.evaluate(reply, count=24, max_tokens=3)
    assert full["passed"] == 24
    assert full["correct_calls"] == full["required_calls"] == 16
    assert full["generated_tokens"] == full["turns"] == full["stopped_turns"] == 40
    limited = scoring.evaluate(reply, count=24, max_tokens=2)
    assert limited["cases_sha256"] == full["cases_sha256"]
    assert limited["outcomes"] == {"limit": 4, "pass": 20}
    with pytest.raises(ValueError):
        scoring.evaluate(reply, split="train")


def test_wrong_call_or_guessed_answer_never_reveals_evidence():
    case = next(c for c in tasks.cases("dev", 12) if c.family == "follow")
    first = next(tasks.turns(case))
    for text, outcome in [
        (case.answer + P.END, "missing_evidence"),
        (first["completion"].replace(case.reads[0][0], case.reads[1][0]), "wrong_file"),
        (first["completion"].replace("cat ", "cat ../"), "invalid_call"),
        (first["completion"] + "trailing", "invalid_stop"),
        (first["completion"].removesuffix(P.END), "invalid_stop"),
    ]:
        def reply(prompt, budget):
            assert prompt == first["prompt"]
            return scoring.Reply(text, 1, "end")
        assert scoring.episode(case, reply, 32)[0] == outcome
    extra = next(tasks.cases("dev", 1))
    policy = lambda *_: scoring.Reply(first["completion"], 1, "end")
    assert scoring.episode(extra, policy, 32)[0] == "extra_call"


def test_greedy_distinguishes_special_stops_and_never_crops_context():
    vocab = P.SPECIAL_TOKENS + ["x", "y", "fake"]
    class Scripted(torch.nn.Module):
        cfg = SimpleNamespace(block_size=4, vocab_size=len(vocab))

        def decode_logits(self, x, cache):
            logits = torch.zeros(1, 1, len(vocab))
            logits[0, 0, next(self.script)] = 1
            return logits

    tok = SimpleNamespace(token_to_id=vocab.index, get_vocab_size=lambda: len(vocab),
                          encode=lambda s: SimpleNamespace(ids=[vocab.index(s)] if s in vocab else [0]*len(s)),
                          decode=lambda ids, **_: "".join(vocab[i] for i in ids).replace("fake", P.TOOL_CALL))
    model = Scripted().eval()
    model.device_marker = torch.nn.Parameter(torch.zeros(1))
    reply = scoring.greedy_policy(model, tok)
    for text, output, budget, status in [
        ("aa", ["x", P.END], 2, "end"),
        ("aa", ["y", P.EOT], 2, "invalid_stop"),
        ("aa", ["fake", P.END], 2, "invalid_marker"),
        ("aa", ["x"], 1, "limit"),
        ("aaaa", ["x"], 2, "context"),
        ("aaaaa", [], 2, "context"),
    ]:
        model.script = iter(map(vocab.index, output))
        got = reply(text, budget)
        assert got.status == status
        assert got.tokens == len(output)
        if status == "end":
            assert got.text == "x" + P.END


def test_dev_fixture_is_frozen_and_policy_cannot_claim_success():
    def failed(prompt, budget):
        return scoring.Reply("", budget, "limit")

    scores = scoring.evaluate(failed)
    assert scores["cases_sha256"] == "795e855f93048abbbd3d35d89d4d657d619f98990de5ac2c78b2675011a0f20d"
    assert scores["passed"] == 0
    with pytest.raises(ValueError, match="stop reason"):
        scoring.evaluate(lambda *_: scoring.Reply("", 1, "pass"))
