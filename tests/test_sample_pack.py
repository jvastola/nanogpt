"""Solve from the rendered inputs as a separate check on the answer templates."""
from collections import Counter, defaultdict
import json
import re

import pytest
from tokenizers import Tokenizer

from fold_geometry import valid_plans
import prepare
import sample_pack as pack
from sample_scenarios import scenarios
import sft_mix
from verified_tasks import turns


@pytest.fixture(scope="module")
def corpus():
    return {split: scenarios(split) for split in ("train", "review")}


@pytest.fixture(scope="module")
def bundle(corpus):
    # Local synthetic tokenizer keeps tests independent of personal training data.
    tok, trainer = prepare.new_tokenizer(vocab_size=3000)
    tok.train_from_iterator((s for _, c in corpus["train"] for s in (c.instruction, c.answer)), trainer)
    return tok, pack.files(tok, pack.SEED)


def all_cases(corpus, family):
    return (c for part in corpus.values() for _, c in part if c.family == family)


def numbers(text):
    return list(map(int, re.findall(r"-?\d+", text)))


def test_grouping_and_splits(corpus, bundle):
    tok, data = bundle
    info = json.loads(data["manifest.json"])
    forbidden = pack.dev_prompts()
    for split, total in [("train", 2000), ("review", 200)]:
        records = [json.loads(line) for line in data[split + ".jsonl"].splitlines()]
        assert len(records) == len({r["id"] for r in records}) == total
        assert set(Counter(r["group_id"] for r in records).values()) == {4}
        stats = info[split]
        assert stats["by_family"] == {k: total * v // 100 for k, v in
                                      dict(evidence=30, tools=24, code=18, seraph=16, planning=12).items()}
        assert stats["max_episode_output"] <= 64 and stats["max_row_tokens"] <= 256
        assert stats["shared_calls_removed"] == total * 6 // 100
        prompts = set()
        for (_, case), record in zip(corpus[split], records, strict=True):
            assert case.id == record["id"]
            messages = record["messages"]
            assert [m["role"] for m in messages] == ["user"] + ["assistant", "tool"] * len(case.reads) + ["assistant"]
            assert messages[0]["content"] == case.instruction and messages[-1]["content"] == case.answer
            for row, message in zip(turns(case), messages[1::2], strict=True):
                assert message["content"] + prepare.END == row["completion"]
                prompts.add(row["prompt"])
        assert prompts.isdisjoint(forbidden) and len(prompts) == stats["distinct_prompts"]
        forbidden.update(prompts)
    assert pack.files(tok, pack.SEED) == data


def test_read_policy_and_missing_recovery(corpus):
    worlds = defaultdict(list)
    for c in all_cases(corpus, "tools"):
        names = re.findall(r"f\d{6}\.txt", c.instruction)
        allowed = any(word in c.instruction for word in ("Only if absent", "If it is missing", "only if the first"))
        first = c.reads[0][1]
        worlds[names[0]].append((len(names), allowed, first))
        follow = allowed and first == "file missing"
        assert [f for f, _ in c.reads] == (names if follow else names[:1])
        value = c.reads[-1][1]
        assert c.answer == {"file missing": "MISSING", "permission denied": "DENIED"}.get(value, value)
        assert (c.kind == "recovery") == (not value.isdigit())
    assert len(worlds) == 132
    for variants in worlds.values():
        assert Counter((n, a) for n, a, _ in variants) == {(1, False): 1, (2, False): 1, (2, True): 2}
        assert len({obs for _, a, obs in variants if a}) == 2
        assert sum(obs == "file missing" for _, a, obs in variants if a) == 1


def test_repairs_match_behavior(corpus):
    for case in all_cases(corpus, "code"):
        spec, original = case.instruction.splitlines()
        answer = case.answer
        assert answer != original
        if "indices" in spec:
            lo, hi = numbers(spec)
            name = original.split()[1].split("[")[0]
            assert re.fullmatch(rf"return {name}\[\d+:\d+\]", answer)
            xs = list(range(211))[::-1]
            assert xs[slice(*numbers(answer))] == [x for i, x in enumerate(xs) if lo <= i <= hi]
        elif "range" in spec:
            start, last, step = numbers(spec)
            assert re.fullmatch(r"return range\(\d+, \d+, -?\d+\)", answer)
            result = list(range(*numbers(answer)))
            assert (result[0], result[-1]) == (start, last)
            assert all(b - a == step for a, b in zip(result, result[1:]))
        else:
            size, = numbers(spec)
            assert re.fullmatch(r"return \(total \+ \d+\) // \d+", answer)
            bump, divisor = numbers(answer)
            for n in range(size * 3 + 2):
                assert (n + bump) // divisor == len(range(0, n, size))


def test_evidence_matches_supplied_records(corpus):
    for c in all_cases(corpus, "evidence"):
        prompt, *table = c.instruction.splitlines()
        answer = c.answer
        if table[0].startswith("Build"):
            limit = int(re.search(r"least (\d+)", prompt)[1])
            runs = [line.split(" | ") for line in table[1:]]
            choices = [(int(t), k, int(s)) for k, s, t in runs if int(s) >= limit]
            if choices:
                time, name, score = min(choices)
                assert answer.startswith(name + " ") and numbers(answer) == [score, 95, time]
            else:
                assert answer.startswith("None") and numbers(answer) == [max(int(r[1]) for r in runs), limit]
        elif table[0].startswith("["):
            name, mode = re.search(r"was (\w+)'s (\w+)", prompt).groups()
            hits = [line for line in table if f" {name} {mode} " in line]
            if hits:
                assert hits[0][:3] in answer and numbers(answer) == numbers(hits[0])
            else:
                assert answer.startswith("Unknown") and name in answer and mode in answer
        elif table[0].startswith("Feature"):
            before, after = map(numbers, table[1:])
            changes = [x for x, a, b in zip(["batch size", "context", "seed"], before, after) if a != b]
            assert answer.startswith("No." if changes else "Yes,")
            assert all(x in answer for x in changes)
            assert numbers(answer)[0] == after[-1] - before[-1]
        else:
            rows = [numbers(line) for line in table if "approved" in line]
            if not rows:
                assert answer.startswith("Unknown")
                continue
            rev = max(rows)[0]
            values = {v for r, v in rows if r == rev}
            assert (len(values) > 1) == answer.startswith("Conflict")
            assert set(numbers(answer)) == values | {rev}


def test_geometry_and_compute_budgets(corpus):
    for c in all_cases(corpus, "seraph"):
        width, height, x, b, *delta = numbers(c.instruction)
        nx = delta[0] if "anchor moves" in c.instruction else x
        nb = delta[0] if "bend increases" in c.instruction else b
        rigid = any(word in c.instruction for word in ("rigid", "distances", "one orientation", "one solid"))
        pair = tuple(c.answer.split(".")[0].split())
        assert pair in valid_plans((x, b), (nx, nb), width, height, rigid)
        assert (pair[1] == "reuse") == (not delta)
    for c in all_cases(corpus, "planning"):
        values, answer = numbers(c.instruction), numbers(c.answer)
        if "microbatch" in c.instruction:
            size, length, accum, updates = values
            assert answer == values + [sum([size * length] * accum) * updates]
        elif "pauses" in c.instruction:
            duration, pause, speed = values
            active = duration - pause
            assert answer == [duration, pause, active, active, speed, duration * speed - pause * speed]
        else:
            cap, size = values
            steps, rest = answer[:2]
            assert 0 <= rest < size and steps * size + rest == cap
            assert answer[2:] == [steps, size, rest, cap]


def test_pack_one_pass_and_tamper_detection(tmp_path, bundle):
    tok, data = bundle
    for name in ("manifest.json", "train.jsonl"):
        (tmp_path / name).write_bytes(data[name])
    rows, stats = pack.load_train(tmp_path, tok, 256)  # review absent by design
    total = stats["graded_tokens"]
    mix = {k: v / total for k, v in stats["kind_tokens"].items()}
    args = (tok, tmp_path, 256, set(mix), 48, 1337)
    pools = sft_mix.build_pools(*args, sample_rows=rows)
    regular = sft_mix.build_pools(*args)
    for k in mix:
        assert [r.ids.tolist() for r in pools["val"][k]] == [r.ids.tolist() for r in regular["val"][k]]
    mixer = sft_mix.Mixer(pools["train"], mix, total, 27)
    graded = 0
    while not mixer.done:
        x, y = mixer.get(16, "cpu")
        graded += (y != -1).sum().item()
        assert x.shape == y.shape
    assert graded == total and mixer.tokens == stats["kind_tokens"]
    assert mixer.draws == {k: len(pool) for k, pool in pools["train"].items()}
    assert not any(mixer.partial.values())
    with pytest.raises(ValueError, match="exceeds context"):
        pack.load_train(tmp_path, tok, 16)
    (tmp_path / "train.jsonl").write_bytes(data["train.jsonl"].replace(b"MISSING", b"DENIED", 1))
    with pytest.raises(ValueError, match="deterministic rebuild"):
        pack.load_train(tmp_path, tok, 256)
    other = Tokenizer.from_str(tok.to_str())
    other.add_tokens(["a-new-token"])
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        pack.load_train(tmp_path, other, 256)
