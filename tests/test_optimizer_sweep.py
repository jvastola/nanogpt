import json
import shlex

import pytest

import ablate
import optim
import optimizer_sweep as sweep
import train
from model import GPT, GPTConfig


def resolved(base, arm):
    return train.parse_args(shlex.split(base["flags"] + " " + arm["flags"]))


def finish(path, best):
    base, arms = ablate.load_plan(path)
    records = []
    for i, arm in enumerate(arms):
        args = resolved(base, arm)
        assert arm["seeds"] == 2 and arm["seed_start"] == 0
        assert args.optimizer == path.stem and args.emb_weight_decay == args.weight_decay == 0.1
        assert args.min_lr == pytest.approx(args.lr / 10)
        assert args.qk_norm and args.mlp == "relu2" and args.softcap == 15 and args.dropout == 0
        assert args.eval_every == args.max_iters == 1200 and args.warmup == 100
        assert args.strict_mix and args.schedule == "wsd" and args.warmdown == 0.65
        key = ablate.run_id(base["flags"] + " " + arm["flags"], 120, False)
        for seed in (0, 1):
            records.append(json.dumps(dict(name=arm["name"], seed=seed, host="m1", device="mps",
                                           resolved={"seed": 1337 + seed}, run_id=key,
                                           score_clean=1 + abs(i - best) * 0.1 + seed * 0.02)))
    result = path.with_suffix("") / "results-test.jsonl"
    result.parent.mkdir()
    result.write_text("\n".join(records) + "\n")
    return result


def test_two_sweeps_then_fresh_pairs(tmp_path):
    flags = sweep.shared("tiny", tmp_path / "spaces in path", 32, 1, 4915200, 409600)

    def plan(stage):
        return sweep.write_plan(stage, tmp_path, flags)

    with pytest.raises(ValueError, match="finish all"):
        plan("muon")
    logs = finish(plan("adamw"), 1)
    before = logs.read_text()
    logs.write_text(before + before)
    with pytest.raises(ValueError, match="duplicate"):
        plan("muon")
    first, rest = before.split("\n", 1)
    logs.write_text(json.dumps({**json.loads(first), "score_clean": float("nan")}) + "\n" + rest)
    with pytest.raises(ValueError, match="invalid"):
        plan("muon")
    logs.write_text(before)
    with pytest.raises(ValueError, match="incompatible"):
        sweep.write_plan("muon", tmp_path, flags + " --lr 0.011 --weight-decay 0.3")
    finish(plan("muon"), 3)
    base, arms = ablate.load_plan(plan("confirm"))
    assert [(a["seed_start"], a["seeds"]) for a in arms] == [(2, 3)] * 2
    adam, muon = [resolved(base, arm) for arm in arms]
    assert adam.lr == muon.lr == 0.001 and muon.muon_lr == 0.04
    assert arms[1]["compare"] == arms[0]["name"]
    for stage, count in [("settings", 14), ("ablate", 6)]:
        base, arms = ablate.load_plan(plan(stage))
        assert len(arms) == count
        by = {arm["name"]: vars(resolved(base, arm)) for arm in arms}
        for arm in arms:
            if "compare" in arm:
                left, right = by[arm["name"]], by[arm["compare"]]
                assert sum(left[k] != right[k] for k in left) == 1
    with pytest.raises(ValueError, match="differs"):
        sweep.write_plan("adamw", tmp_path, flags + " --dropout 0.1")


def test_match_tokens_across_batches(tmp_path):
    for batch, accum in [(32, 1), (16, 2), (32, 2)]:
        flags = sweep.shared("small", tmp_path, batch, accum, 4915200, 409600)
        args = train.parse_args(shlex.split(flags))
        size = args.block_size * args.batch_size * args.grad_accum
        assert size * args.max_iters == 4915200
        assert size * args.warmup == 409600
    with pytest.raises(ValueError, match="multiples"):
        sweep.shared("small", tmp_path, 32, 1, 4915201, 409600)


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
@pytest.mark.parametrize("multiplier", [0.5, 1.0, 2.0])
def test_embedding_decay_held_fixed(optimizer, multiplier):
    model = GPT(GPTConfig(n_layer=1, n_embd=8, n_head=2, vocab_size=33))
    opt = optim.build(model, optimizer, 0.002, 0.2, emb_lr_mult=multiplier, emb_weight_decay=0.1)
    params = [(p, g) for g in opt.param_groups for p in g["params"]]
    assert len(params) == len(list(model.parameters())) == len(set(id(p) for p, g in params))
    for p, group in params:
        if p is model.lm_head.weight:
            assert group["weight_decay"] == 0.1 and group["base_lr"] == multiplier * 0.002
        elif p.ndim == 2:
            assert group["weight_decay"] == 0.2
            assert group["base_lr"] == (0.02 if optimizer == "muon" else 0.002)
        else:
            assert group["weight_decay"] == 0
