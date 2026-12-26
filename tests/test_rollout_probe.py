"""Group-level reward accounting, prompt separation and independent sampling."""

import json
from types import SimpleNamespace

import pytest
import torch

import rollout_probe
import sequence_eval
import verified_tasks


def test_probe_scores_full_episodes_and_uses_train_only(monkeypatch):
    cases = list(verified_tasks.cases("train", 12, 1401))
    gold = {r["prompt"]: r["completion"] for case in cases for r in verified_tasks.turns(case)}

    def train_only(split, count, seed):
        assert (split, count, seed) == ("train", 12, 1401)
        return iter(cases)

    monkeypatch.setattr(verified_tasks, "cases", train_only)
    seeds = []

    def make(seed):
        group, attempt = divmod(len(seeds), 3)
        seeds.append(seed)
        # Four groups each with zero, one and three successes.
        success = attempt < (0, 1, 3)[group % 3]

        def reply(prompt, budget):
            assert 1 <= budget <= 3
            if success:
                return sequence_eval.Reply(gold[prompt], 1, "end")
            return sequence_eval.Reply("", budget, "limit")

        return reply

    report = rollout_probe.probe(make, count=12, k=3, max_tokens=3)
    assert report["groups_by_success_count"] == [4, 4, 0, 4]
    assert report["nonconstant_groups"] == 4
    assert report["pass_at_1"] == 16 / 36
    assert report["pass_at_k"] == 8 / 12
    assert report["outcomes"] == {"pass": 16, "limit": 20}
    assert report["generated_tokens"] <= report["token_budget"] == 108
    assert report["required_calls"] == 24
    assert report["correct_calls"] == 12
    assert len(report["by_family"]) == 12
    assert report["by_family"]["follow"]["nonconstant_groups"] == 1
    assert report["by_family"]["follow"]["generated_tokens"] == 9
    assert len(set(seeds)) == len(seeds) == 36
    assert not any(c.instruction in json.dumps(report) for c in cases)


def test_increasing_k_preserves_per_attempt_seeds():
    def collect(k, seed):
        seeds = []

        def make(key):
            seeds.append(key)
            return lambda p, n: sequence_eval.Reply("", n, "invalid_stop")

        result = rollout_probe.probe(make, count=12, k=k, seed=seed)
        assert result["outcomes"] == {"invalid_stop": 12 * k}
        return [seeds[i:i + 2] for i in range(0, len(seeds), k)]

    assert collect(2, 13) == collect(4, 13) != collect(4, 14)


def test_sampling_uses_private_rng_and_categorical_probabilities():
    class Model(torch.nn.Module):
        cfg = SimpleNamespace()

        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([0., 0.5 * torch.log(torch.tensor(3.))]))

        def decode_logits(self, x, cache):
            return self.logits.expand(10000, -1)

    model = Model().eval()
    original = model.logits.detach().clone()
    before = torch.random.get_rng_state()
    with torch.inference_mode():
        def sample(seed):
            policy = rollout_probe.SampledLogits(model, 0.5, seed)
            return policy.decode_logits(None, None).argmax(-1)

        draws = sample(9)
        assert torch.equal(draws, sample(9)) and not torch.equal(draws, sample(10))
        assert draws.float().mean().item() == pytest.approx(.75, abs=.02)
        assert torch.equal(torch.random.get_rng_state(), before)
        assert torch.equal(model.logits, original)
        for bad in (0., float("nan"), float("inf"), -1.):
            with pytest.raises(ValueError):
                rollout_probe.SampledLogits(model, bad, 2)


@pytest.mark.parametrize("kwargs", [{"count": 11}, {"count": 0}, {"max_tokens": 0}, {"k": 1}])
def test_invalid_budgets(kwargs):
    with pytest.raises(ValueError):
        rollout_probe.probe(None, **kwargs)
