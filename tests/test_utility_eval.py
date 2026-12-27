import json
from types import SimpleNamespace

import pytest
import torch

import prepare as P
from project_reader import Library
from reader_server import Reader
import utility_eval as suite


def test_golds_and_separate_development_set():
    jobs = suite.tasks("project")
    previous = json.loads((suite.ROOT / "recipebook/guide_questions.json").read_text())
    assert len(jobs) == 24 and sum(t["source"] is None for t in jobs) == 6
    assert not {j["question"] for j in previous} & {j["question"] for j in jobs}
    assert len(suite.tasks("coherence")) == 12
    library = Library.guide()
    for task in jobs:
        if task["source"]:
            assert any(row.source == task["source"] and task["contains"] in " ".join(row.text.split())
                       for row, *_ in library.rows), task["id"]
        else:
            assert task["contains"] is None


def test_blind_scores_require_unchanged_complete_review():
    jobs = suite.tasks("coherence")[:2]
    run = {"rows": [dict(task=j["id"], run=123, text=text) for j, text in zip(jobs, ["Yes", ""])]}
    samples, key = suite.blind_review({"model_a": run}, jobs)
    assert all("model" not in s and "seed" not in s for s in samples)
    ratings = {s["review_id"]: "100" if s["response"] else "000" for s in samples}
    assert suite.score_review(samples, key, ratings)["model_a"] == dict(total=2, coherent=1, relevant=0, success=0)
    with pytest.raises(ValueError, match="each sample"):
        suite.score_review(samples, key, {})
    with pytest.raises(ValueError, match="Invalid"):
        suite.score_review(samples, key, dict.fromkeys(ratings, "111"))
    samples[0]["response"] = "tampered"
    with pytest.raises(ValueError, match="changed"):
        suite.score_review(samples, key, ratings)


def test_visible_answer_omits_nonprose_and_unfinished_spans():
    text = f"{P.THINK}hidden{P.END_THINK}OK{P.TOOL_CALL}payload{P.END_TOOL_CALL}"
    assert suite.visible_answer(text) == "OK"
    assert suite.visible_answer(f"public{P.THINK}private") == "public"
    assert suite.visible_answer(f"yes{P.USER}extra role") == "yes"


def test_channel_mask_is_diagnostic_only():
    class Model:
        def decode_logits(self, x, cache):
            return torch.tensor([[[3., 1., 4., 0.]]])

    reader = Reader.__new__(Reader)
    reader.model, reader.capacity, reader.device = Model(), 100, "cpu"
    reader.tok = SimpleNamespace(encode=lambda _: SimpleNamespace(ids=[3]),
                                 id_to_token=lambda i: [P.END, P.EOT, P.TOOL_CALL, "text"][i],
                                 decode=lambda ids: "")
    reader.stop_ids, reader.nontext_ids = {0, 1, 2}, [2]
    assert reader.draft("test", 16)["stop"] == "tool_call"
    assert reader.draft("test", 16, text_only=True)["stop"] == "end"
    assert reader.draft("test", 16)["stop"] == "tool_call"
