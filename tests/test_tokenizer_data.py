import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as P
import tokenizer_bench as B


def test_sample_is_seeded_order_independent_and_does_not_starve_code():
    groups = {"chat": ["z" * 180_000], "code": [str(n) for n in range(100)], "docs": ["δ" * 70]}
    report = {}
    result = P.tokenizer_sample(groups, 99, 42, report=report)
    assert report["chars"] == {"chat": 33, "code": 33, "docs": 33}
    assert sum(map(len, result)) == 99
    assert P.tokenizer_sample(dict(reversed(groups.items())), 99, 42) == result
    assert P.tokenizer_sample(groups, 99, 43) != result
    assert groups["code"][0] == "0"


def test_quota_redistribution_preserves_unconsumed_tails(tmp_path):
    path = tmp_path / "mixes.toml"
    path.write_text('[base]\ntarget = "chat=5,code=3,docs=2,unused=0"')
    groups = {"chat": ["x"], "code": ["abcdefg"], "docs": ["ζηθικλμ"], "unused": ["ignored"]}
    weights = P.tokenizer_weights(groups, f"@{path}")
    sample = P.tokenizer_samples(groups, 11, weights)
    assert {k: "".join(v) for k, v in sample.items()} == {
        "chat": "x", "code": "abcdef", "docs": "ζηθι", "unused": ""}
    sample = P.tokenizer_samples(groups, 1_000, weights)
    assert sum(len(d) for docs in sample.values() for d in docs) == 15
    assert P.tokenizer_samples(groups, 1, weights)["chat"] == ["x"]
    with pytest.raises(ValueError):
        P.tokenizer_samples(groups, 0, weights)


@pytest.mark.parametrize("spec", ["a=0,b=0", "a=1", "a=1,b=1,other=1", "a=1,a=2,b=3",
                                  "a=-2,b=4", "a=nan,b=1", "a=inf,b=2"])
def test_mix_errors(spec):
    with pytest.raises(ValueError):
        P.tokenizer_weights(["a", "b"], spec)


def test_prepare_excludes_held_out_matches_across_streams(tmp_path, monkeypatch):
    groups = {"chat": ["café", "answer"], "code": ["example", "cafe\u0301", "code"]}
    monkeypatch.setattr(P, "collect", lambda args: (groups, {}))
    monkeypatch.setattr(P.random.Random, "shuffle", lambda self, values: None)
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--no-chat", "--vocab-size", "360", "--out", str(tmp_path)])
    P.main()
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["excluded_train_docs"] == {"chat": 0, "code": 1}
    assert meta["tokenizer_sample"]["chars"] == {"chat": 6, "code": 4}
    assert (tmp_path / "sample_code.txt").read_text() == "code"


def test_benchmark_splits_utf8_cost_and_shared_validation(tmp_path):
    tok = P.train_tokenizer({"chat": ["abc def"]}, 330, 7, 42)
    spans = np.array(tok.encode("🙂" * 20 + "µ🧮" + P.EOT).ids, dtype=np.uint16)
    decoded = list(B.decoded_spans([spans], tok, 1, chunk=2))
    assert "\ufffd" not in "".join(decoded)
    assert sorted("".join(decoded)) == sorted("🙂" * 20 + "µ🧮" + P.EOT)
    pairs = {"train_chat": ["train", "second"], "train_code": ["code"],
             "val_chat": ["code", "🚀", "hello"], "val_code": ["evidence"]}
    for name, texts in pairs.items():
        P.write_tokens(tok, [d + P.EOT for d in texts], tmp_path / f"{name}.bin")
    w = {"chat": .25, "code": .75}
    train, val, excluded = B.load_samples(tmp_path, tok, w, 10000, 1000, 1)
    assert excluded == {"chat": 1, "code": 0}
    assert set(val["chat"]) == {"🚀" + P.EOT, "hello" + P.EOT}
    assert set(train["chat"]) == {"train" + P.EOT, "second" + P.EOT}
    assert B.load_samples(tmp_path, tok, w, 3, 1000, 2)[1] == val
    row = B.score(tok, val, w, 384, 10_600_000)
    assert row["roundtrip_failures"] == 0 and row["nfc_changes"] == 0
    assert row["weighted_chars_per_token"] < row["weighted_bytes_per_token"]
    assert row["emb_params"] == tok.get_vocab_size() * 384
    assert row["weighted_chars_per_token"] == pytest.approx(
        1 / sum(w[g] / s["chars_per_token"] for g, s in row["streams"].items()))
    assert B.score(tok, {"chat": ["e\u0301"]}, {"chat": 1}, 8, 1)["nfc_changes"] == 1


def test_benchmark_rejects_no_disjoint_validation(tmp_path):
    tok = P.train_tokenizer({"chat": ["abc"]}, 330, 3, 1)
    for name in ("train", "val"):
        P.write_tokens(tok, ["abc" + P.EOT], tmp_path / f"{name}_chat.bin")
    with pytest.raises(ValueError, match="disjoint"):
        B.load_samples(tmp_path, tok, {"chat": 1}, 10, 10, 1)
