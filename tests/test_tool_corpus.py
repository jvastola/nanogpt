import hashlib
from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

from evals import reader_calls
import prepare as P
from sequence_eval import Reply
import tool_corpus as corpus
import train


@pytest.fixture(scope="module")
def tok():
    tokenizer, trainer = P.new_tokenizer(vocab_size=512)
    tokenizer.train_from_iterator(["simple token training"], trainer)
    return tokenizer


def scan(tok, text, **options):
    ledger = StringIO()
    ids = np.array(tok.encode(text).ids, dtype=np.uint16)
    report = corpus.inventory(ids, tok, ledger=ledger, chunk=2, **options)
    return report, [json.loads(r) for r in ledger.getvalue().splitlines()]


def test_inventory_boundaries_redaction_and_literal_filter(tok):
    text = P.format_conversation([
        ("user", "SECRET_question"), ("thinking", "SECRET_trace"),
        ("tool_call", "exec_command\ncmd: rg needle | head\nSECRET_key: SECRET_arg"),
        ("tool_result", "SECRET_result"),
        ("tool_call", "mcp__SECRET_tool\ninput: SECRET_input"), ("tool_result", P.clip_middle("x" * 500, 40)),
        ("assistant", "SECRET_answer"), ("tool_call", "Read\nfile_path: SECRET_path")])
    report, rows = scan(tok, text, selection=(1024, np.array([True])))
    assert "SECRET" not in json.dumps([report, rows])
    assert report["results"] == {"single": 1, "clipped": 1, "missing": 1}
    assert report["boundaries"]["starts"] == report["totals"]["calls"] == len(rows) == 3
    assert report["totals"]["sampled_continuation"] == 2
    assert report["distinct_continuation_blocks"] == 1
    assert rows[0]["keys"] == ["cmd"] and rows[0]["signals"] == ["read", "search"]
    assert rows[1]["tool"] == "mcp_001" and rows[2]["syntax"] == "Read"
    for query, hits in [("SECRET_result", 0), ("SECRET_question", 0), ("SECRET_tool", 1), (".*", 0)]:
        subset, matches = scan(tok, text, contains=query)
        assert len(matches) == hits and subset["boundaries"]["closed_calls"] == 3
        assert "SECRET" not in json.dumps([subset, matches])


def test_parallel_missing_and_malformed(tok):
    call = ("tool_call", "Grep\npattern: literal")
    result = ("tool_result", "observation")
    text = (P.format_conversation([call, call, result, result, call, result, result, call]) +
            P.format_conversation([result, call, ("tool_result", "  ")]) +
            P.format_conversation([("user", P.TOOL_CALL + "fake" + P.END_TOOL_CALL)]) +
            P.ASSISTANT + P.TOOL_CALL + "Read" + P.END_TOOL_CALL + P.END + P.TOOL + "truncated")
    report, rows = scan(tok, text)
    assert report["results"] == dict(parallel=2, multiple_results=1, missing=1, empty=1, malformed=1)
    assert report["boundaries"]["out_of_role"] == 2
    assert report["boundaries"]["missing_eot"] == 1
    assert not any("pair_tokens" in row for row in rows)


def test_shifted_targets():
    sel = (4, np.array([True, False, True]))
    assert corpus.covered(sel, 1, 4) and corpus.covered(sel, 9, 12)
    for span in [(0, 1), (4, 5), (5, 8), (12, 13), (13, 14)]:
        assert not corpus.covered(sel, *span)


def test_sampler_matches_trainer_through_reshuffle(tmp_path):
    mix = {"chat": .65, "code": .35}
    files = {}
    for g, length in zip(mix, [1001, 31]):
        for split in ("train", "val"):
            ids = np.arange(length, dtype=np.uint16)
            ids.tofile(tmp_path / f"{split}_{g}.bin")
            files[split + "/" + g] = [ids.nbytes, 0, length]
    batches = train.Batches(str(tmp_path), list(mix), mix, 5, 6, "cpu", seed=777, sampling="shuffle")
    expected = np.zeros(200, dtype=bool)
    for _ in range(20):
        batches.get("train")
        for group, start in zip(batches.last_choice, batches.last_starts):
            if group == "chat":
                expected[start // 5] = True
    sig = dict(files=files, tokenizer=hashlib.sha256(b"tok").hexdigest())
    run = dict(args=dict(seed=777, sampling="shuffle", batch_size=6, block_size=5), start_iter=0,
               numpy=np.__version__, mix=mix, segment_tokens=600, tokens_drawn=batches.draws, data_signature=sig)
    ids = batches.data["train", "chat"]
    assert np.array_equal(corpus.replay(run, ids, b"tok")[1], expected)
    for invalid in [dict(start_iter=1), dict(tokens_drawn={}), dict(args={**run["args"], "chat_aligned": True})]:
        with pytest.raises(ValueError):
            corpus.replay({**run, **invalid}, ids, b"tok")
    with pytest.raises(ValueError):
        corpus.replay(run, ids, b"changed")


def test_citation_read_uses_only_exact_arguments(monkeypatch):
    hit = SimpleNamespace(source="guide.md", line=7)
    library = SimpleNamespace(rank=lambda question, limit: [hit])
    cases = [dict(question="Where?", source="guide.md", contains="right place"), dict(source=None)]
    call = P.TOOL_CALL + "Read\nfile_path: guide.md\noffset: 7\nlimit: 12" + P.END_TOOL_CALL + P.END

    def resolve(text):
        assert text == call
        return {"rows": [{"source": "guide.md", "text": "right place"}]}

    monkeypatch.setattr(reader_calls, "run_call", resolve)
    for text, success in [(call, 1), (call.replace("7", "8"), 0), (call + call, 0), ("", 0)]:
        def reply(prompt, budget):
            assert "right place" not in prompt
            return Reply(text, 15, "end")
        result = reader_calls.evaluate(library, cases, reply)
        assert result["questions"] == 1 and result["evidence"] == success
