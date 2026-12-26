import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import prepare as P
import refresh_chats as R


def doc(prompt, reply="ok"):
    return P.format_conversation([("user", prompt), ("assistant", reply)])


def test_local_archive_and_twin_fallback(tmp_path):
    local, other = tmp_path / "local", tmp_path / "air"
    files = [
        local / "chat-archive/A/claude-projects/project/session.jsonl",
        local / "chat-archive/A/codex-sessions/2026/thread.jsonl",
        other / "chat-sources.noindex/archive/A/claude-projects/project/session.jsonl",
        local / ".codex/sessions/2026/thread.jsonl.zst",
        local / ".codex/archived_sessions/extra.jsonl.zst",
        local / "llm-chat-archive/B/claude-projects/project/archived.jsonl",
    ]
    for f in files:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    tasks, stats = R.select(local, other, tmp_path / "pc")
    assert {t[2] for t in tasks} == {files[i] for i in [0, 1, 4, 5]}
    assert sum(stats.values()) == 6


def test_regular_preparation_defaults_find_both_archive_names(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["prepare.py", "--collect-only", str(tmp_path / "shards")])
    for name in ("chat-archive", "llm-chat-archive"):
        for sub in ("claude-projects", "codex-sessions"):
            (tmp_path / name / "A" / sub).mkdir(parents=True)

    def inspect(args):
        assert len(args.claude_code) == 3
        assert len(args.codex) == 4
        assert "~/.codex/archived_sessions" in args.codex
        return {"chat": [doc("sample")]}, {}

    monkeypatch.setattr(P, "collect", inspect)
    P.main()


def test_family_and_first_prompt_protect_but_do_not_discard_holdout():
    old = [doc("old prompt", "truncated"), doc("carry forward")]
    records = [
        dict(doc=doc(q, r), source="test", family=f, parents=parents)
        for q, r, f, parents in [
            ("old prompt", "full answer", "root", []),
            ("fork", "answer", "child", ["root"]),
            ("fork", "different", "other", []),
            ("distinct", "answer", "unrelated", []),
            ("distinct", "answer", "duplicate", []),
        ]
    ]
    splits, details = R.split_records(records, old, 1)
    # The word "truncated" is ordinary text. A shared opener cannot authorize replacing it.
    assert set(splits["val"]) == {old[0], *(rec["doc"] for rec in records[:3])}
    assert set(splits["train"]) == {doc("carry forward"), doc("distinct", "answer")}
    assert details["merge"]["duplicate_formatted"] == 1
    assert details["merge"]["previous_ambiguous_preserved"] == 1


def test_ambiguous_train_prompt_preserved_but_verbatim_extension_deduplicated():
    turns = [("user", "continue"), ("assistant", "past reply")]
    prefix = P.format_conversation(turns)
    extension = P.format_conversation(turns + [("user", "next"), ("assistant", "new reply")])
    old = [doc("continue", "different conversation"), prefix, doc("exact")]
    fresh = [dict(doc=text, source="mac_codex", family=str(i), parents=[])
             for i, text in enumerate([extension, doc("exact")])]
    splits, details = R.split_records(fresh, old, 0)
    assert set(splits["train"]) == {old[0], extension, doc("exact")}
    assert details["merge"]["previous_exact"] == 1
    assert details["merge"]["previous_extension"] == 1
    assert details["merge"]["previous_ambiguous_preserved"] == 1


def test_clipped_holdout_requires_unique_multiple_turn_match():
    def trace(command, last="The contents in this file answer the earlier question."):
        return P.format_conversation([("user", "continue"), ("tool_call", command),
                                      ("tool_result", "file contents make this document distinctive"),
                                      ("assistant", last)])

    old = trace("read\n[... 123 chars ...]")
    good = dict(doc=trace("read full action"), source="mac_codex", family="one", parents=[])
    wrong = dict(good, doc=trace("other call", "unrelated"))
    with pytest.raises(ValueError, match="validation"):
        R.split_records([wrong], [old], 1)
    with pytest.raises(ValueError, match="ambiguous"):
        R.split_records([good, dict(good, doc=trace("another answer"))], [old], 1)
    splits, details = R.split_records([good, wrong], [old], 1)
    assert not splits["train"]
    assert details["merge"]["previous_repair"] == details["merge"]["previous_val_rebuilt"] == 1


def test_nfc_and_related_sessions_remain_on_validation_side():
    old = [doc("café", "last answer"), doc("other", "earlier training data")]
    fresh = [dict(doc=doc("cafe\u0301"), family="one", source="pc_codex", parents=[]),
             dict(doc=doc("other"), family="two", source="pc_codex", parents=["one"])]
    splits, details = R.split_records(fresh, old, 1)
    assert not splits["train"]
    assert len(splits["val"]) == 4
    assert details["merge"]["previous_train_grouped_into_val"] == 1


def test_refresh_build_manifest_has_no_raw_identifiers_and_tracks_token_offsets(tmp_path):
    from verify_training_data import STREAMS

    base, work, out = (tmp_path / name for name in ("base", "work", "out"))
    base.mkdir()
    work.mkdir()
    tok = P.train_tokenizer({"chat": ["abc"]}, 350, 3, 1337)
    tok.save(str(base / "tokenizer.json"))
    old = [doc("private question " + str(i), "unshared text " * 80) for i in range(2)]
    (base / "chat.jsonl").write_text("".join(json.dumps(d) + "\n" for d in old))
    random.Random(1337).shuffle(old)
    groups = {g: {} for g in STREAMS}
    for i, split in enumerate(("val", "train")):
        for name in STREAMS:
            path = base / f"{split}_{name}.bin"
            if name == "chat":
                P.write_tokens(tok, [old[i]], path)
            else:
                np.ones(280, dtype=np.uint16).tofile(path)
            groups[name][split + "_tokens"] = path.stat().st_size // 2
    (base / "meta.json").write_text(json.dumps(
        dict(groups=groups, vocab_size=tok.get_vocab_size(), tokenizer="v2", code_files=1)))
    (work / "counts.txt").write_text("{}")
    for i, source in enumerate(("mac_claude", "mac_codex", "pc_claude", "pc_codex")):
        data = dict(source=source, doc=doc("unique answer " + str(i)), parents=["private ancestor"],
                    family="private family" + str(i), session="/Users/example/opaque-session")
        (work / f"{i}.json").write_text(json.dumps(data))
    R.build(SimpleNamespace(base=base, work=work, out=out))
    manifest = out / "provenance.jsonl"
    assert manifest.stat().st_mode & 0o077 == 0
    text = manifest.read_text()
    assert all(k not in text for k in ["private", "unshared text", "unique answer", "/Users", "opaque-session"])
    rows = [json.loads(line) for line in text.splitlines()]
    report = json.loads((out / "counts.json").read_text())
    assert len(rows) == 6
    for split in ("train", "val"):
        ids = np.fromfile(out / "data" / f"{split}_chat.bin", dtype=np.uint16)
        assert sum(report["source_tokens"][split].values()) == len(ids)
        docs = [json.loads(line) for line in (out / "chat" / f"{split}.jsonl").read_text().splitlines()]
        for row in (r for r in rows if r["split"] == split):
            start = row["offset_tokens"]
            decoded = tok.decode(ids[start:start + row["tokens"]].tolist(), skip_special_tokens=False)
            assert decoded == docs[row["index"]]
            assert R.digest(decoded) == row["document_sha256"]


def test_missing_clipped_holdout_fails():
    bad = P.format_conversation([("user", "ask"), ("tool_call", "tool\n[... 123 chars ...]")])
    assert not R.complete(bad)
    with pytest.raises(ValueError, match="validation"):
        R.split_records([], [bad], 1)


def test_shards_redact_and_exclude_review_transcripts(tmp_path):
    assert R.record([("user", P.HARNESS_CONVERSATIONS[0]), ("assistant", "ok")],
                    "test", "group", tmp_path) == "harness"
    assert R.record([("user", "hello@example.com"), ("assistant", "api_key=samplevalue1234567890")],
                    "test", "group", tmp_path) == "usable"
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert "<EMAIL>" in data["doc"] and "<REDACTED>" in data["doc"]
    assert "samplevalue" not in data["doc"] and "example.com" not in data["doc"]
