import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as P  # noqa: E402
import sources as S  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402


def test_model_forward_and_generate():
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    m = GPT(cfg).eval()
    x = torch.randint(0, 64, (2, 16))
    logits, loss = m(x, x)
    assert logits.shape == (2, 16, 64) and loss.item() > 0
    out = list(m.generate(x[:1, :4], max_new_tokens=20))  # longer than block_size is fine
    assert len(out) == 20


def test_clean_redacts_and_strips_injections():
    t = "hi <system-reminder>secret</system-reminder> me@x.com sk-ant-abcdefghijklmnopqrstuvwxyz <|end|>"
    out = P.clean(t, 0)
    assert "secret" not in out and "<EMAIL>" in out and "<API_KEY>" in out and "<|end|>" not in out


def test_claude_code_loader(tmp_path):
    proj = tmp_path / "-proj"
    (proj / "s1" / "subagents").mkdir(parents=True)
    rows = [
        {"type": "user", "message": {"content": "fix the bug"}},
        {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "tool_use"}]}},
        {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "", "signature": "x"}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "lots of output"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "fixed it"}]}},
        {"type": "user", "isMeta": True, "message": {"content": "meta"}},
    ]
    (proj / "s1.jsonl").write_text("\n".join(map(json.dumps, rows)))
    sub = [{"type": "user", "isSidechain": True, "message": {"content": "explore"}},
           {"type": "assistant", "isSidechain": True, "message": {"content": [{"type": "text", "text": "found"}]}}]
    (proj / "s1" / "subagents" / "agent-a.jsonl").write_text("\n".join(map(json.dumps, sub)))
    convs = [P.merge_turns(c) for c in S.load_claude_code(str(tmp_path))]
    assert convs[0] == [("user", "fix the bug"), ("thinking", "hmm"), ("assistant", "fixed it")]
    assert convs[1] == [("user", "explore"), ("assistant", "found")]
    assert len(S.load_claude_code(str(tmp_path), subagents=False)) == 1


def test_codex_loader(tmp_path):
    def msg(role, kind, text):
        return {"type": "response_item", "payload": {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}}
    rows = [msg("developer", "input_text", "sys"), msg("user", "input_text", "<environment_context>x</environment_context>"),
            msg("user", "input_text", "make it faster"), {"type": "response_item", "payload": {"type": "function_call"}},
            {"type": "response_item", "payload": {"type": "reasoning", "encrypted_content": "zz",
                                                  "summary": [{"type": "summary_text", "text": "plan"}]}},
            msg("assistant", "output_text", "done")]
    (tmp_path / "a.jsonl").write_text("\n".join(map(json.dumps, rows)))
    convs = [P.merge_turns(c) for c in S.load_codex(str(tmp_path))]
    assert convs == [[("user", "make it faster"), ("thinking", "plan"), ("assistant", "done")]]


def test_chatgpt_loader_follows_current_branch(tmp_path):
    def node(role, text, parent):
        return {"message": {"author": {"role": role}, "content": {"content_type": "text", "parts": [text]}}, "parent": parent}
    conv = {"current_node": "c", "mapping": {"a": node("user", "hi", None), "b": node("assistant", "old", "a"),
                                             "c": node("assistant", "new", "a")}}
    f = tmp_path / "conversations.json"
    f.write_text(json.dumps([conv]))
    assert S.load_chatgpt(str(f)) == [[("user", "hi"), ("assistant", "new")]]


def test_format_conversation_with_thinking():
    doc = P.format_conversation([("user", "q"), ("thinking", "t"), ("assistant", "a"), ("thinking", "t2")])
    assert doc == ("<|user|>\nq<|end|>\n<|assistant|>\n<|think|>\nt<|/think|>\na<|end|>\n"
                   "<|assistant|>\n<|think|>\nt2<|/think|><|end|>\n<|endoftext|>")


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        out.append((n & 0x7F) | (0x80 if n > 0x7F else 0))
        n >>= 7
        if not n:
            return bytes(out)


def _pb(field, payload: bytes) -> bytes:  # length-delimited protobuf field
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def test_protobuf_path():
    msg = _pb(5, _pb(12, b"some-id")) + _pb(20, _pb(1, b"reply") + _pb(3, b"thoughts"))
    assert S._pb_path(msg, (20, 1)) == "reply"
    assert S._pb_path(msg, (20, 3)) == "thoughts"
    assert S._pb_path(msg, (19, 2)) is None


def test_code_repo_loader(tmp_path):
    (tmp_path / "thirdparty").mkdir()
    (tmp_path / "a.gd").write_text("extends Node\n")
    (tmp_path / "thirdparty" / "b.c").write_text("int x;\n")
    (tmp_path / "c.png").write_bytes(b"\x89PNG")
    (tmp_path / "min.js").write_text("x" * 5000)
    assert S.load_code_repo(str(tmp_path)) == [("a.gd", "extends Node\n")]


def test_claude_code_loader_with_tools(tmp_path):
    rows = [
        {"type": "user", "message": {"content": "what's here"}},
        {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "look"},
                                                      {"type": "text", "text": "checking"},
                                                      {"type": "tool_use", "id": "t1", "name": "Bash",
                                                       "input": {"command": "ls\nwc -l x", "description": "list"}}]}},
        {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py",
                                                  "is_error": True}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "one file"}]}},
    ]
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(map(json.dumps, rows)))
    turns = S.load_claude_code_file(str(f), tools=True)
    assert turns == [("user", "what's here"), ("thinking", "look"), ("assistant", "checking"),
                     ("tool_call", "Bash\ncommand:\nls\nwc -l x\ndescription: list"),
                     ("tool_result", "[error]\na.py"), ("assistant", "one file")]
    assert [r for r, _ in S.load_claude_code_file(str(f))] == ["user", "thinking", "assistant", "assistant"]
    doc = P.format_conversation(P.merge_turns(turns))
    assert doc == ("<|user|>\nwhat's here<|end|>\n"
                   "<|assistant|>\n<|think|>\nlook<|/think|>\nchecking\n"
                   "<|tool_call|>Bash\ncommand:\nls\nwc -l x\ndescription: list<|/tool_call|><|end|>\n"
                   "<|tool|>\n[error]\na.py<|end|>\n<|assistant|>\none file<|end|>\n<|endoftext|>")


def test_codex_loader_with_tools(tmp_path):
    rows = [{"type": "response_item", "payload": {"type": "message", "role": "user",
                                                  "content": [{"type": "input_text", "text": "run it"}]}},
            {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                                                  "arguments": '{"cmd":"ls -la"}'}},
            {"type": "response_item", "payload": {"type": "function_call_output", "output":
                "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\ntotal 0"}},
            {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "apply_patch",
                                                  "input": "*** Begin Patch"}},
            {"type": "response_item", "payload": {"type": "custom_tool_call_output", "output": '{"output":"Success."}'}}]
    (tmp_path / "a.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert S.load_codex(str(tmp_path), tools=True) == [[
        ("user", "run it"), ("tool_call", "exec_command\ncmd: ls -la"),
        ("tool_result", "Process exited with code 0\ntotal 0"),
        ("tool_call", "apply_patch\n*** Begin Patch"), ("tool_result", "Success.")]]


def test_clip_middle_keeps_head_and_tail():
    out = P.clip_middle("a" * 100 + "ERROR", 30)
    assert out.startswith("a" * 20) and out.endswith("ERROR") and "[... 75 chars ...]" in out


def test_tokenizer_v2_specials_digits_and_case():
    tok, trainer = P.new_tokenizer("v2", vocab_size=400)
    tok.train_from_iterator(["ExampleProject 12345 <|tool_call|>x<|/tool_call|>"] * 50, trainer=trainer)
    assert [tok.token_to_id(t) for t in P.SPECIAL_TOKENS[:7]] == list(range(7))  # v1-compatible IDs
    assert tok.token_to_id("<|reserved_31|>") is not None
    pieces = tok.encode("ExampleProject 12345").tokens
    assert [p for p in pieces if p.isdigit()] == list("12345")
    assert pieces[:2] == ["Example", "Project"]
    assert tok.encode("<|tool_call|>").ids == [tok.token_to_id("<|tool_call|>")]


def test_drop_repeats_headings_and_runs():
    turns = [("user", "go"),
             ("thinking", "**Planning hand patch**\n\n**Designing grab**"),
             ("assistant", "ok"),
             ("thinking", "**Planning  hand patch**\n\n**Checking release**\nreal reasoning **inline** stays"),
             ("thinking", "**Designing grab**"),
             ("tool_result", "warn\nwarn\n\nwarn\ndone")]
    assert P.drop_repeats(turns) == [
        ("user", "go"), ("thinking", "**Planning hand patch**\n\n**Designing grab**"), ("assistant", "ok"),
        ("thinking", "**Checking release**\nreal reasoning **inline** stays"), ("tool_result", "warn\ndone")]


def test_strip_license_header_and_harness_tags():
    godot = "/****/\n/* This file is part of: GODOT */\n/* Copyright (c) 2014-present */\n/****/\n\n#include <a.h>\n"
    assert P.strip_license_header(godot) == "#include <a.h>\n"
    assert P.strip_license_header("// SPDX-License-Identifier: GPL-2.0\n#include <x>\n") == "#include <x>\n"
    assert P.strip_license_header("# helper for tests\nimport os\n") == "# helper for tests\nimport os\n"
    assert P.clean("hi <recommended_plugins>\n- Airtable\n</recommended_plugins> there", 0) == "hi  there"


def test_sft_cleaner_never_leaves_an_empty_target():
    """A reply truncated away by --max-seq-length gives loss 0/0 = NaN (the 2026-12-01 personal/mix runs)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "posttrain"))
    import build_sft

    class Tok:  # 1 token per character of a plain "role: content" rendering
        def apply_chat_template(self, msgs, tokenize=False):
            return "".join(f"{m['role']}: {m.get('content') or ''}\n" for m in msgs)

        def encode(self, text):
            return list(text)

    c = build_sft.Cleaner.__new__(build_sft.Cleaner)
    c.tok, c.max_tokens, c.min_target = Tok(), 120, 8
    u = lambda t: {"role": "user", "content": t}
    a = lambda t: {"role": "assistant", "content": t}
    long_history = [u("x" * 80), a("y" * 30), u("short question"), a("a useful answer")]
    too_long_alone = [u("z" * 200), a("reply")]
    rows = c("t", [long_history, too_long_alone, list(long_history)])
    assert rows == [[u("short question"), a("a useful answer")]]  # trimmed at a user turn; long one + duplicate dropped
    for m in rows:
        full, prompt = c.lengths(m)
        assert full <= c.max_tokens and full - prompt >= c.min_target

    # a huge tool result in the *context* is clipped (head + tail), the trained reply is left intact
    call = {"type": "function", "function": {"name": "exec", "arguments": {"cmd": "ls"}}}
    big_tool = [u("list files"), {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "content": "f" * 1000}, a("here are the files")]
    c2 = build_sft.Cleaner.__new__(build_sft.Cleaner)
    c2.tok, c2.max_tokens, c2.min_target = Tok(), 400, 8
    (kept,) = c2("t", [big_tool])  # needs the 250-char level: 1000 -> ~270 chars
    assert kept[-1] == a("here are the files") and "chars ...]" in kept[2]["content"]
    assert c2.lengths(kept)[0] <= c2.max_tokens
    assert c("t", [[u("q"), a("r" * 100)]]) == []  # target > 3/4 of the budget: dropped, never cut


def test_mixsearch_design_and_recovers_a_planted_optimum(tmp_path):
    """Synthetic runs from a known mixture law + seed noise: the fit must pass its own validation and move
    weight toward the stream that the planted law rewards."""
    import types
    import numpy as np
    import mixsearch as M

    base = {"chat": 0.4, "code": 0.2, "lean": 0.2, "docs": 0.2}
    design = M.design_mixes(base, n_random=16, concentration=20, seed=0)
    assert len(design) == 1 + 4 + 16 and design[0][2] == 3
    for _, w, _ in design:
        assert abs(sum(w.values()) - 1) < 1e-9 and min(w.values()) >= M.MIN_W - 1e-12

    plan = tmp_path / "mixes.toml"
    plan.write_text('[base]\nflags = "--preset tiny"\ntarget = "chat=0.4,code=0.2,lean=0.2,docs=0.2"\n' + "".join(
        f'[[experiment]]\nname = "{n}"\nflags = "--mix {M.fmt(w)}"\n' for n, w, _ in design))
    rng = np.random.default_rng(1)
    # planted law: each stream's loss falls with its own weight (diminishing returns); lean also helps code
    def law(w):
        return {"chat": 1.6 - 0.5 * np.log(w["chat"]) * -0.2, "code": 1.5 - 0.3 * w["code"] - 0.4 * w["lean"],
                "lean": 1.7 - 0.6 * w["lean"], "docs": 1.4 - 0.2 * w["docs"]}
    res = tmp_path / "res"
    res.mkdir()
    with open(res / "results-x.jsonl", "w") as f:
        for n, w, seeds in design:
            for s in range(seeds):
                m = {f"fp32_{g}": v + rng.normal(0, 0.0005) for g, v in law(w).items()}
                f.write(json.dumps({"name": n, "seed": s, "flags": f"--mix {M.fmt(w)}", "metrics": m}) + "\n")
    M.fit(types.SimpleNamespace(plan=str(plan), results_dir=str(res)))
    out = json.load(open(res / "fit.json"))
    assert out["trusted"], (res / "FIT.md").read_text()
    best = dict(zip(out["streams"], out["best"]))
    assert best["lean"] > base["lean"]  # lean lowers two streams' loss in the planted law: it should gain weight
    M.confirm(types.SimpleNamespace(plan=str(plan), results_dir=str(res), force=False))
    assert 'name = "mix_opt"' in plan.read_text()
