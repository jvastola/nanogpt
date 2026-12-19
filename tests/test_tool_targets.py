"""Synthetic tool traces. These tests do not load conversations or model weights."""

import json

import prepare as P
from posttrain.build_sft import Cleaner, to_messages
from posttrain.check_sft import check


def test_complete_calls_and_clipped_output():
    patch = "apply_patch\n*** Begin Patch\n+repeat\n+repeat\n\n\nkey: value\n*** End Patch\n"
    call = P.clean_turn("tool_call", patch, 10, 8)
    result = P.clean_turn("tool_result", "x" * 200, 10, 8)
    assert call == patch
    assert P.CLIP_MARKER.search(result)
    turns = P.drop_repeats([("user", "fix"), ("tool_call", call), ("tool_result", result)])
    assert to_messages(turns)[1]["tool_calls"][0]["function"]["arguments"]["input"] == patch.split("\n", 1)[1]
    assert P.clean_turn("tool_call", "echo\narg: a@example.org", 1, 1) == "echo\narg: <EMAIL>"


def test_clipped_tool_target_rejected_but_result_allowed():
    class SyntheticCleaner(Cleaner):
        def __init__(self):
            self.max_tokens, self.min_target = 1000, 8

        def lengths(self, msgs):
            return len(json.dumps(msgs)), len(json.dumps(msgs[:-1]))

    cleaner = SyntheticCleaner()
    clipped = P.clip_middle("x" * 200, 10)
    bad = to_messages([("user", "run"), ("tool_call", "exec\ncmd: " + clipped)])
    good = to_messages([("user", "run"), ("tool_call", "exec\ncmd: list [...]"),
                        ("tool_result", clipped), ("tool_call", "exec\ncmd: more")])
    assert cleaner("test", [bad, good]) == [good]
    assert check(cleaner, [bad])[0]["clipped tool target"] == 1
    assert not any(check(cleaner, [good])[0].values())
    assert check(cleaner, [])[0]["empty split"]
    assert Cleaner.clip_context(good, 3)[1] == good[1]
    assert Cleaner.clip_context(good, 3)[-1] == good[-1]
