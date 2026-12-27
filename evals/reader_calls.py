"""Test one guide lookup given the same top citation, with no historic call execution.

    .venv/bin/python -m evals.reader_calls out-context-512-stage2/ckpt.pt
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from prepare import ASSISTANT, END, END_TOOL_CALL, TOOL_CALL, USER
from project_reader import Library, ROOT
from reader_tools import parse_call, run_call
from sequence_eval import load_policy
from sources import render_tool_call


def evaluate(library, cases, reply=None):
    """Only the question and retrieved citation enter the prompt. Keep generations private."""
    stats = Counter()
    for case in cases:
        if not case["source"]:
            continue
        stats["questions"] += 1
        matches = library.rank(case["question"], limit=1)
        if not matches:
            continue
        hit = matches[0]
        stats["citations"] += 1
        args = {"file_path": hit.source, "offset": str(hit.line), "limit": "12"}
        target = TOOL_CALL + render_tool_call("Read", args) + END_TOOL_CALL + END
        if reply:
            prompt = (f"{USER}\n{case['question']}\nRead the top citation. Use one Read tool call with "
                      f"file_path {hit.source}, offset {hit.line} and limit 12. No commentary.{END}\n{ASSISTANT}\n")
            got = reply(prompt, 64)
            if got.status != "end" or not got.text.startswith(TOOL_CALL) or not got.text.endswith(END_TOOL_CALL + END):
                continue
            stats["call_envelope"] += 1
            try:
                parsed = parse_call(got.text)
            except ValueError:
                continue
            stats["supported_syntax"] += 1
            if parsed != ("Read", args):
                continue
        stats["correct_call"] += 1
        # Resolve only the independently constructed call, even after a match.
        rows = run_call(target)["rows"]
        evidence = " ".join(" ".join(r["text"].split()) for r in rows if r["source"] == case["source"])
        if case["contains"] in " ".join(evidence.split()):
            stats["evidence"] += 1
    keys = ["questions", "citations"]
    if reply:
        keys.extend(["call_envelope", "supported_syntax"])
    return {key: stats[key] for key in keys + ["correct_call", "evidence"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    args = parser.parse_args()
    library = Library.guide()
    cases = json.loads((ROOT / "evals/project_tasks.json").read_text())
    print("direct", evaluate(library, cases))
    for checkpoint in args.checkpoints:
        reply, _ = load_policy(checkpoint, "cpu")
        print(checkpoint.parent.name, evaluate(library, cases, reply))
