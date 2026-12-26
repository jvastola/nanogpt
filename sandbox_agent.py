"""Try the specialist on a user-specified in-memory world with no answer key.

    python sandbox_agent.py --checkpoint out-capability/practice48/last.pt \
        --task "Read f127349.txt, then read the file it names. Reply with the code only." \
        --file f127349.txt=f234710.txt --file f234710.txt=763918

Names are dictionary keys. No model-generated command is ever executed.
"""
import argparse
import json
import re
from pathlib import Path

from prepare import ASSISTANT, END, RESERVED_TOKENS, SPECIAL_TOKENS, TOOL, USER
from sequence_eval import CALL, load_policy
from verified_tasks import TOOL_HINT


def simulate(reply, task, files, max_tokens=64):
    markers = SPECIAL_TOKENS + RESERVED_TOKENS
    if max_tokens < 1 or not task.strip() or any(m in task for m in markers):
        raise ValueError("expected plain task text and a positive token budget")
    for name, value in files.items():
        if not re.fullmatch(r"f[0-9]{6}\.txt", name):
            raise ValueError("use file names like f123456.txt")
        if value != "permission denied" and not re.fullmatch(r"(?:f[0-9]{6}\.txt|[0-9]{6})", value):
            raise ValueError("file values must be another name, a six-digit code or 'permission denied'")
    prompt = f"{USER}\n{task.strip()} {TOOL_HINT}{END}\n{ASSISTANT}\n"
    trace = []
    result = dict(status="limit", reads=trace, answer=None, tokens=0)
    while result["tokens"] < max_tokens:
        budget = max_tokens - result["tokens"]
        got = reply(prompt, budget)
        if not 0 <= got.tokens <= budget:
            raise ValueError("decoder exceeded token budget")
        result["tokens"] += got.tokens
        if got.status != "end":
            result["status"] = got.status
            break
        if not got.tokens or not got.text.endswith(END):
            result["status"] = "invalid_stop"
            break
        match = CALL.fullmatch(got.text)
        if not match:
            text = got.text.removesuffix(END)
            if not text or any(m in text for m in markers):
                result["status"] = "invalid_reply"
            else:
                result.update(status="answered", answer=text)
            break
        name = match[1]
        value = files.get(name, "file missing")
        trace.append(dict(name=name, observation=value))
        prompt += f"{got.text}\n{TOOL}\n{value}{END}\n{ASSISTANT}\n"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--task", required=True)
    p.add_argument("--file", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--max-tokens", type=int, default=64)
    args = p.parse_args()
    files = {}
    for entry in args.file:
        name, sep, value = entry.partition("=")
        if not sep or name in files:
            p.error("each file must be a unique NAME=VALUE")
        files[name] = value
    reply, _ = load_policy(args.checkpoint, "cpu")
    try:
        result = simulate(reply, args.task, files, args.max_tokens)
    except ValueError as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
