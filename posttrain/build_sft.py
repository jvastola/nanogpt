"""Build chat-format SFT data for Qwen3.5 (mlx-lm-lora `{"messages": [...]}` JSONL), in four variants:

    uv run python posttrain/build_sft.py            # -> posttrain/data/{personal,if,mix,replay}/{train,valid}.jsonl

  personal  your Claude Code / Codex / OpenCode / Antigravity sessions, with tool calls in Qwen's native format
            (assistant `tool_calls` + `tool` results) and thinking as `reasoning_content`. Same cleaning as
            prepare.py (redaction, harness/reviewer conversations dropped, repeated headings dropped).
  if        instruction-following data: HuggingFaceTB/smol-smoltalk + allenai/tulu-3-sft-personas-instruction-following
  mix       half personal, half if: the A/B question is whether IF data protects instruction following while
            personalizing (personal-only SFT tends to erode it).
  replay    mix + 20% grade-school math (Tulu 3 personas-math-grade): does replay stop the gsm8k collapse?
Sessions are split train/valid by *session*, so validation measures unseen work.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import prepare as P  # noqa: E402
import sources as S  # noqa: E402

KV = re.compile(r"^([A-Za-z_][\w-]*):(?: (.*))?$")


def parse_call(text: str) -> dict:
    """Invert sources.render_tool_call: 'Name\\nkey: value\\nkey2:\\nmulti\\nline' -> function dict."""
    lines = text.split("\n")
    name, args, key, buf = lines[0].strip() or "tool", {}, None, []
    if len(lines) > 1 and not KV.match(lines[1]):
        # Free-form calls such as patches can contain lines that look like argument keys.
        return {"type": "function", "function": {"name": name, "arguments": {"input": "\n".join(lines[1:])}}}

    def flush():
        if key is not None:
            args[key] = "\n".join(buf)

    for line in lines[1:]:
        m = KV.match(line)
        if m and (m.group(2) is not None or line.endswith(":")):
            flush()
            key, buf = m.group(1), ([m.group(2)] if m.group(2) is not None else [])
        elif key is not None:
            buf.append(line)
    flush()
    return {"type": "function", "function": {"name": name, "arguments": args}}


def to_messages(turns: list[tuple[str, str]]) -> list[dict]:
    msgs: list[dict] = []
    think = None

    def assistant():
        if not msgs or msgs[-1]["role"] != "assistant" or msgs[-1].get("_closed"):
            msgs.append({"role": "assistant", "content": ""})
        return msgs[-1]

    for role, text in turns:
        if role == "user":
            msgs.append({"role": "user", "content": text})
        elif role == "thinking":
            think = text
        elif role in ("assistant", "tool_call"):
            a = assistant()
            if think:
                a["reasoning_content"] = (a.get("reasoning_content", "") + "\n" + think).strip()
                think = None
            if role == "assistant":
                a["content"] = (a["content"] + "\n\n" + text).strip()
            else:
                a.setdefault("tool_calls", []).append(parse_call(text))
        elif role == "tool_result":
            if msgs and msgs[-1]["role"] == "assistant":
                msgs[-1]["_closed"] = True  # results end this assistant message; the next text starts a new one
            msgs.append({"role": "tool", "content": text})
    for m in msgs:
        m.pop("_closed", None)
    # a tool message must follow an assistant message with tool_calls; drop orphans
    out = []
    for m in msgs:
        if m["role"] == "tool" and not (out and (out[-1].get("tool_calls") or out[-1]["role"] == "tool")):
            continue
        out.append(m)
    return out


def windows(msgs: list[dict], max_chars: int, rng: random.Random, per_session: int) -> list[list[dict]]:
    """Examples ending at an assistant message (the trained turn), starting at a user message, under max_chars."""
    ends = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and (m["content"] or m.get("tool_calls"))]
    rng.shuffle(ends)
    out = []
    for e in ends[:per_session]:
        s = e
        size = 0
        while s > 0 and size < max_chars:
            s -= 1
            size += len(json.dumps(msgs[s]))
        while s < e and msgs[s]["role"] != "user":
            s += 1
        ex = msgs[s : e + 1]
        if ex and ex[0]["role"] == "user" and len(json.dumps(ex)) <= max_chars * 1.5:
            out.append(ex)
    return out


def personal(args, rng) -> tuple[list, list]:
    convs = S.load_claude_code(tools=True) + S.load_codex(tools=True) + S.load_opencode() + S.load_antigravity()
    sessions = []
    for turns in convs:
        first_user = next((t for r, t in turns if r == "user" and t.strip()), "")
        if first_user.lstrip().startswith(P.HARNESS_CONVERSATIONS):
            continue
        turns = [(r, P.clean_turn(r, t, args.max_chars_msg, args.max_tool_chars)) for r, t in turns]
        turns = P.merge_turns(P.drop_repeats(turns))
        msgs = to_messages(turns)
        if sum(m["role"] == "user" for m in msgs) and sum(m["role"] == "assistant" for m in msgs):
            sessions.append(msgs)
    rng.shuffle(sessions)
    n_val = max(1, int(len(sessions) * 0.05))
    val = [ex for s in sessions[:n_val] for ex in windows(s, args.max_chars, rng, args.per_session)]
    train = [ex for s in sessions[n_val:] for ex in windows(s, args.max_chars, rng, args.per_session)]
    print(f"personal: {len(sessions)} sessions -> {len(train)} train / {len(val)} valid examples")
    return train, val


def math_replay(n: int, seed: int = 0) -> list[list[dict]]:
    """Grade-school math with worked solutions for replay against forgetting."""
    from datasets import load_dataset

    ds = load_dataset("allenai/tulu-3-sft-personas-math-grade", split="train").shuffle(seed=seed).select(range(n * 2))
    out = []
    for row in ds:
        msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"] if m["role"] in ("user", "assistant")]
        if msgs and msgs[0]["role"] == "user" and msgs[-1]["role"] == "assistant":
            out.append(msgs)
        if len(out) >= n:
            break
    return out


def with_replay(train: list, val: list, frac: float, rng: random.Random) -> tuple[list, list]:
    """Add math so it is `frac` of the result (train and valid alike); the rest is kept as is."""
    n_tr, n_va = round(len(train) * frac / (1 - frac)), round(len(val) * frac / (1 - frac))
    math = math_replay(n_tr + n_va)
    train, val = train + math[:n_tr], val + math[n_tr:n_tr + n_va]
    rng.shuffle(train)
    return train, val


def instruction(args, rng) -> tuple[list, list]:
    from datasets import load_dataset

    out = []
    for name, n in (("HuggingFaceTB/smol-smoltalk", args.if_n // 2),
                    ("allenai/tulu-3-sft-personas-instruction-following", args.if_n // 2)):
        ds = load_dataset(name, split="train").shuffle(seed=0).select(range(n * 2))
        kept = 0
        for row in ds:
            msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"] if m["role"] in ("user", "assistant", "system")]
            if msgs and msgs[-1]["role"] == "assistant" and len(json.dumps(msgs)) <= args.max_chars:
                out.append(msgs)
                kept += 1
                if kept >= n:
                    break
        print(f"{name}: {kept}")
    rng.shuffle(out)
    n_val = max(1, len(out) // 20)
    return out[n_val:], out[:n_val]


def clipped_tool_target(msgs: list[dict]) -> bool:
    """Only the last assistant message is supervised with --mask-prompt.

    Check the entire call, including nested and serialized arguments. Clip markers in
    earlier tool results are expected and do not invalidate a complete response.
    """
    calls = msgs[-1].get("tool_calls") if msgs else None
    return bool(calls and P.CLIP_MARKER.search(json.dumps(calls, ensure_ascii=False)))


class Cleaner:
    """Last pass before writing, measured exactly the way mlx_lm_lora trains (ChatDataset + --mask-prompt):
    target = tokens(template(all)) minus tokens(template(all but the last message)), cut at --max-seq-length.

      too long         gentlest edit that fits: trim whole turns from the front (restarting at a user message,
                       so a `tool` result never loses its call); if the last exchange alone is still too long,
                       head+tail clip tool results only at 2000, 1000,
                       500, 250 chars and trim again; drop only if nothing fits. The target is never clipped.
      target too long  drop (> 3/4 of the budget: we'd be training on a cut-off reply)
      too few targets  drop (a reply truncated away gives loss 0/0 = NaN)
      clipped call     drop legacy tool targets containing a truncation marker
      duplicate        drop exact repeats
    """

    def __init__(self, model: str, max_tokens: int, min_target: int):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.max_tokens, self.min_target = max_tokens, min_target

    def lengths(self, msgs: list[dict]) -> tuple[int, int]:
        enc = lambda m: len(self.tok.encode(self.tok.apply_chat_template(m, tokenize=False)))
        return enc(msgs), enc(msgs[:-1])  # (full, prompt) in tokens

    CLIP_LEVELS = (None, 2000, 1000, 500, 250)  # chars per tool result, None = trim turns only

    @staticmethod
    def clip_context(msgs: list[dict], max_chars: int | None) -> list[dict]:
        """Shorten earlier tool results without changing commands or the supervised turn."""
        if max_chars is None:
            return msgs
        return [
            {**m, "content": P.clip_middle(m["content"], max_chars)}
            if m["role"] == "tool" and isinstance(m.get("content"), str) else m
            for m in msgs[:-1]
        ] + msgs[-1:]

    def fit(self, msgs: list[dict]) -> tuple[list[dict] | None, str]:
        """Gentlest edit that fits: trim early turns; if that isn't enough, clip context harder, then trim."""
        if not msgs or msgs[-1].get("role") != "assistant":
            return None, "missing assistant target"
        if clipped_tool_target(msgs):
            return None, "clipped tool target"
        full, prompt = self.lengths(msgs)
        if full - prompt < self.min_target:
            return None, "target too short"
        if full - prompt > self.max_tokens * 3 // 4:  # never train on a reply we'd have to cut
            return None, "target too long"
        for level in self.CLIP_LEVELS:
            cur = self.clip_context(msgs, level)
            while True:
                full, prompt = self.lengths(cur)
                if full <= self.max_tokens:
                    if cur == msgs:
                        return cur, "ok"
                    return cur, "trimmed" if level is None else f"clipped@{level}"
                starts = [i for i, m in enumerate(cur) if i > 0 and m["role"] == "user"]
                if not starts:
                    break  # last exchange still too long at this level: clip harder
                cur = cur[starts[0]:]
        return None, "too long even clipped@250"

    def __call__(self, name: str, rows: list[list[dict]]) -> list[list[dict]]:
        out, seen, why = [], set(), {}
        for msgs in rows:
            key = json.dumps(msgs, sort_keys=True, ensure_ascii=False)
            if key in seen:
                why["duplicate"] = why.get("duplicate", 0) + 1
                continue
            seen.add(key)
            fitted, reason = self.fit(msgs)
            why[reason] = why.get(reason, 0) + 1
            if fitted is not None:
                out.append(fitted)
        print(f"  clean {name}: {len(rows)} -> {len(out)}  " + ", ".join(f"{k} {v}" for k, v in sorted(why.items())))
        return out


def read(dirname) -> tuple[list, list]:
    load = lambda split: [json.loads(l)["messages"] for l in open(os.path.join(dirname, f"{split}.jsonl"))]
    return load("train"), load("valid")


def write(dirname, train, val):
    os.makedirs(dirname, exist_ok=True)
    for split, rows in (("train", train), ("valid", val)):
        with open(os.path.join(dirname, f"{split}.jsonl"), "w") as f:
            for msgs in rows:
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"  {dirname}: {len(train)} train, {len(val)} valid")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--max-chars", type=int, default=6000, help="per example (~2k Qwen tokens)")
    ap.add_argument("--max-chars-msg", type=int, default=3000)
    ap.add_argument("--max-tool-chars", type=int, default=800, help="initial tool result cap (0 disables). Calls stay complete.")
    ap.add_argument("--per-session", type=int, default=4, help="examples sampled per session")
    ap.add_argument("--if-n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="mlx-community/Qwen3.5-0.8B-bf16", help="tokenizer + chat template to measure with")
    ap.add_argument("--max-tokens", type=int, default=2048, help="must be <= run_sft.sh --max-seq-length")
    ap.add_argument("--min-target", type=int, default=8, help="drop examples with fewer trained tokens than this")
    ap.add_argument("--replay-frac", type=float, default=0.2,
                    help="the `replay` variant = mix + this fraction of grade-school math (against forgetting)")
    ap.add_argument("--replay-only", action="store_true",
                    help="only (re)build posttrain/data/replay from the existing mix data")
    ap.add_argument("--clean-existing", action="store_true",
                    help="only re-clean the JSONL already in --out (no chat sources or downloads needed)")
    args = ap.parse_args()
    clean = Cleaner(args.model, args.max_tokens, args.min_target)
    if args.replay_only:
        train, val = with_replay(*read(os.path.join(args.out, "mix")), args.replay_frac, random.Random(args.seed))
        write(os.path.join(args.out, "replay"), clean("replay/train", train), clean("replay/valid", val))
        return
    if args.clean_existing:
        for v in ("personal", "if", "mix", "replay"):
            d = os.path.join(args.out, v)
            if not os.path.isdir(d):
                continue
            train, val = read(d)
            write(d, clean(f"{v}/train", train), clean(f"{v}/valid", val))
        return
    rng = random.Random(args.seed)
    p_train, p_val = personal(args, rng)
    i_train, i_val = instruction(args, rng)
    p_train, p_val = clean("personal/train", p_train), clean("personal/valid", p_val)
    i_train, i_val = clean("if/train", i_train), clean("if/valid", i_val)
    write(os.path.join(args.out, "personal"), p_train, p_val)
    write(os.path.join(args.out, "if"), i_train, i_val)
    n = min(len(p_train), len(i_train))
    mix = p_train[: n // 2 + n % 2] + i_train[: n // 2]
    rng.shuffle(mix)
    m_val = p_val[: len(p_val) // 2] + i_val[: len(i_val) // 2]
    write(os.path.join(args.out, "mix"), mix, m_val)
    r_train, r_val = with_replay(mix, m_val, args.replay_frac, rng)
    write(os.path.join(args.out, "replay"), clean("replay/train", r_train), clean("replay/valid", r_val))


if __name__ == "__main__":
    main()
