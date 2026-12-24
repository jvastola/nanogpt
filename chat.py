"""Talk to the model you trained.

    uv run python chat.py                          # interactive chat (it plays the assistant)
    uv run python chat.py --role user              # it plays *you*: you type the assistant side
    uv run python chat.py --prompt "how do I..."   # single reply
    uv run python chat.py --raw                    # free-running text, no chat format
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from prepare import ASSISTANT, END, END_THINK, END_TOOL_CALL, EOT, THINK, TOOL, TOOL_CALL, ULTRA, USER
import sampling as SP
from train import pick_device


def load(out_dir: str, data_dir: str, device: str):
    ckpt = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    if "tokenizer" in ckpt:  # newer checkpoints carry their own tokenizer
        tok = Tokenizer.from_str(ckpt["tokenizer"])
    else:
        tok = Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))
    return model, tok, ckpt


def stream(model, tok, ids: list[int], args, device) -> str:
    stop = {tok.token_to_id(END), tok.token_to_id(EOT)}
    cfg = SP.SamplerConfig(temperature=args.temperature, top_k=args.top_k, min_p=args.min_p,
                           dry_multiplier=args.dry, breakers=stop)
    out: list[int] = []
    printed = ""
    for t in SP.generate(model, ids, args.max_tokens, cfg, stop, use_cache=args.kv_cache):
        if t in stop:
            break
        out.append(t)
        text = pretty(tok.decode(out, skip_special_tokens=False))
        if not text.endswith("\ufffd"):  # wait for complete UTF-8 sequences
            sys.stdout.write(text[len(printed):])
            sys.stdout.flush()
            printed = text
    print()
    return tok.decode(out, skip_special_tokens=False)


def pretty(text: str) -> str:
    """Show thinking dimmed and tool calls in cyan (they're printed, never run); hide other control tokens."""
    text = text.replace(THINK, "\033[2m(thinking) ").replace(END_THINK, "\033[0m\n")
    text = text.replace(TOOL_CALL, "\n\033[36m[tool] ").replace(END_TOOL_CALL, "\033[0m\n")
    for t in (USER, ASSISTANT, ULTRA, TOOL, END, EOT):
        text = text.replace(t, "")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out")
    ap.add_argument("--data", default="data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompt")
    ap.add_argument("--role", choices=["assistant", "user", "ultra"], default="assistant",
                    help="which voice the model plays (ultra needs an sft.py --target ultra checkpoint)")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off (min-p adapts better)")
    ap.add_argument("--min-p", type=float, default=0.05, help="drop tokens below this fraction of the top token's p")
    ap.add_argument("--dry", type=float, default=0.8,
                    help="DRY repetition multiplier: penalizes only tokens that extend an earlier sequence (0 = off)")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--kv-cache", action="store_true", help="reuse attention keys and values until the window rolls")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = pick_device(args.device)
    model, tok, ckpt = load(args.out, args.data, device)
    tag = f", sft target {ckpt['sft_target']}" if ckpt.get("sft_target") else ""
    print(f"loaded {model.num_params() / 1e6:.1f}M params, iter {ckpt['iter']}, val loss {ckpt['best_val']:.3f}{tag}",
          file=sys.stderr)

    if args.raw:
        ids = tok.encode(args.prompt or "").ids or [tok.token_to_id(EOT)]
        sys.stdout.write(args.prompt or "")
        stream(model, tok, ids, args, device)
        return

    me, bot = {"assistant": (USER, ASSISTANT), "user": (ASSISTANT, USER), "ultra": (USER, ULTRA)}[args.role]
    if tok.token_to_id(bot) is None:
        raise SystemExit(f"this checkpoint has no {bot} token; train one with: sft.py --target {args.role}")
    history = ""
    while True:
        if args.prompt is not None:
            msg = args.prompt
        else:
            try:
                msg = input("\nyou> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if msg.strip() in ("/reset", "/clear"):
                history = ""
                print("(history cleared)")
                continue
        history += f"{me}\n{msg}{END}\n{bot}\n"
        ids = tok.encode(history).ids[-(model.cfg.block_size - 1):]  # keep the most recent context
        print("bot> ", end="", flush=True)
        reply = stream(model, tok, ids, args, device)
        history += f"{reply}{END}\n"
        if args.prompt is not None:
            return


if __name__ == "__main__":
    main()
