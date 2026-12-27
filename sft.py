"""Fine-tune scratch GPT with explicit supervised targets. All other labels are ignored.

    --target answer      ordinary assistant text, including a final stop when applicable (default)
    --target action      tool calls with delimiters and a final stop when applicable
    --target stop        assistant stop tokens alone
    --target mixed       verified synthetic completions, optionally mixed with plain real replies
    --target assistant   legacy whole assistant blocks including calls and traces
    --target user        user blocks
    --target ultra       legacy trace imitation under a separate speaker token

    python sft.py --init out/ckpt.pt --data data --target answer --masked-head
    python sft.py --init out/ckpt.pt --target mixed --graded-tokens 32000 --masked-head

The log format matches train.py. ckpt.pt can be the step-zero base if no update improves
fixed validation loss. sft.json records validation by objective and actual supervision.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from prepare import ASSISTANT, END, END_THINK, END_TOOL_CALL, EOT, SPECIAL_TOKENS, THINK, TOOL_CALL, ULTRA, USER
import sft_mix
from run_state import atomic_save
from train import pick_device

FOCUSED = ("answer", "action", "stop")
TARGETS = (*FOCUSED, "mixed", "assistant", "user", "ultra")


def verify_pilot(data, tok):
    """Older generated pilots did not save a tokenizer. Verify every ID by re-encoding."""
    path = data / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    if "per_kind" in manifest:
        import agent_pilot

        texts = {split: (agent_pilot.demonstration(t) for t in rows)
                 for split, rows in agent_pilot.datasets(manifest["per_kind"])}
    elif "splits" in manifest and (data / "valid.jsonl").is_file():
        import fold_pilot

        def fold_rows(split):
            with (data / f"{split}.jsonl").open() as f:
                for line in f:
                    row = json.loads(line)
                    yield fold_pilot.prefix(row["prompt"]) + row["answer"] + END + "\n" + EOT

        texts = {"train": fold_rows("train"), "val": fold_rows("valid")}
    else:
        raise ValueError("need data/tokenizer.json to verify the checkpoint tokenizer")
    for split, rows in texts.items():
        encoded = np.concatenate([tok.encode(text).ids for text in rows])
        if not np.array_equal(encoded, np.fromfile(data / f"{split}_chat.bin", dtype=np.uint16)):
            raise ValueError(f"pilot {split} tokens differ from re-encoding with checkpoint tokenizer")


def checked_tokenizer(ckpt, data=None):
    if "tokenizer" not in ckpt:
        raise ValueError("need a checkpoint with an embedded tokenizer")
    tok = Tokenizer.from_str(ckpt["tokenizer"])
    if tok.get_vocab_size() > min(65536, ckpt["config"]["vocab_size"]):
        raise ValueError("tokenizer exceeds the model vocabulary or uint16 range")
    if any(tok.token_to_id(t) is None for t in (USER, ASSISTANT, END, EOT)):
        raise ValueError("tokenizer needs chat markers")
    if data is not None:
        path = Path(data) / "tokenizer.json"
        if path.exists():
            other = Tokenizer.from_file(str(path))
            if json.loads(other.to_str()) != json.loads(tok.to_str()):
                raise ValueError("checkpoint tokenizer differs from training data")
        else:
            verify_pilot(Path(data), tok)
    return tok


def focused_stream(ids, sp, target, newline_id):
    """Accept only well-formed assistant blocks. Parse markers before labeling any content."""
    if target == "action" and any(sp.get(t) is None for t in (TOOL_CALL, END_TOOL_CALL)):
        raise ValueError("action supervision requires tool markers")
    special = np.zeros(65536, dtype=bool)
    special[[v for v in sp.values() if v is not None]] = True
    pos = np.flatnonzero(special[ids])
    tags = ids[pos]
    mask = np.zeros_like(ids, dtype=np.uint8)
    spans = []
    opening = {sp.get(THINK): sp.get(END_THINK), sp.get(TOOL_CALL): sp.get(END_TOOL_CALL)}
    for index in np.flatnonzero(tags == sp[ASSISTANT]):
        i = int(index) + 1
        start = int(pos[index]) + 1
        runs = []
        while i < len(tags):
            stop = int(pos[i])
            if target == "answer" and stop > start:
                lo = start + int(ids[start] == newline_id)
                hi = stop - int(ids[stop - 1] == newline_id)
                if hi > lo:
                    runs.append((lo, hi))
            marker = int(tags[i])
            if marker == sp[END]:
                if target == "stop":
                    runs = [(stop, stop + 1)]
                elif runs and runs[-1][1] == stop:
                    runs[-1] = (runs[-1][0], stop + 1)
                for lo, hi in runs:
                    mask[lo:hi] = 1
                    spans.append((lo, hi - 1))
                break
            if marker not in opening or i + 1 >= len(tags) or tags[i + 1] != opening[marker]:
                break  # incomplete trace, call, nested role or document boundary
            start = int(pos[i + 1]) + 1
            if target == "action" and marker == sp[TOOL_CALL] and start - stop > 2:
                runs.append((stop, start))
            i += 2
    return ids, mask, np.asarray(spans, dtype=np.int64).reshape(-1, 2)


def build_sft_stream(ids: np.ndarray, sp: dict[str, int], target: str, newline_id: int):
    """Rewrite a chat token stream into (tokens, mask, spans). mask=1 marks tokens that are graded;
    spans are (start, end_inclusive) of each graded run, used to sample training windows."""
    if target in FOCUSED:
        return focused_stream(ids, sp, target, newline_id)
    if target not in ("assistant", "user", "ultra"):
        raise ValueError("unsupported raw SFT target")
    role_pos = np.flatnonzero((ids == sp[USER]) | (ids == sp[ASSISTANT]))
    end_pos = np.flatnonzero(ids == sp[END])
    out_ids: list[np.ndarray] = []
    out_mask: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    n = 0

    def emit(arr, graded: bool):
        nonlocal n
        arr = np.asarray(arr, dtype=np.uint16)
        if not len(arr):
            return
        out_ids.append(arr)
        out_mask.append(np.full(len(arr), graded, dtype=np.uint8))
        if graded:
            spans.append((n, n + len(arr) - 1))
        n += len(arr)

    cursor = 0
    for r in role_pos:
        if r < cursor:
            continue  # role token inside a block (shouldn't happen, but never double-emit)
        k = np.searchsorted(end_pos, r)
        if k == len(end_pos):
            break
        e = int(end_pos[k])
        emit(ids[cursor:r], False)  # glue between blocks: newlines, <|endoftext|>, plain documents
        role, body = int(ids[r]), ids[r + 1 : e]
        if target == "ultra":
            t = np.flatnonzero(body == sp[THINK])
            u = np.flatnonzero(body == sp[END_THINK])
            if role == sp[ASSISTANT] and len(t) and len(u) and u[0] > t[0]:
                thinking, reply = body[t[0] + 1 : u[0]], body[u[0] + 1 :]
                emit([sp[ULTRA]], False)
                emit(np.append(thinking, sp[END]), True)
                emit([newline_id], False)
                if len(reply):
                    emit(np.concatenate([[sp[ASSISTANT]], reply, [sp[END]]]), False)
            else:
                emit(ids[r : e + 1], False)
        else:
            want = sp[ASSISTANT] if target == "assistant" else sp[USER]
            emit([role], False)
            emit(ids[r + 1 : e + 1], role == want)  # body + <|end|>, so it learns when to stop
        cursor = e + 1
    emit(ids[cursor:], False)
    return np.concatenate(out_ids), np.concatenate(out_mask), np.array(spans, dtype=np.int64)


class SFTBatches:
    """Windows that end on (or start inside) a graded span, with ungraded targets set to -1 (ignored)."""

    def __init__(self, ids, mask, spans, block_size, batch_size, device):
        self.ids, self.mask, self.spans = ids, mask, spans
        self.T, self.B, self.device = block_size, batch_size, device
        # Views only. Advanced indexing below copies just the selected rows.
        self.windows = np.lib.stride_tricks.sliding_window_view(ids, block_size + 1)
        self.target_masks = np.lib.stride_tricks.sliding_window_view(mask[1:], block_size)

    def get(self, rng=np.random):
        s, e = self.spans[rng.randint(0, len(self.spans), self.B)].T
        starts = np.maximum(0, e + 1 - self.T)  # align short windows to the span's end
        long = e - s + 1 >= self.T
        if long.any():
            # Draw only for long spans in row order, preserving seeded RandomState replay.
            starts[long] = rng.randint(np.maximum(0, s[long] - 16), e[long] - self.T + 2)
        np.minimum(starts, len(self.windows) - 1, out=starts)
        windows = self.windows[starts]
        xs = windows[:, :-1].astype(np.int64)
        ys = windows[:, 1:].astype(np.int64)
        ys[self.target_masks[starts] == 0] = -1
        return torch.from_numpy(xs).to(self.device), torch.from_numpy(ys).to(self.device)


class FocusedBatches:
    """Isolate each graded span within its own document. Never crop a supervised action."""

    def __init__(self, ids, spans, eot, target, size, batch_size, device):
        self.ids, self.T, self.B, self.device = ids, size, batch_size, device
        if target == "action":
            spans = spans[spans[:, 1] - spans[:, 0] + 1 <= size]
        if not len(spans):
            raise ValueError(f"no usable {target} spans for the checkpoint context")
        ends = np.flatnonzero(ids == eot)
        starts = np.concatenate([[0], ends + 1])[np.searchsorted(ends, spans[:, 0])]
        self.spans = np.column_stack((starts, spans))

    def get(self, rng):
        rows = []
        for doc, s, e in self.spans[rng.randint(0, len(self.spans), self.B)]:
            if e - s + 1 > self.T:  # random crop inside a long reply
                e = rng.randint(s + self.T - 1, e + 1)
                s = e - self.T + 1
            start = max(doc, e - self.T)
            rows.append((sft_mix.Row(self.ids[start:e + 1], s - start), e - s + 1))
        return sft_mix.batch(rows, self.device)


def add_token(model: GPT, tok: Tokenizer, token: str, init_from: list[int]) -> int:
    """Add a special token to the tokenizer and grow the (tied) embedding to fit, padded to a multiple of 64.
    The new row starts as the mean of related tokens so it isn't random noise."""
    new_id = tok.token_to_id(token)
    if new_id is None:
        tok.add_special_tokens([token])
        new_id = tok.token_to_id(token)
    # else: tokenizer v2 already reserves it, but pretraining never saw it, so its row is untrained either way
    need = ((tok.get_vocab_size() + 63) // 64) * 64
    if need > model.cfg.vocab_size:
        old = model.wte.weight.data
        emb = torch.nn.Embedding(need, old.size(1))
        torch.nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        emb.weight.data[: old.size(0)] = old
        model.wte = emb
        if model.cfg.untie:
            raise ValueError("ultra vocabulary expansion requires tied embeddings")
        model.lm_head.weight = model.wte.weight
        model.cfg.vocab_size = need
    with torch.no_grad():
        model.wte.weight[new_id] = model.wte.weight[init_from].mean(0)
    return new_id


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default="out/ckpt.pt", help="pretrained checkpoint to start from")
    ap.add_argument("--target", choices=TARGETS, default="answer")
    ap.add_argument("--mix", help="mixed graded-token shares, e.g. answer=40,replay=20,action=25,recovery=15")
    ap.add_argument("--eval-mix", help="fixed validation shares (defaults to explicit --mix or standard 60/25/15)")
    ap.add_argument("--examples", type=int, default=384, help="synthetic pool size per split before filtering")
    ap.add_argument("--practice", action="store_true", help="mix in training-only paired worlds and varied task lengths")
    ap.add_argument("--sample-pack", help="verified sample_pack.py directory for mixed training only. "
                    "Without --mix, use pack label shares and default to one pass.")
    ap.add_argument("--curriculum", choices=("uniform", "adaptive"),
                    help="budget labels across training-only skill levels, refreshed every eval interval")
    ap.add_argument("--labels-per-step", type=int, help="curriculum graded labels per update (default 128)")
    ap.add_argument("--bucket-updates", action="store_true",
                    help="group similar lengths within each curriculum stage, changing update order")
    ap.add_argument("--data-seed", type=int, default=1337, help="synthetic data seed independent of training seed")
    ap.add_argument("--graded-tokens", type=int, default=0, help="mixed label cap, training also stops at max-iters")
    ap.add_argument("--soft-fraction", type=float, help="SoFT target shift budget per graded row, (0,1]. Validation always uses hard labels.")
    ap.add_argument("--max-replay-regression", type=float, help="optional maximum held-out reply loss increase, nats/token")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=None, help="default: out-sft-<target>")
    ap.add_argument("--keep-last", action="store_true", help="also save the last candidate as last.pt for diagnostics")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--masked-head", action="store_true", help="project only supervised positions")
    ap.add_argument("--head-chunk-size", type=int, default=0, help="bound projection rows per chunk (0 means 512 for SoFT, unchunked otherwise)")
    ap.add_argument("--max-iters", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    if args.head_chunk_size < 0:
        ap.error("--head-chunk-size must be nonnegative")
    if min(args.batch_size, args.eval_iters, args.eval_every) < 1 or min(args.graded_tokens, args.max_iters) < 0:
        ap.error("invalid batch size, evaluation interval or budget")
    args.out = args.out or f"out-sft-{args.target}"
    output = Path(args.out) / "ckpt.pt"
    last = Path(args.out) / "last.pt"
    if output.resolve() == Path(args.init).resolve() or (args.keep_last and last.resolve() == Path(args.init).resolve()):
        ap.error("use a separate output directory from the base checkpoint")
    mixed = args.target == "mixed"
    if args.practice and not mixed:
        ap.error("--practice requires --target mixed")
    if args.sample_pack and (not mixed or args.practice or args.curriculum):
        ap.error("--sample-pack requires --target mixed without --practice or --curriculum")
    if args.labels_per_step is not None and (not args.curriculum or args.labels_per_step <= 0):
        ap.error("--labels-per-step requires --curriculum and a positive count")
    if args.bucket_updates and (not args.curriculum or args.soft_fraction is not None):
        ap.error("--bucket-updates requires --curriculum with hard labels")
    if args.curriculum:
        if not mixed or not args.graded_tokens:
            ap.error("--curriculum requires --target mixed and a positive --graded-tokens budget")
        args.labels_per_step = args.labels_per_step or 128
        if args.max_iters * args.labels_per_step < args.graded_tokens:
            ap.error("increase --max-iters to cover the curriculum label budget")
    if args.soft_fraction is not None and (not mixed or not 0 < args.soft_fraction <= 1):
        ap.error("--soft-fraction requires --target mixed and a value in (0,1]")
    if not mixed and (args.mix or args.eval_mix or args.graded_tokens or args.max_replay_regression is not None):
        ap.error("mix, graded token and replay options require --target mixed")
    if mixed:
        try:
            mix = sft_mix.weights(args.mix or sft_mix.DEFAULT_MIX)
            eval_mix = sft_mix.weights(args.eval_mix) if args.eval_mix else mix
        except ValueError as error:
            ap.error(str(error))
        kinds = set(mix) | set(eval_mix)
        if args.sample_pack and not set(mix) - {"replay"}:
            ap.error("--sample-pack requires at least one synthetic training kind")
        if args.max_replay_regression is not None and (
            "replay" not in eval_mix or not math.isfinite(args.max_replay_regression) or args.max_replay_regression < 0
        ):
            ap.error("--max-replay-regression requires a nonnegative threshold and replay in the evaluation mix")

    torch.manual_seed(args.seed)
    train_rng = np.random.RandomState(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)

    ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
    tok = checked_tokenizer(ckpt, args.data if not mixed or "replay" in kinds else None)
    cfg = GPTConfig(**{**ckpt["config"], "dropout": args.dropout})
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    sp = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
    mixer = None
    pools = {}
    sample_rows = None
    if mixed:
        if "action" in kinds and any(sp[t] is None for t in (TOOL_CALL, END_TOOL_CALL)):
            ap.error("action supervision requires tool markers")
        if args.sample_pack:
            from sample_pack import load_train
            sample_rows, stats = load_train(args.sample_pack, tok, cfg.block_size)
            args.sample_pack_sha256 = stats["sha256"]
            if not args.mix:
                # Keep validation on the standard mix unless --eval-mix overrides it.
                mix = {k: v / stats["graded_tokens"] for k, v in stats["kind_tokens"].items()}
                args.graded_tokens = args.graded_tokens or stats["graded_tokens"]
        pools = sft_mix.build_pools(tok, args.data, cfg.block_size, kinds, args.examples, args.data_seed,
                                    practice=args.practice, sample_rows=sample_rows)
        if args.curriculum:
            import curriculum
            worlds = curriculum.build_worlds(tok, cfg.block_size, pools, args.data_seed)
            mixer = curriculum.Curriculum(pools["train"], mix, args.graded_tokens, args.seed,
                                          worlds, args.curriculum, args.labels_per_step,
                                          bucket_steps=args.eval_every if args.bucket_updates else 0)
        else:
            mixer = sft_mix.Mixer(pools["train"], mix, args.graded_tokens, args.seed)
        print("training shares", mix, "evaluation shares", eval_mix)
        for split, groups in pools.items():
            print(split, "distinct prompts", {k: len(v) for k, v in groups.items()})
    else:
        if args.target == "ultra":
            sp[ULTRA] = add_token(model, tok, ULTRA, [sp[ASSISTANT], sp[THINK]])
        newline_id = next(iter(tok.encode("\n").ids), -1)
        streams = {}
        for split in ("train", "val"):
            raw = np.memmap(Path(args.data) / f"{split}_chat.bin", dtype=np.uint16, mode="r")
            if raw.max() >= tok.get_vocab_size():
                ap.error(f"out-of-vocabulary token in {split}")
            ids, mask, spans = build_sft_stream(raw, sp, args.target, newline_id)
            if args.target in FOCUSED:
                streams[split] = FocusedBatches(ids, spans, sp[EOT], args.target, cfg.block_size, args.batch_size, device)
                print(f"{split}: {len(streams[split].spans):,} usable of {len(spans):,} {args.target} spans")
            else:
                if len(ids) <= cfg.block_size or not len(spans):
                    ap.error(f"{split} needs more than {cfg.block_size} tokens and at least one {args.target} span")
                streams[split] = SFTBatches(ids, mask, spans, cfg.block_size, args.batch_size, device)
                print(f"{split}: {len(ids):,} tokens, {int(mask.sum()):,} graded ({mask.mean():.1%}) in {len(spans):,} turns")

    # Retain pretraining auxiliary weights for compatibility, but train only next-token
    # cross-entropy. MTP and z-loss would otherwise add gradients outside the SFT mask.
    model.cfg = replace(cfg, mtp=0, z_loss=0.0)
    model.to(device)
    reference = None
    if args.soft_fraction is not None:
        import copy
        import soft_targets
        reference = copy.deepcopy(model).eval().requires_grad_(False)
    opt = model.configure_optimizer(args.lr, args.weight_decay)

    def loss_for(x, y):
        return model.loss_only(x, y, masked_head=args.masked_head, head_chunk_size=args.head_chunk_size)

    def lr_at(it):
        if it < args.warmup:
            return args.lr * (it + 1) / args.warmup
        p = min(1.0, (it - args.warmup) / max(1, args.max_iters - args.warmup))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * p))

    @torch.no_grad()
    def evaluate():
        model.eval()
        rng = np.random.RandomState(0)  # fixed across optimizer seeds and replays
        result = {}
        for split in ("train", "val"):
            groups = eval_mix if mixed else {args.target: 1.0}
            count = math.ceil(args.eval_iters * args.batch_size / len(groups))
            losses = {}
            for k in groups:
                if mixed:
                    batches = sft_mix.fixed_batches(pools[split][k], count, args.batch_size, device)
                else:
                    batches = (streams[split].get(rng) for _ in range(args.eval_iters))
                total, labels = 0, 0
                for x, y in batches:
                    n = (y != -1).sum()
                    total = total + loss_for(x, y) * n
                    labels = labels + n
                losses[k] = (total / labels).item()
                if not math.isfinite(losses[k]):
                    raise ValueError(f"nonfinite {split} loss for {k}")
            result[split] = sum(groups[k] * loss for k, loss in losses.items())
            result[f"{split}_by_kind"] = losses
        model.train()
        return result

    tokens_per_iter = args.batch_size * cfg.block_size
    print(f"device={device} params={model.num_params() / 1e6:.2f}M config={asdict(cfg)}")
    size = f"labels/iter={args.labels_per_step}" if args.curriculum else f"max tokens/iter={tokens_per_iter:,}"
    print(f"{size}  target={args.target}  init={args.init} (iter {ckpt.get('iter')})")

    best = float("inf")
    t0 = t_last = time.time()
    processed = 0
    graded = torch.zeros((), device=device, dtype=torch.long)
    history = []
    report = {"args": vars(args), "evals": history}
    if mixed:
        report.update(mix=mix, eval_mix=eval_mix,
                      pool_sizes={s: {k: len(v) for k, v in group.items()} for s, group in pools.items()})
    for it in range(args.max_iters + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        done = it == args.max_iters or (mixed and mixer.done)
        if it % args.eval_every == 0 or done:
            r = evaluate()
            if args.curriculum:
                passed, total = mixer.refresh(model)
                print(f"  training probe exact token matches {passed}/{total}")
            eligible = True
            if it and args.max_replay_regression is not None:
                limit = history[0]["val_by_kind"]["replay"] + args.max_replay_regression
                eligible = r["val_by_kind"]["replay"] <= limit
            history.append({"iter": it, "graded": graded.item(), "eligible": eligible, **r})
            print(f"[eval] iter {it}: train {r['train']:.3f}  val {r['val']:.3f}  (ppl {math.exp(r['val']):.1f})")
            if mixed:
                report["sampling"] = mixer.report()
                if args.curriculum:
                    report["elapsed_seconds"] = time.time() - t0
                    if history[-1]["graded"] != mixer.consumed:
                        raise RuntimeError("curriculum and actual supervised token counts differ")
                print("  val by kind", r["val_by_kind"], "graded", report["sampling"]["graded"])
            improved = eligible and r["val"] < best
            if improved:
                best = r["val"]
                report["best_iter"] = it
            if improved or (args.keep_last and done):
                state = {
                    "model": model.state_dict(), "config": asdict(cfg), "iter": it, "best_val": best,
                    "val": r["val"], "eligible": eligible, "graded": history[-1]["graded"],
                    "args": vars(args), "tokenizer": tok.to_str(), "sft_target": args.target,
                    "base": {"init": args.init, "iter": ckpt.get("iter")},
                }
                if improved:
                    atomic_save(output, state)
                    print(f"  saved {output}")
                if args.keep_last and done:
                    atomic_save(last, state)
                    print(f"  saved diagnostic candidate {last}")
            atomic_save(Path(args.out) / "sft.json", report)
        if done:
            break
        x, y = mixer.get(args.batch_size, device) if mixed else streams["train"].get(train_rng)
        processed += x.numel()
        graded += (y != -1).sum()
        if reference is None:
            loss = loss_for(x, y)
        else:
            loss = soft_targets.loss(model, reference, x, y, args.soft_fraction,
                                     head_chunk_size=args.head_chunk_size)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if it % 50 == 0:
            dt, t_last = time.time() - t_last, time.time()
            tps = processed / max(dt, 1e-9)
            processed = 0
            print(f"iter {it:5d}  loss {loss.item():.3f}  lr {lr_at(it):.2e}  {tps / 1e3:.1f}k tok/s")
    if mixed and args.graded_tokens and not mixer.done:
        print("max-iters reached before the supervised token budget")
    print(f"done in {(time.time() - t0) / 60:.1f} min, best val loss {best:.3f} at step {report['best_iter']}")


if __name__ == "__main__":
    main()
