"""Preflight or explicitly start the fresh eight-stream run on the training Mac."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

import torch

import optim
import train
from fixed_windows import fixed_windows
from verify_training_data import verify


def options():
    with open("mixes.toml", "rb") as f:
        mix = tomllib.load(f)["base"]["target"]
    return [
        "--data", "data", "--out", "out", "--device", "mps", "--preset", "small",
        "--recipe", "nanochat-muon", "--sampling", "shuffle", "--strict-mix", "--mix", mix,
        "--max-iters", "10000", "--save-every", "500", "--fixed-windows", "64",
    ]


def check(base):
    args = train.parse_args(options())
    data = Path(args.data)
    report = verify(data, base, args.block_size, rebuilt_chat=True)
    meta = json.loads((data / "meta.json").read_bytes())
    mix = train.parse_mix(args.mix, meta["groups"], strict=True)
    if set(mix) != set(meta["groups"]):
        raise ValueError("Expected a weight for every stream")
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    windows = fixed_windows(args.data, ["chat"], args.block_size, 256)["chat"]
    report["clean_chat_windows_of_256"] = int(windows.clean.sum())
    batch = train.Batches(args.data, list(mix), mix, args.block_size, args.batch_size,
                          args.device, seed=args.seed, sampling=args.sampling)
    torch.manual_seed(args.seed)
    cfg = train.GPTConfig(
        vocab_size=meta["vocab_size"], block_size=args.block_size, n_layer=args.n_layer,
        n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout,
        qk_norm=args.qk_norm, mlp=args.mlp, softcap=args.softcap,
    )
    model = train.GPT(cfg).to(args.device)
    optimizer = optim.build(model, args.optimizer, args.lr, args.weight_decay, args.muon_lr,
                            args.emb_lr_mult, muon_batch_size=args.muon_batch_size,
                            emb_weight_decay=args.emb_weight_decay)
    # Exercise the training shapes without applying an update or saving weights.
    x, y = batch.get("train")
    _, loss = model(x, y)
    loss.backward()
    norms = torch.stack([p.grad.detach().norm() for p in model.parameters() if p.grad is not None])
    if not torch.isfinite(loss).item() or not torch.isfinite(norms).all().item():
        raise ValueError("Nonfinite loss or gradient norm")
    report.update(device=str(x.device), batch=list(x.shape), parameters=model.num_params(),
                  optimizer=type(optimizer).__name__, finite_backward=True, updates=0)
    return report


def start():
    if Path("out").exists():
        raise SystemExit("Existing output directory. Use a fresh run directory or resume explicitly.")
    with open("train.log", "xb") as log:
        proc = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", sys.executable, "-u", "train.py", *options()],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    Path("train.pid").write_text(str(proc.pid) + "\n")
    print("Started training. Monitor train.log and out/log.csv.")


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "start"), default="check", nargs="?")
    parser.add_argument("--base", type=Path, default=Path("../nanogpt-chat/data-v3"))
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    print(json.dumps(check(args.base), indent=2), flush=True)
    if args.action == "start":
        start()
