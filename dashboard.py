"""Live dashboard for the training Mac: the current (or a past) training run, every background job
(benchmarks, model downloads, data prep, dev setup), benchmark results, and machine health.

    uv run python dashboard.py                 # http://127.0.0.1:8765
    ./remote.sh dashboard                      # run it on the remote Mac and tunnel it here

Stdlib only, no CDN assets: works on a machine with no internet. Binds to localhost by default; reach it
from another machine through an SSH tunnel rather than opening a port.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from train import PRESETS

ITER = re.compile(r"^iter\s+(\d+)\s+loss ([\d.]+)\s+lr ([\d.e+-]+)\s+([\d.]+)k tok/s")
EVAL = re.compile(r"^\[eval\] iter (\d+): train ([\d.]+)\s+val ([\d.]+)")
STREAM = re.compile(r"val_(\w+) ([\d.]+)")
BPC = re.compile(r"bpc_(\w+) ([\d.]+)")
CPT = re.compile(r"^chars/token per stream: (.*)$")
CONFIG = re.compile(r"^device=(\S+) params=([\d.]+)M config=(.*)$")
TOKENS = re.compile(r"^tokens/iter=([\d,]+)")


def proc_args(pid_file: str) -> list[str] | None:
    """Command line of the running training process tree (caffeinate -> uv -> python train.py ...)."""
    try:
        pid = int(open(pid_file).read().strip())
        os.kill(pid, 0)
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
        return shlex.split(cmd)
    except (OSError, ValueError):
        return None


def max_iters_from(args: list[str] | None) -> int | None:
    joined = " ".join(args or [])
    if "train.py" not in joined and "sft.py" not in joined:
        return None
    if "--max-iters" in args:
        return int(args[args.index("--max-iters") + 1])
    if "sft.py" in joined:
        return 1500  # sft.py default
    preset = args[args.index("--preset") + 1] if "--preset" in args else "small"
    return PRESETS[preset][5]


def _run(*cmd, timeout=3) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def system_state(root: str) -> dict:
    therm = _run("pmset", "-g", "therm")
    batt = _run("pmset", "-g", "batt")
    m = re.search(r"(\d+)%;\s*([^;]+);", batt)
    speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
    mem = re.search(r"free percentage: (\d+)%", _run("memory_pressure"))
    disk = shutil.disk_usage(os.path.expanduser("~"))
    top = []
    for line in _run("ps", "-Ao", "pcpu,pmem,comm", "-r").splitlines()[1:6]:
        parts = line.split(None, 2)
        if len(parts) == 3:
            top.append({"cpu": float(parts[0]), "mem": float(parts[1]), "name": os.path.basename(parts[2])})
    return {
        "thermal_warning": "No thermal warning" not in therm and bool(therm),
        "cpu_speed_limit": int(speed.group(1)) if speed else None,
        "battery_pct": int(m.group(1)) if m else None,
        "battery_state": m.group(2).strip() if m else None,
        "mem_free_pct": int(mem.group(1)) if mem else None,
        "load": [round(x, 2) for x in os.getloadavg()],
        "cpus": os.cpu_count(),
        "disk_free_gb": round(disk.free / 1e9),
        "disk_total_gb": round(disk.total / 1e9),
        "top": top,
    }


def _alive(pid_file: str) -> bool:
    try:
        os.kill(int(open(pid_file).read().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def _pgrep(pattern: str) -> bool:
    return bool(_run("pgrep", "-f", pattern).strip())


def _tail(path: str, n: int = 3) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8000))
            lines = f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()
    except OSError:
        return []
    lines = [l for l in lines if l.strip() and "unauthenticated requests" not in l and not l.startswith("Fetching")]
    return [l[:160] for l in lines[-n:]]


def jobs(root: str) -> list[dict]:
    """Every background job this project starts on the machine, with its state and last log lines."""
    out = []
    j = lambda name, running, log, **kw: out.append(
        {"name": name, "running": running, "log": os.path.basename(log), "tail": _tail(log), **kw})
    j("training", _alive(os.path.join(root, "train.pid")), os.path.join(root, "train.log"))
    evals_log = os.path.join(root, "evals.log")
    if os.path.exists(evals_log):
        waiting = _alive(os.path.join(root, "evals.pid")) and _alive(os.path.join(root, "train.pid"))
        j("benchmarks", _alive(os.path.join(root, "evals.pid")), evals_log,
          note="queued: starts when training ends" if waiting else "")
    models_log = os.path.join(root, "models.log")
    if os.path.exists(models_log):
        try:
            listed = [l.split("#")[0].strip() for l in open(os.path.join(root, "models.txt"))]
            total = len([l for l in listed if l])
            text = open(models_log, errors="replace").read()
            started = len(re.findall(r"^== ", text, re.M))
            failed = len(re.findall(r"!! failed", text))
        except OSError:
            total = started = failed = 0
        running = _pgrep("fetch_models.sh")
        done = max(0, started - (1 if running else 0))
        j("model downloads", running, models_log, progress=[done, total], failed=failed)
    ab_log = os.path.join(root, "ablate.log")
    if os.path.exists(ab_log):
        text = open(ab_log, errors="replace").read()
        m = re.search(r"(\d+) runs to do", text)
        total, done = (int(m.group(1)) if m else 0), len(re.findall(r"^   score ", text, re.M))
        waiting = _alive(os.path.join(root, "train.pid"))
        j("ablations", _alive(os.path.join(root, "ablate.pid")), ab_log, progress=[done, total] if total else None,
          failed=len(re.findall(r"!! failed", text)), note="queued: starts when training ends" if waiting else "")
    qdir = os.path.join(root, "queue")
    if os.path.isdir(qdir):
        ls = lambda d: sorted(os.listdir(os.path.join(qdir, d))) if os.path.isdir(os.path.join(qdir, d)) else []
        running, pending = ls("running"), ls("pending")
        done, failed = ls("done"), ls("failed")
        cmd = lambda d, f: open(os.path.join(qdir, d, f)).read().strip()[:110]
        tail = [f"now: {cmd('running', running[0])}"] if running else []
        tail += [f"next: {cmd('pending', f)}" for f in pending[:3]]
        log = os.path.join(qdir, "logs", running[0][:-4] + ".log") if running else os.path.join(root, "jobq.log")
        out.append({"name": "job queue", "running": _alive(os.path.join(root, "jobq.pid")), "log": "queue/",
                    "tail": tail + [l for l in _tail(log, 2)], "progress": [len(done), len(done) + len(pending) + len(running)],
                    "failed": len(failed), "note": f"{len(pending)} pending"})
    for name, pid, log in (("data prep", "prep.pid", "prep.log"), ("dev setup", None, "devsetup.log")):
        path = os.path.join(root, log)
        if os.path.exists(path):
            running = _alive(os.path.join(root, pid)) if pid else _pgrep("devsetup.sh")
            j(name, running, path)
    return out


def benchmarks(root: str) -> dict:
    sys.path.insert(0, os.path.join(root, "evals"))
    try:
        import summarize
        tasks, rows = summarize.collect(os.path.join(root, "evals", "results"))
    except Exception:  # noqa: BLE001 - the dashboard must keep serving
        return {"tasks": [], "rows": {}}
    return {"tasks": tasks, "rows": rows}


def ablations(root: str) -> dict:
    """Mean score per experiment over every ablations/results*.jsonl, vs the baseline's mean and seed spread."""
    recs = []
    for f in glob.glob(os.path.join(root, "ablations", "results*.jsonl")):
        for line in open(f):
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    by: dict[str, list] = {}
    for r in recs:
        by.setdefault(r["name"], []).append(r)
    base = [r["score"] for r in by.get("baseline", [])]
    b = sum(base) / len(base) if base else None
    noise = max((max(base) - min(base)) / 2, 0.002) if len(base) > 1 else 0.002
    rows = []
    for name, rs in by.items():
        s = sum(r["score"] for r in rs) / len(rs)
        scores4 = [r["score_int4"] for r in rs if r.get("score_int4") is not None]
        s4 = sum(scores4) / len(scores4) if scores4 else None
        answers = [r["answer_doc_bpt"] for r in rs if r.get("answer_doc_bpt") is not None]
        d = s - b if b is not None else None
        rows.append({"name": name, "runs": len(rs), "score": s, "delta": d, "int4": s4,
                     "answer_doc_bpt": sum(answers) / len(answers) if answers else None,
                     "verdict": "" if name == "baseline" or d is None else
                     ("better" if d < -noise else "worse" if d > noise else "within noise"),
                     "prediction": rs[0].get("prediction", "")})
    rows.sort(key=lambda r: r["score"])
    return {"baseline": b, "noise": noise, "rows": rows}


def runs(root: str) -> list[dict]:
    """train*.log files, newest first. train.log is the current (or last) run; rotated ones are older runs."""
    out = []
    for path in sorted(glob.glob(os.path.join(root, "train*.log")), key=os.path.getmtime, reverse=True):
        head = open(path, errors="replace").read(4000)
        m = re.search(r"device=\S+ params=([\d.]+)M", head)
        out.append({"log": os.path.basename(path), "mtime": os.path.getmtime(path),
                    "params_m": float(m.group(1)) if m else None, "size": os.path.getsize(path)})
    return out


def metrics(root: str, log: str = "train.log") -> dict:
    """One run: the given log only (runs with different tokenizers/streams must not be mixed). A resumed run
    also pulls its earlier evals from <out>/log.csv."""
    iters: dict[int, dict] = {}
    evals: dict[int, dict] = {}
    config, tokens_per_iter, cpt = None, None, {}
    path = os.path.join(root, os.path.basename(log))
    experiment = None
    if log == "train.log" and not os.path.exists(path):
        # An isolated sweep has one log per arm. Follow the newest without
        # combining curves or shadowing a normal training job.
        candidates = glob.glob(os.path.join(root, "ablations", "runs", "*-s*.log"))
        if candidates:
            path = max(candidates, key=os.path.getmtime)
            experiment = os.path.basename(path)[:-4]
    first = True
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            if m := ITER.match(line):
                it = int(m.group(1))
                if first:  # a run's first reading includes startup (and was miscounted after --resume)
                    first = False
                    continue
                iters[it] = {"it": it, "loss": float(m.group(2)), "lr": float(m.group(3)),
                             "tps": float(m.group(4)) * 1000}
            elif m := EVAL.match(line):
                it = int(m.group(1))
                e = {"it": it, "train": float(m.group(2)), "val": float(m.group(3))}
                e.update({f"val_{k}": float(v) for k, v in STREAM.findall(line)})
                e.update({f"bpc_{k}": float(v) for k, v in BPC.findall(line)})
                evals[it] = e
            elif m := CONFIG.match(line):
                config = {"device": m.group(1), "params_m": float(m.group(2)), "config": m.group(3)}
            elif m := TOKENS.match(line):
                tokens_per_iter = int(m.group(1).replace(",", ""))
            elif m := CPT.match(line):
                cpt = {k: float(v) for k, v in re.findall(r"(\w+) ([\d.]+)", m.group(1))}
    current = os.path.basename(log) == "train.log"
    args = proc_args(os.path.join(root, "train.pid")) if current else None
    if experiment:
        args = proc_args(os.path.join(root, "ablate.pid"))
    limit = max_iters_from(args)
    if experiment or current and not limit:
        record = os.path.join(os.path.splitext(path)[0] if experiment else os.path.join(root, "out"), "run.json")
        try:
            with open(record) as f:
                limit = json.load(f)["args"]["max_iters"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    out_dir = args[args.index("--out") + 1] if args and "--out" in args else None
    if out_dir and evals and min(evals) > 0:  # resumed: earlier evals are in the run's log.csv
        log_csv = os.path.join(root, out_dir, "log.csv")
        if os.path.exists(log_csv):
            for row in csv.DictReader(open(log_csv)):
                try:
                    it = int(row["iter"])
                    evals.setdefault(it, {"it": it, "train": float(row["train_loss"]), "val": float(row["val_loss"])})
                except (KeyError, ValueError):
                    pass
    streams = sorted({k[4:] for e in evals.values() for k in e if k.startswith("val_")})
    return {
        "log": os.path.basename(log),
        "out": out_dir,
        "iters": [iters[k] for k in sorted(iters)],
        "evals": [evals[k] for k in sorted(evals)],
        "streams": streams,
        "chars_per_token": cpt,
        "config": config,
        "tokens_per_iter": tokens_per_iter,
        "running": args is not None,
        "max_iters": limit,
        "experiment": experiment,
        "updated": time.time(),
    }


def status(root: str) -> dict:
    return {"system": system_state(root), "jobs": jobs(root), "benchmarks": benchmarks(root), "runs": runs(root),
            "ablations": ablations(root)}


PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html"), encoding="utf-8").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--root", default=".", help="directory holding train*.log, train.pid and out/")
    args = ap.parse_args()
    root = os.path.abspath(args.root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/metrics":
                log = parse_qs(url.query).get("log", ["train.log"])[0]
                body, ctype = json.dumps(metrics(root, log)).encode(), "application/json"
            elif url.path == "/api/status":
                body, ctype = json.dumps(status(root)).encode(), "application/json"
            elif url.path in ("/", "/index.html"):
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    print(f"dashboard on http://{args.host}:{args.port}  (root {root})", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
