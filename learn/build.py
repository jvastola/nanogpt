"""Build JV's standalone learning lab and a portable project kit."""
import argparse
import json
import random
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from utility_search import _sections

LIMIT = 1_000_000_000
PAGE = "JV-Learning-Lab.html"
BUNDLE = "JV-Learning-Kit.zip"
ORDER = (
    "rigid", "parallel", "optimizer", "evidence", "cache", "budget",
    "tokens", "clock", "critical", "speed", "training", "transfer",
)
DOCUMENTS = {
    "machine/README.md", "COMPUTE_MULTIPLIERS.md", "MIXING.md",
    "recipebook/AGENT_PILOT.md", "recipebook/PARALLEL_DATA.md",
    "recipebook/METAL_EVAL.md", "recipebook/TRAINING_CYCLE.md",
    "recipebook/POST_TRAINING.md", "recipebook/BENCHMARKS.md",
    "recipebook/UPSTREAM.md",
}
EXTRAS = (
    "fold_geometry.py", "machine/taskc.py", "machine/README.md",
    "machine/examples/fold.jsonl", "machine/examples/clock.task",
    "machine/examples/lookup.task", "machine/examples/fold.task",
)
NATIVE = ("fold", "tiny-machine", "clock.tsm", "lookup.tsm", "fold.tsm")


def lessons():
    by_id = {}
    for name in ("geometry", "nanochat", "application"):
        for lesson in json.loads((HERE / f"{name}.json").read_text(encoding="utf-8")):
            key = lesson["id"]
            fields = ("title", "principle", "build", "check", "example")
            if (key in by_id or lesson["track"] not in {"Geometry", "Systems", "Agents", "Nanochat"}
                    or not all(lesson.get(f) for f in fields) or len(lesson["questions"]) != 4):
                raise ValueError(f"Invalid lesson {key}")
            for stage, q in enumerate(lesson["questions"]):
                if (len(q["choices"]) != 3 or len(set(q["choices"])) != 3
                        or q["answer"] not in range(3) or not q["q"] or not q["why"]):
                    raise ValueError(f"Invalid question {key} {stage}")
                # Vary answer positions without changing the indices used in backups.
                rng = random.Random(f"jv-1/{key}/{stage}")
                q["order"] = rng.sample(range(3), 3)
            by_id[key] = lesson
    if set(by_id) != set(ORDER):
        raise ValueError("Update the lesson order to match the curriculum")
    return [by_id[key] for key in ORDER]


def embed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def render():
    guide = [s for s in _sections(ROOT) if s[0] in DOCUMENTS and len(s[3].splitlines()) > 1]
    missing = DOCUMENTS.difference(s[0] for s in guide)
    if missing:
        raise ValueError(f"Missing project documents {sorted(missing)}")
    html = (HERE / "page.html").read_text(encoding="utf-8")
    for slot, source in (("STYLE", "style.css"), ("LABS", "labs.js"), ("APP", "app.js")):
        html = html.replace(f"/*{slot}*/", (HERE / source).read_text(encoding="utf-8"))
    html = html.replace("/*LESSONS*/", embed(lessons())).replace("/*GUIDE*/", embed(guide))
    return html.encode("utf-8"), len(guide)


def build(dest, native=False):
    page, n = render()
    files = {PAGE: page, "README.md": (HERE / "README.md").read_bytes()}
    for name in EXTRAS:
        files[name] = (ROOT / name).read_bytes()
    if native:
        for name in NATIVE:
            path = "machine/dist/" + name
            files[path] = (ROOT / path).read_bytes()
    size = sum(map(len, files.values()))
    if size > LIMIT:
        raise ValueError(f"Payload exceeds {LIMIT:,} bytes")
    dest.mkdir(parents=True, exist_ok=True)
    (dest / PAGE).write_bytes(page)
    with ZipFile(dest / BUNDLE, "w") as bundle:
        for name, payload in files.items():
            info = ZipInfo("JV-Learning-Kit/" + name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            mode = 0o755 if name in ("machine/dist/fold", "machine/dist/tiny-machine") else 0o644
            info.external_attr = (0o100000 | mode) << 16
            bundle.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(dest / BUNDLE) as bundle:
        if bundle.testzip() or sum(x.file_size for x in bundle.infolist()) != size:
            raise ValueError("Archive integrity check failed")
    packed = (dest / BUNDLE).stat().st_size
    if packed + size + len(page) > LIMIT:
        raise ValueError("Combined archive, standalone page and extracted files exceed the budget")
    print(f"{len(ORDER)} skills, {len(ORDER)*4} problems, {n} guide sections")
    print(f"{dest / PAGE}  {len(page):,} bytes")
    print(f"{dest / BUNDLE}  {packed:,} bytes, {size:,} bytes expanded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Include locally built Tiny Machine programs")
    parser.add_argument("--dest", type=Path, default=ROOT / "out-learning")
    args = parser.parse_args()
    build(args.dest, args.native)
