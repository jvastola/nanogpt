"""Human (and Claude) reference scores for training documents, to check what the model's loss is telling us.

    uv run python label_docs.py sample --n 48          # stratified sample from data/doc_scores.jsonl
    open labels/label.html                              # score them in the browser (1-5), Export -> JSON
    uv run python label_docs.py analyze labels/*.json   # loss vs each rater, and rater vs rater

Score = how much the model should learn from this document:
  1 junk        no learnable content: injected boilerplate, logs, hashes, garbled text, name lists
  2 low         repetitive or templated: license headers, generated code, near-duplicates
  3 ok          ordinary content
  4 good        real code or a conversation with substance
  5 essential   your own voice, reasoning, or code the model should be able to write

The page hides the model's loss while you score, so it can't bias you. The sample, page and labels contain
your conversation text: labels/ is gitignored.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import sys

import numpy as np

LABEL_DIR = "labels"
TAGS = ["junk", "boilerplate", "injected", "personal voice", "code", "reasoning", "duplicate"]


def sample(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(args.data, "tokenizer.json"))
    rows = [json.loads(l) for l in open(os.path.join(args.data, "doc_scores.jsonl"))]
    rows = [r for r in rows if r["scored_tokens"] > 16]
    rng = random.Random(args.seed)
    picked = []
    per_stream = args.n // 2
    for stream in ("chat", "code"):
        rs = sorted((r for r in rows if r["stream"] == stream), key=lambda r: r["loss"])
        if not rs:
            continue
        bins = np.array_split(np.arange(len(rs)), per_stream)  # one doc per loss quantile bin
        picked += [rs[int(rng.choice(b))] for b in bins if len(b)]
    rng.shuffle(picked)
    streams = {s: np.memmap(os.path.join(args.data, f"train_{s}.bin"), dtype=np.uint16, mode="r")
               for s in ("chat", "code")}
    os.makedirs(LABEL_DIR, exist_ok=True)
    docs = []
    for i, r in enumerate(picked):
        ids = streams[r["stream"]][r["start"] : min(r["end"], r["start"] + args.max_tokens)]
        docs.append({**r, "id": f"{r['stream']}-{r['doc']}", "n": i,
                     "text": tok.decode(np.asarray(ids).tolist(), skip_special_tokens=False)})
    with open(os.path.join(LABEL_DIR, "sample.jsonl"), "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    write_page(docs)
    print(f"{len(docs)} docs -> {LABEL_DIR}/sample.jsonl and {LABEL_DIR}/label.html")


def write_page(docs):
    items = [{"id": d["id"], "stream": d["stream"], "text": d["text"]} for d in docs]
    page = f"""<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Label training docs</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mute:#6e6e73;--line:#d2d2d7;--card:#f5f5f7;--acc:#0a66d8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mute:#999;--line:#333;--card:#1c1c1e;--acc:#4ea1ff}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui;max-width:900px;margin:0 auto;padding:16px}}
pre{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;white-space:pre-wrap;word-break:break-word;max-height:55vh;overflow:auto;font-size:12.5px}}
button{{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
button.on{{background:var(--acc);color:#fff;border-color:var(--acc)}} .row{{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0}}
.mute{{color:var(--mute)}} kbd{{border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:12px}}
</style></head><body>
<h1>Label training docs</h1>
<p class=mute>Score = how much the model should learn from this doc. <b>1</b> junk · <b>2</b> low/boilerplate · <b>3</b> ok ·
<b>4</b> good · <b>5</b> essential (your voice / reasoning / code it should write). Keys: <kbd>1</kbd>–<kbd>5</kbd> score,
<kbd>←</kbd>/<kbd>→</kbd> move. Saved in this browser as you go.</p>
<div class=row><span id=pos></span><span class=mute id=stream></span><span style="flex:1"></span>
<button id=prev>← prev</button><button id=next>next →</button><button id=export>Export JSON</button></div>
<pre id=text></pre>
<div class=row id=scores></div><div class=row id=tags></div>
<input id=note placeholder="note (optional)" style="width:100%;font:inherit;padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg)">
<script>
const DOCS={json.dumps(items)};
const TAGS={json.dumps(TAGS)};
const KEY="label-docs-v1";
let labels={{}}; try{{labels=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
let i=0;
const save=()=>{{try{{localStorage.setItem(KEY,JSON.stringify(labels))}}catch(e){{}}}};
const cur=()=>labels[DOCS[i].id]||(labels[DOCS[i].id]={{score:null,tags:[],note:""}});
function render(){{
  const d=DOCS[i], l=cur();
  document.getElementById("pos").textContent=`${{i+1}} / ${{DOCS.length}} · ${{Object.values(labels).filter(x=>x.score).length}} scored`;
  document.getElementById("stream").textContent=d.stream;
  document.getElementById("text").textContent=d.text;
  document.getElementById("note").value=l.note||"";
  const s=document.getElementById("scores"); s.innerHTML="";
  [1,2,3,4,5].forEach(n=>{{const b=document.createElement("button");b.textContent=n;b.className=l.score===n?"on":"";
    b.onclick=()=>{{l.score=n;save();render()}};s.appendChild(b)}});
  const t=document.getElementById("tags"); t.innerHTML="";
  TAGS.forEach(g=>{{const b=document.createElement("button");b.textContent=g;b.className=l.tags.includes(g)?"on":"";
    b.onclick=()=>{{l.tags=l.tags.includes(g)?l.tags.filter(x=>x!==g):[...l.tags,g];save();render()}};t.appendChild(b)}});
}}
document.getElementById("note").oninput=e=>{{cur().note=e.target.value;save()}};
document.getElementById("prev").onclick=()=>{{i=Math.max(0,i-1);render()}};
document.getElementById("next").onclick=()=>{{i=Math.min(DOCS.length-1,i+1);render()}};
document.getElementById("export").onclick=()=>{{
  const out={{rater:"you",labels:Object.entries(labels).filter(([k,v])=>v.score).map(([id,v])=>({{id,...v}}))}};
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{{type:"application/json"}}));
  a.download="labels_you.json";a.click()}};
document.addEventListener("keydown",e=>{{if(e.target.id==="note")return;
  if(e.key>="1"&&e.key<="5"){{cur().score=+e.key;save();if(i<DOCS.length-1)i++;render()}}
  if(e.key==="ArrowRight"){{i=Math.min(DOCS.length-1,i+1);render()}} if(e.key==="ArrowLeft"){{i=Math.max(0,i-1);render()}}}});
render();
</script></body></html>"""
    with open(os.path.join(LABEL_DIR, "label.html"), "w") as f:
        f.write(page)


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def auc(pos_scores, neg_scores) -> float:
    """P(a random positive scores higher than a random negative)."""
    if not pos_scores or not neg_scores:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos_scores for n in neg_scores)
    return wins / (len(pos_scores) * len(neg_scores))


def analyze(args):
    docs = {d["id"]: d for d in map(json.loads, open(os.path.join(LABEL_DIR, "sample.jsonl")))}
    raters = {}
    for path in args.files:
        j = json.load(open(path))
        raters[j.get("rater", os.path.basename(path))] = {l["id"]: l for l in j["labels"] if l["id"] in docs}
    med = {s: np.median([d["loss"] for d in docs.values() if d["stream"] == s]) for s in ("chat", "code")}
    for name, labels in raters.items():
        ids = list(labels)
        score = np.array([labels[i]["score"] for i in ids])
        loss = np.array([docs[i]["loss"] for i in ids])
        memo = np.array([docs[i]["memorized"] for i in ids])
        dist = np.array([abs(docs[i]["loss"] - med[docs[i]["stream"]]) for i in ids])
        print(f"\n== {name}: {len(ids)} docs scored")
        print("  mean model loss by score: " + "  ".join(
            f"{s}: {loss[score == s].mean():.2f} (n={int((score == s).sum())})" for s in range(1, 6) if (score == s).any()))
        print(f"  spearman(score, loss)                 {spearman(score, loss):+.2f}")
        print(f"  spearman(score, -|loss - median|)     {spearman(score, -dist):+.2f}   (extremes = worse?)")
        low = [j for j in range(len(ids)) if score[j] <= 2]
        rest = [j for j in range(len(ids)) if score[j] > 2]
        print(f"  AUC: |loss - median| flags score<=2   {auc([dist[j] for j in low], [dist[j] for j in rest]):.2f}"
              "   (0.5 = no better than chance)")
        print(f"  AUC: memorized share flags score<=2   {auc([memo[j] for j in low], [memo[j] for j in rest]):.2f}")
        for stream in ("chat", "code"):
            m = np.array([docs[i]["stream"] == stream for i in ids])
            if m.sum() > 2:
                print(f"  {stream}: spearman(score, loss) {spearman(score[m], loss[m]):+.2f} (n={int(m.sum())})")
    names = list(raters)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            common = sorted(set(raters[names[a]]) & set(raters[names[b]]))
            if len(common) > 2:
                sa = [raters[names[a]][i]["score"] for i in common]
                sb = [raters[names[b]][i]["score"] for i in common]
                exact = sum(x == y for x, y in zip(sa, sb)) / len(common)
                close = sum(abs(x - y) <= 1 for x, y in zip(sa, sb)) / len(common)
                print(f"\n{names[a]} vs {names[b]}: {len(common)} shared docs, spearman {spearman(sa, sb):+.2f}, "
                      f"exact {exact:.0%}, within 1 {close:.0%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--data", default="data")
    s.add_argument("--n", type=int, default=48)
    s.add_argument("--max-tokens", type=int, default=600, help="text shown per doc")
    s.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("files", nargs="+")
    args = ap.parse_args()
    {"sample": sample, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
