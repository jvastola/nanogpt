"use strict";
const el = id => document.getElementById(id);
const fmt = n => n.toLocaleString();
let pasted = false, info, last, generation = 0;

function current() {
  return {
    question: el("question").value.trim(),
    reserve: Number(el("reserve").value),
    source: pasted ? "" : el("source").value,
    document: pasted ? el("document").value : ""
  };
}

function message(text) {
  el("notice").textContent = text;
  el("notice").hidden = !text;
}

function budget(result) {
  const values = [result?.evidence_tokens || 0, result?.question_and_format || 0,
    Number(el("reserve").value), result?.free ?? info.context - Number(el("reserve").value)];
  document.querySelectorAll("#meter i").forEach((part, i) => part.style.flexGrow = String(values[i]));
  el("evidence").textContent = fmt(values[0]);
  el("overhead").textContent = fmt(values[1]);
  el("unused").textContent = fmt(values[3]);
}

function reset() {
  generation++;
  last = null;
  message("");
  el("heading").textContent = "Source matches";
  el("context").hidden = el("copy").hidden = el("proposal").hidden = true;
  el("context").open = false;
  el("prompt").textContent = el("generated").textContent = el("fallback").textContent = "";
  el("copy").textContent = "Copy citations";
  el("draft").disabled = true;
  el("find").disabled = !info;
  el("draft").textContent = "Test an experimental draft";
  el("matches").replaceChildren();
  const p = document.createElement("p");
  p.className = "empty";
  p.textContent = pasted ? "Paste a document and ask about it." : "Type a question or try one of the examples.";
  el("matches").append(p);
  if (info) budget(null);
}

function mode(usePaste) {
  if (pasted === usePaste) return;
  pasted = usePaste;
  el("guide").setAttribute("aria-pressed", String(!pasted));
  el("paste").setAttribute("aria-pressed", String(pasted));
  el("pasteBox").hidden = !pasted;
  el("guideOptions").hidden = pasted;
  el("question").value = "";
  el("document").value = "";
  el("size").textContent = "";
  el("question").placeholder = pasted ? "Ask about the pasted text…" : "Ask a question about the project…";
  el("meta").textContent = pasted ? "Only the pasted document is searched." : libraryLabel();
  reset();
  el(pasted ? "document" : "question").focus();
}

function cite(hit) {
  return hit.source + " · L" + hit.line + (hit.end === hit.line ? "" : "–" + hit.end);
}

// Keep Markdown inert. Parse only complete, rectangular tables with a divider.
function showPassage(node, text, focus) {
  const lines = text.split("\n");
  const rows = lines.map(line => line.trim().slice(1, -1).split("|").map(cell => cell.trim()));
  if (lines.length >= 3 && lines.every(line => /^\|.*\|$/.test(line.trim())) &&
      rows[1].every(cell => /^:?-+:?$/.test(cell)) && rows.every(row => row.length === rows[0].length)) {
    const wrap = document.createElement("div");
    wrap.className = "table";
    const table = document.createElement("table");
    rows.forEach((row, i) => {
      if (i === 1) return;
      const tr = table.insertRow();
      if (i === focus) tr.classList.add("focus");
      for (const cell of row) {
        const td = document.createElement(i === 0 ? "th" : "td");
        td.textContent = cell.replace(/^\*\*(.+)\*\*$/, "$1").replace(/^`(.+)`$/, "$1");
        tr.append(td);
      }
    });
    wrap.append(table);
    node.replaceWith(wrap);
    return;
  }
  const query = new Set(el("question").value.toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) || []);
  const pieces = text.split(/([\p{L}\p{N}]+)/gu);
  for (const piece of pieces) {
    if (query.has(piece.toLowerCase())) {
      const mark = document.createElement("mark");
      mark.textContent = piece;
      node.append(mark);
    } else node.append(piece);
  }
}

function selection(hit) {
  if (Number.isInteger(hit.focus)) {
    const lines = hit.text.split("\n");
    const row = lines[hit.focus];
    const header = lines[1]?.match(/^\|\s*:?-+/) ? lines.slice(0, 2).join("\n") + "\n" : "";
    return {text: header + row, label: hit.source + " · L" + (hit.line + hit.focus)};
  }
  return {text: hit.excerpt, label: cite(hit)};
}

async function copyText(button, text) {
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  } catch {
    message("Clipboard access is unavailable. Select and copy the passage directly.");
  }
}

function render(result) {
  last = result;
  budget(result);
  const n = result.matches.length;
  const count = result.matches.filter(r => r.included).length;
  el("heading").textContent = n ? "Source matches (" + n + ")" : "No close match";
  el("matches").replaceChildren();
  el("draft").disabled = !count;
  el("context").hidden = el("copy").hidden = !n;
  el("prompt").textContent = result.prompt;
  el("copy").textContent = "Copy citations";
  if (!n) {
    message("No passage matched closely enough. Try a specific project name, setting or phrase.");
    return;
  }
  if (!count) message("No whole passage fits with this question. Shorten it or reduce the reply budget.");
  for (const hit of result.matches) {
    const item = el("card").content.cloneNode(true);
    item.querySelector(".id").textContent = "[" + hit.number + "]";
    item.querySelector(".path").textContent = cite(hit);
    item.querySelector(".inclusion").textContent = hit.included ? "In prompt" : "Outside window";
    item.querySelector("article").classList.toggle("included", hit.included);
    item.querySelector("h3").textContent = hit.heading;
    const body = item.querySelector("p");
    if (hit.number === 1 && !hit.text.includes("|")) {
      body.classList.add("quote");
      item.querySelector("h3").textContent = "Closest excerpt · " + hit.heading;
      showPassage(body, hit.excerpt);
      if (hit.excerpt !== hit.text) {
        const full = document.createElement("details");
        const label = document.createElement("summary");
        label.textContent = "Read the whole passage";
        const original = document.createElement("p");
        original.textContent = hit.text;
        full.append(label, original);
        body.after(full);
      }
    } else showPassage(body, hit.text, hit.focus);
    const chosen = selection(hit);
    const copy = item.querySelector(".snippet");
    if (Number.isInteger(hit.focus)) copy.textContent = "Copy matching row";
    copy.onclick = () => copyText(copy, chosen.label + "\n" + chosen.text);
    el("matches").append(item);
  }
  if (result.draft) {
    el("proposal").hidden = false;
    const best = result.matches.find(r => r.included);
    const chosen = selection(best);
    el("review").textContent = result.draft.warning ? "Draft withheld" : "Unverified draft";
    el("generated").textContent = result.draft.warning || result.draft.text;
    el("draftStats").textContent = result.draft.warning ?
      "Source [" + best.number + "] · " + chosen.label : fmt(result.draft.tokens) +
      " tokens · Check every claim against the sources.";
    el("fallback").hidden = !result.draft.warning;
    el("fallback").textContent = result.draft.warning ? chosen.text : "";
  }
}

async function ask(draft = false) {
  if (!info) return;
  const body = current();
  if (!draft) reset();
  if (!body.question) return message("Enter a question.");
  if (pasted && !body.document.trim()) return message("Add text to search first.");
  const ticket = ++generation;
  el("find").disabled = el("draft").disabled = true;
  el("proposal").hidden = true;
  if (draft) el("draft").textContent = "Generating locally…";
  else el("matches").textContent = "Searching…";
  try {
    const res = await fetch(draft ? "/api/draft" : "/api/search", {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
    });
    const result = await res.json();
    if (ticket !== generation) return;
    if (!res.ok) throw new Error(result.error);
    message("");
    render(result);
  } catch (error) {
    if (ticket !== generation) return;
    if (!draft) el("matches").replaceChildren();
    message(error.message);
  } finally {
    if (ticket === generation) {
      el("find").disabled = false;
      el("draft").disabled = !last?.matches.some(r => r.included);
      el("draft").textContent = "Test an experimental draft";
    }
  }
}

function libraryLabel() {
  return info ? fmt(info.sources.length) + " guides · " + fmt(info.passages) +
    " passages. Search ranks text matches. A match alone does not verify a claim." : "";
}

el("query").onsubmit = event => { event.preventDefault(); ask(); };
el("guide").onclick = () => mode(false);
el("paste").onclick = () => mode(true);
el("question").oninput = reset;
el("source").onchange = () => el("question").value.trim() ? ask() : reset();
el("reserve").onchange = () => last ? ask() : reset();
el("document").oninput = () => {
  reset();
  el("size").textContent = "· " + fmt(el("document").value.length) + " characters";
};
el("draft").onclick = () => ask(true);
document.querySelectorAll(".example").forEach(button => button.onclick = () => {
  el("source").value = "";
  el("question").value = button.dataset.question;
  ask();
});
el("copy").onclick = async () => {
  const lines = last.matches.map(hit => "[" + hit.number + "] " + cite(hit) + "\n" + hit.text);
  await copyText(el("copy"), lines.join("\n\n"));
};

async function start() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("Cannot read server status");
    info = await response.json();
    el("status").textContent = "Local · " + (info.parameters / 1e6).toFixed(2) + "M · " + info.device.toUpperCase();
    el("status").classList.add("ready");
    el("meta").textContent = libraryLabel();
    el("model").textContent = info.checkpoint + " · step " + info.iteration;
    el("source").add(new Option("All " + info.sources.length + " guides", ""));
    for (const path of info.sources) el("source").add(new Option(path, path));
    for (const n of [16, 32, 48, 64, 96, 128, 192, 256]) {
      if (n <= info.context / 2) el("reserve").add(new Option(String(n), n, n === 48, n === 48));
    }
    el("window").textContent = fmt(info.context) + " tokens";
    reset();
    if (!pasted && !el("question").value) {
      el("question").value = "How many M1 Ultra worker updates are skipped for timing?";
      await ask();
    }
  } catch {
    el("status").textContent = "Offline";
    message("The local reader is unavailable. Start reader_server.py and reload.");
  }
}
start();
