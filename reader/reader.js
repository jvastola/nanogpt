"use strict";
const el = id => document.getElementById(id);
const fmt = n => n.toLocaleString();
let pasted = false, exact = false, agent = false, info, last, generation = 0;

function current() {
  const question = el("question").value.trim();
  if (agent) return {question};
  return {
    question,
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
  el("heading").textContent = agent ? "Agent results" : "Source matches";
  el("trace").hidden = true;
  el("steps").replaceChildren();
  el("route").textContent = el("score").textContent = "";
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
  p.textContent = agent ? "Enter a request or try an example to see the tool calls and sources." :
    pasted ? "Paste a document and ask about it." :
    exact ? "Enter a case-sensitive phrase, filename or flag." : "Type a question or try one of the examples.";
  el("matches").append(p);
  if (info) budget(null);
}

function mode(name) {
  if (el(name).getAttribute("aria-pressed") === "true") return;
  pasted = name === "paste";
  exact = name === "exact";
  agent = name === "agent";
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-pressed", String(b.id === name)));
  el("contextPanel").hidden = exact || agent;
  el("exactNote").hidden = !exact;
  el("actionPanel").hidden = !agent;
  el("source").hidden = agent;
  el("findLabel").textContent = agent ? "Run agent" : "Find sources";
  document.querySelector(".layout").classList.toggle("agent-view", agent);
  document.querySelectorAll(".example").forEach(b => b.hidden = (b.dataset.mode || "guide") !== name);
  el("pasteBox").hidden = !pasted;
  el("guideOptions").hidden = pasted;
  el("question").value = "";
  el("document").value = "";
  el("size").textContent = "";
  el("question").maxLength = agent ? 500 : exact ? 240 : 1600;
  el("question").placeholder = agent ? "What should the agent look up?" : pasted ? "Ask about the pasted text…" :
    exact ? "Find this exact text in the guides…" : "Ask a question about the project…";
  el("meta").textContent = agent ? "Local project guides only. No edits, shell commands or generated drafts." :
    pasted ? "Only the pasted document is searched." : libraryLabel();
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
  const ticket = generation;
  try {
    await navigator.clipboard.writeText(text);
    if (ticket === generation) button.textContent = "Copied";
  } catch {
    if (ticket === generation) message("Clipboard access is unavailable. Select and copy the passage directly.");
  }
}

function nearby(hit) {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Show nearby lines";
  const pre = document.createElement("pre");
  details.append(summary, pre);
  details.ontoggle = async () => {
    if (!details.open || pre.textContent) return;
    pre.textContent = "Reading…";
    try {
      const line = hit.line + (hit.focus ?? 0);
      const response = await fetch("/api/lines", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({source: hit.source, line})
      });
      if (!response.ok) throw new Error();
      const data = await response.json();
      pre.replaceChildren();
      for (const row of data.rows) {
        const node = document.createElement(row.line === line ? "mark" : "span");
        node.textContent = row.line + "  " + row.text;
        pre.append(node, "\n");
      }
      if (data.truncated) pre.append("Some long lines are shortened.");
    } catch {
      pre.textContent = "Unable to read this guide.";
    }
  };
  return details;
}

function renderAgent(result) {
  const listing = result.action === "glob";
  const rows = result.status === "ok" ? result.rows : [];
  const labels = {abstain: "Needs clarification", blocked: "Request blocked", no_match: "No match"};
  const title = listing ? "Matching guides" : "Source lines";
  el("heading").textContent = rows.length ? title + " (" + rows.length + ")" : labels[result.status] || "No results";
  el("trace").hidden = false;
  el("route").textContent = "Route · " + result.action;
  if (result.action !== "abstain" && Number.isFinite(result.score)) el("score").textContent = "Score " + result.score.toFixed(3);
  for (const step of result.steps) {
    const item = document.createElement("li");
    const tool = document.createElement("strong");
    tool.textContent = step.tool;
    const detail = document.createElement("div");
    detail.className = "mono";
    detail.textContent = step.detail;
    item.append(tool, detail);
    el("steps").append(item);
  }
  const note = document.createElement("p");
  note.className = rows.length ? "agent-note" : "empty";
  note.textContent = result.message;
  if (result.truncated) note.append(" Results shortened. Try a narrower request.");
  el("matches").replaceChildren(note);
  if (!rows.length) return;

  // Keep adjacent lines together and preserve the order returned by the tools.
  const article = document.createElement("article");
  article.className = "evidence";
  let previous;
  const citations = [];
  for (const row of rows) {
    if (row.source !== previous) {
      const source = document.createElement("h3");
      source.className = "path";
      source.textContent = row.source;
      article.append(source);
      previous = row.source;
    }
    if (Number.isInteger(row.line)) {
      const line = document.createElement("p");
      const number = document.createElement("span");
      number.textContent = row.line;
      line.append(number, row.text);
      article.append(line);
      citations.push(row.source + " · L" + row.line + "  " + row.text);
    } else citations.push(row.source);
  }
  el("matches").append(article);
  el("copy").hidden = false;
  el("copy").textContent = listing ? "Copy file names" : "Copy citations";
  last = {citations: citations.join("\n")};
}

function render(result) {
  if (exact) {
    result.matches = result.rows.map((row, i) => ({
      ...row, end: row.line, number: i + 1, excerpt: row.text, heading: ""
    }));
  }
  last = result;
  if (!exact) budget(result);
  const n = result.matches.length;
  const count = result.matches.filter(r => r.included).length;
  el("heading").textContent = exact ? "Matching lines (" + n + ")" : n ? "Source matches (" + n + ")" : "No close match";
  el("matches").replaceChildren();
  el("draft").disabled = !count;
  el("copy").hidden = !n;
  el("context").hidden = exact || !n;
  el("prompt").textContent = result.prompt || "";
  el("copy").textContent = "Copy citations";
  if (!n) {
    message(exact ? "No exact match. Check capitalization or try a shorter phrase." :
      "No passage matched closely enough. Try a specific project name, setting or phrase.");
    return;
  }
  if (!exact && !count) message("No whole passage fits with this question. Shorten it or reduce the reply budget.");
  if (exact && result.truncated) message("Results shortened. Filter by guide or search for a longer phrase.");
  for (const hit of result.matches) {
    const item = el("card").content.cloneNode(true);
    item.querySelector(".id").textContent = "[" + hit.number + "]";
    item.querySelector(".path").textContent = cite(hit);
    item.querySelector(".inclusion").textContent = exact ? "Exact match" : hit.included ? "In prompt" : "Outside window";
    item.querySelector("article").classList.toggle("included", hit.included);
    item.querySelector("h3").textContent = hit.heading;
    const body = item.querySelector("p");
    if (exact) {
      item.querySelector("h3").hidden = true;
      const phrase = el("question").value.trim();
      const parts = hit.text.split(phrase);
      body.append(parts.shift());
      for (const part of parts) {
        const mark = document.createElement("mark");
        mark.textContent = phrase;
        body.append(mark, part);
      }
    } else if (hit.number === 1 && !hit.text.includes("|")) {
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
    if (info.guide_lines && !pasted) copy.before(nearby(hit));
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
  if (!body.question) return message(agent ? "Enter a request." : "Enter a question.");
  if (pasted && !body.document.trim()) return message("Add text to search first.");
  const ticket = ++generation;
  el("find").disabled = el("draft").disabled = true;
  el("proposal").hidden = true;
  if (draft) el("draft").textContent = "Generating locally…";
  else el("matches").textContent = agent ? "Checking the request…" : "Searching…";
  try {
    const res = await fetch(agent ? "/api/agent" : exact ? "/api/lines" : draft ? "/api/draft" : "/api/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(exact ? {source: body.source, pattern: body.question} : body)
    });
    const result = await res.json();
    if (ticket !== generation) return;
    if (!res.ok) throw new Error(result.error);
    message("");
    if (agent) renderAgent(result);
    else render(result);
  } catch (error) {
    if (ticket !== generation) return;
    if (!draft) el("matches").replaceChildren();
    message(error.message);
  } finally {
    if (ticket === generation) {
      el("find").disabled = false;
      el("draft").disabled = !last?.matches?.some(r => r.included);
      el("draft").textContent = "Test an experimental draft";
    }
  }
}

function libraryLabel() {
  return info ? fmt(info.sources.length) + " guides · " + fmt(info.passages) +
    " passages. Search ranks text matches. A match alone does not verify a claim." : "";
}

el("query").onsubmit = event => { event.preventDefault(); ask(); };
document.querySelectorAll(".tabs button").forEach(button => button.onclick = () => mode(button.id));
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
  if (!last) return;
  if (agent) return copyText(el("copy"), last.citations);
  const lines = last.matches.map(hit => "[" + hit.number + "] " + cite(hit) + "\n" + hit.text);
  await copyText(el("copy"), lines.join("\n\n"));
};

async function start() {
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("Cannot read server status");
    info = await response.json();
    el("exact").hidden = !info.guide_lines;
    el("agent").hidden = info.agent !== true;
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
