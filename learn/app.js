const $ = (s) => document.querySelector(s), root = $('#app');
const key = 'jv.study.1',
  day = 86400000,
  labels = ['Baseline', 'New case', 'Day review', 'Week review'];
const h = (s) =>
  String(s).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]),
  );
const tracks = [
  [
    'Geometry',
    'Rotate a tower and identify which changes invalidate its corners.',
    'rigid',
    'M4 22L4 8L13 3L22 8V22ZM4 8L13 13L22 8M13 13V22M13 3V13',
  ],
  [
    'Systems',
    'Schedule independent work and fit useful tools into one gigabyte.',
    'clock',
    'M3 13H8L13 5H23M8 13H23M8 13L13 21H23',
  ],
  [
    'Nanochat',
    'Tune the model, count fresh data and measure a real speedup.',
    'tokens',
    'M3 21L9 13L14 16L23 4M4 21H23M16 4H23V10',
  ],
  [
    'Agents',
    'Decide what evidence a tool needs and test whether a skill travels.',
    'evidence',
    'M4 4H12V12H4ZM14 14H22V22H14ZM12 8H19V14M8 12V19H14',
  ],
];
const labs = {
  rigid: 'Seraph fold',
  clock: 'Shared clock',
  tokens: 'Data coverage',
  optimizer: 'Muon vs AdamW',
  speed: 'Speedup',
  evidence: 'Agent evidence',
  budget: '1 GB budget',
};
const related = {
  cache: 'rigid',
  parallel: 'clock',
  critical: 'speed',
  training: 'evidence',
  transfer: 'rigid',
};
const byId = Object.fromEntries(lessons.map((l) => [l.id, l]));
const blank = () => ({
  v: 1,
  attempts: {},
  time: {},
  notes: {},
  builds: {},
  focus: 'All',
  seen: false,
});
const rows = (l) => db.attempts[l.id] || [];
const right = (l, i) => rows(l)[i]?.choice === l.questions[i].answer;
const sum = (ns) => ns.reduce((a, b) => a + b, 0);
const minutes = (ms) =>
  ms < 60000 ? Math.floor(ms / 1000) + ' sec' : (ms / 60000).toFixed(1) + ' min';
const date = (t) =>
  new Date(t).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
function validate(v) {
  if (
    v?.v !== 1 ||
    [v.attempts, v.time, v.notes, v.builds].some((o) =>
      !o || typeof o !== 'object' || Array.isArray(o)
    )
  ) throw Error('This file is not a Learning Lab backup.');
  const d = blank();
  d.seen = v.seen === true;
  if (tracks.some((t) => t[0] === v.focus)) d.focus = v.focus;
  for (const l of lessons) {
    const id = l.id, r = v.attempts[id] || [], t = v.time[id] || [];
    if (!Array.isArray(r) || r.length > 4 || !Array.isArray(t) || t.length > 4) {
      throw Error('Invalid history.');
    }
    d.attempts[id] = r.map((o, i) => {
      if (
        !o || ![-1, 0, 1, 2].includes(o.choice) || !Number.isSafeInteger(o.at) || o.at < 0 ||
        o.at > Date.now() + day ||
        (i && o.at < r[i - 1].at + (i === 2 ? day : i === 3 ? 6 * day : 0))
      ) throw Error('Invalid score or review time.');
      return { choice: o.choice, at: o.at };
    });
    d.time[id] = t.map((n) => {
      if (!Number.isFinite(n) || n < 0 || n > 365 * day) throw Error('Invalid study time.');
      return n;
    });
    if (typeof v.notes[id] === 'string') d.notes[id] = v.notes[id].slice(0, 2000);
    if (v.builds[id] === true && d.notes[id]?.trim()) d.builds[id] = true;
  }
  const counts = lessons.map((l) => d.attempts[l.id].length);
  if (counts.includes(0) && counts.some((n) => n > 1)) throw Error('Missing baseline.');
  return d;
}
let db = blank(), persistent = true, pausedSave = false;
function warn(s) {
  $('#alert').textContent = s;
}
try {
  let prev = localStorage.getItem(key);
  if (prev) db = validate(JSON.parse(prev));
} catch {
  pausedSave = true;
  warn(
    'Saved history could not be read. This session will stay in memory. Export a backup from Progress.',
  );
}
function save() {
  try {
    if (pausedSave) throw Error();
    localStorage.setItem(key, JSON.stringify(db));
  } catch {
    if (persistent) {
      warn('Storage unavailable. Use Progress to export a backup before you close the page.');
    }
    persistent = false;
  }
  $('#saveTag').textContent = persistent ? 'Saved locally' : 'Session only';
}
save();
let active = null, last = performance.now(), touch = last;
function tally() {
  const now = performance.now(), dt = now - last;
  last = now;
  if (!active || document.hidden || now - touch > 90000 || dt > 6000) return;
  const [id, i] = active;
  const t = db.time[id] ??= [0, 0, 0, 0];
  while (t.length < 4) t.push(0);
  t[i] += Math.max(0, Math.round(dt));
  save();
}
for (const ev of ['pointerdown', 'keydown', 'scroll', 'pointermove']) {
  window.addEventListener(ev, () => touch = performance.now(), { passive: true });
}
document.addEventListener('visibilitychange', () => {
  last = performance.now();
  if (!document.hidden) touch = last;
});
window.addEventListener('pagehide', tally);
setInterval(tally, 2000);
function screen(kind, html, track = null) {
  tally();
  active = track;
  last = touch = performance.now();
  document.querySelectorAll('nav button').forEach((b) =>
    b.setAttribute('aria-current', b.dataset.page === kind ? 'page' : 'false')
  );
  root.innerHTML = html;
  root.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}
function due(l) {
  const a = rows(l);
  if (a.length === 2) return a[1].at + day;
  if (a.length === 3) return Math.max(a[1].at + 7 * day, a[2].at + 6 * day);
  return Infinity;
}
const count = (i) => lessons.filter((l) => rows(l)[i]).length;
function next() {
  const ready = lessons.filter((l) => due(l) <= Date.now()).sort((a, b) => due(a) - due(b));
  if (ready.length) return ready[0];
  const unknown = lessons.find((l) => !rows(l).length);
  if (unknown) return unknown;
  const score = (l) => (right(l, 0) ? 0 : 2) + (db.focus === l.track ? 1 : 0);
  return lessons.filter((l) => rows(l).length === 1).sort((a, b) => score(b) - score(a))[0];
}
function stateText(l) {
  const i = rows(l).length;
  if (!i) return 'Baseline';
  if (i === 1) {
    return count(0) < lessons.length ? 'Saved' : right(l, 0) ? 'Try a new case' : 'Learn next';
  }
  if (i === 4) return right(l, 3) ? 'Week check passed' : 'Revisit the rule';
  return due(l) <= Date.now() ? labels[i] + ' due' : date(due(l));
}
function card(t, i) {
  const [name, desc, id, icon] = t;
  const group = lessons.filter((l) => l.track === name);
  return '<button class="card" data-group="' + name + '"><span class="mark m' + i +
    '"><svg viewBox="0 0 26 26" aria-hidden="true"><path d="' + icon + '"/></svg></span><h3>' + name +
    '</h3><p>' + desc + '</p><span class="foot">' + group.length +
    ' skills <span>↗</span></span></button>';
}
function item(l) {
  return '<button class="lesson" data-item="' + l.id + '"><span class="num">' +
    String(lessons.indexOf(l) + 1).padStart(2, '0') + '</span>' + l.title + '<span class="fine">' +
    stateText(l) + '</span></button>';
}
function startButton(text) {
  return '<button class="primary" data-next>' + text + ' <span aria-hidden="true">→</span></button>';
}
function today() {
  const n = count(0), total = lessons.length, l = next(), i = l ? rows(l).length : 0;
  const first = n === 0, base = n < total;
  const nextDue = Math.min(...lessons.map(due));
  const title = first
    ? 'What stays fixed when space bends?'
    : base
    ? 'Pick up where you left off.'
    : l
    ? l.title
    : nextDue < Infinity
    ? 'Let the ideas settle.'
    : 'Put a skill to work.';
  const copy = base
    ? 'Start with your Seraph city. Test the same ideas in parallel code, AI training and a one-gigabyte computer. Your first ' +
      total + ' answers set a baseline.'
    : l
    ? (i >= 2
      ? 'A new problem is ready. Try it from memory before you open the field guide.'
      : right(l, 0)
      ? 'You solved the first version. Find out whether the same idea works in a different setting.'
      : 'You missed this on the baseline. Work through one example and try a new problem.')
    : nextDue < Infinity
    ? 'Your next review opens ' + date(nextDue) +
      '. In the meantime, try a project and record what happened.'
    : 'All four rounds are complete. Revisit a missed skill or add a real build to your record.';
  const caption = first
    ? '01 &nbsp; / &nbsp; Personal baseline'
    : base
    ? n + ' of ' + total + ' answered'
    : l
    ? l.track + ' &nbsp; / &nbsp; ' + labels[i]
    : 'Project practice';
  const action = first
    ? 'Start baseline'
    : base
    ? 'Continue baseline'
    : i >= 2
    ? 'Start review'
    : 'Continue learning';
  screen(
    'today',
    '<div class="hero"><div><small>' + caption + '</small><h1>' + title + '</h1><p>' + copy +
      '</p><div class="row">' +
      (l
        ? startButton(action)
        : '<button class="primary" data-page="progress">See your progress →</button>') +
      '<button class="text" data-lab="rigid">Explore the fold ↗</button></div></div><div class="scene">' +
      foldArt() + '</div></div>' +
      '<section class="section"><div class="spread"><h2>Your learning path</h2><span class="fine">' +
      total + ' skills &nbsp;·&nbsp; ' + (total * 4) + ' questions &nbsp;·&nbsp; ' +
      Object.keys(labs).length + ' labs</span></div><div class="cards">' + tracks.map(card).join('') +
      '</div></section>' +
      (base
        ? '<div class="note"><b>How fast do you learn?</b> Start without notes. Compare your first answers with new cases after practice, then check again after a day and a week. You can pause at any time.</div>'
        : '<section class="section"><div class="spread"><h2>Practice queue</h2><label class="fine">Prefer &nbsp;<select id="focus">' +
          ['All', ...tracks.map((t) => t[0])].map((t) =>
            '<option ' + (db.focus === t ? 'selected' : '') + '>' + t + '</option>'
          ).join('') +
          '</select></label></div><p class="fine">Due reviews come first, then missed skills. Your preference breaks ties.</p>' +
          lessons.slice().sort((a, b) => Number(b === l) - Number(a === l)).map(item).join('') +
          '</section>'),
  );
  if ($('#focus')) {
    $('#focus').onchange = (e) => {
      db.focus = e.target.value;
      save();
      today();
    };
  }
}
function group(name) {
  const t = tracks.find((t) => t[0] === name), g = lessons.filter((l) => l.track === name);
  screen(
    'today',
    '<div class="focus"><button class="text" data-page="today">← All topics</button><div class="heading"><h1>' +
      name + '</h1><p>' + t[1] + '</p></div>' + g.map(item).join('') +
      '<div class="note">Open a skill to work on it. Complete the baseline before viewing the worked examples.</div></div>',
  );
}
function openItem(l) {
  const i = rows(l).length;
  if (!i || due(l) <= Date.now()) return quiz(l);
  if (count(0) < lessons.length) return today();
  if (i === 1) return study(l);
  review(l);
}
function step() {
  const l = next();
  if (!l) return today();
  openItem(l);
}
function choiceText(l, i) {
  const q = l.questions[i], a = rows(l)[i];
  return a.choice === -1 ? 'Not sure' : q.choices[a.choice];
}
function quiz(l) {
  const i = rows(l).length;
  if (i >= 4 || i >= 2 && due(l) > Date.now()) return today();
  const q = l.questions[i], n = count(i), label = labels[i];
  const note = i === 0
    ? 'Start from memory. You’ll get explanations after the baseline.'
    : i === 1
    ? 'Apply the principle to a different problem.'
    : 'Try without notes. Only your first answer counts.';
  screen(
    'today',
    '<div class="focus"><div class="spread"><small>' + label + ' &nbsp; / &nbsp; ' + l.track +
      '</small><span class="fine">' + (n + 1) + ' of ' + lessons.length +
      '</span></div><div class="progress"><i style="width:' + 100 * n / lessons.length +
      '%"></i></div><section class="question"><h1>' + h(q.q) + '</h1>' +
      q.order.map((k, pos) =>
        '<button class="option" data-answer="' + k + '"><span>' + 'ABC'[pos] + '</span>' +
        h(q.choices[k]) + '</button>'
      ).join('') +
      '<button class="text" data-answer="-1">I’m not sure</button></section><div class="spread"><p class="fine">' +
      note + '</p><button class="text" data-page="today">Pause session</button></div></div>',
    [l.id, i],
  );
  root.querySelectorAll('[data-answer]').forEach((b) =>
    b.onclick = () => {
      if (rows(l).length !== i) return;
      tally();
      active = null;
      (db.attempts[l.id] ??= []).push({ choice: +b.dataset.answer, at: Date.now() });
      save();
      if (i === 0) {
        if (count(0) < lessons.length) step();
        else baselineDone();
      } else feedback(l, i);
    }
  );
}
function baselineDone() {
  const ok = lessons.filter((l) => right(l, 0)).length, l = next();
  screen(
    'today',
    '<section class="focus"><small>Baseline recorded</small><h1>' + ok + ' of ' + lessons.length +
      ' on the first try</h1><p class="big">' +
      (ok === lessons.length
        ? 'You answered every first case correctly. The next problems test whether the rule travels.'
        : 'We’ll start with what you missed. Each skill gets a worked example and a new application.') +
      '</p><div class="panel"><small>Up next</small><h2>' + l.title + '</h2><div class="row">' +
      startButton('Start practice') +
      '<button class="text" data-page="progress">See breakdown</button></div></div></section>',
  );
}
function grade(l, i) {
  const q = l.questions[i], ok = right(l, i);
  return '<div class="grade ' + (ok ? 'ok' : '') + '"><b>' + (ok ? 'Correct · ' : 'Answer · ') +
    h(q.choices[q.answer]) + '</b>' +
    (!ok ? '<p>Your response was “' + h(choiceText(l, i)) + '”.</p>' : '') + '<p>' + h(q.why) +
    '</p></div>';
}
function study(l) {
  screen(
    'today',
    '<div class="focus"><div class="spread"><small>' + l.track +
      ' / Practice</small><button class="text" data-page="today">Pause session</button></div><div class="panel"><h1>' +
      l.title + '</h1><p class="big">' + h(l.principle) + '</p><h3>The first case</h3><p>' +
      h(l.questions[0].q) + '</p>' + grade(l, 0) + '<h3>Worked example</h3><p>' + h(l.example) +
      '</p><div class="row"><button class="primary" id="fresh">Try a new case →</button><button class="text" data-from="' +
      l.id + '" data-lab="' + (related[l.id] || l.id) + '">Try the lab</button></div></div></div>',
    [l.id, 1],
  );
  $('#fresh').onclick = () => quiz(l);
}
function feedback(l, i) {
  const d = due(l);
  screen(
    'today',
    '<div class="focus"><small>' + l.track + ' / ' + labels[i] + '</small><div class="panel"><h1>' +
      l.title + '</h1><p>' + h(l.questions[i].q) + '</p>' + grade(l, i) + '<p>' + h(l.principle) +
      '</p><div class="row">' +
      (next()
        ? startButton('Next skill')
        : '<button class="primary" data-page="today">Finish session</button>') +
      '<button class="text" data-item="' + l.id +
      '">Open project exercise</button></div></div><p class="fine">' +
      (d < Infinity
        ? 'Next check for this skill opens ' + date(d) + '.'
        : 'Week check recorded. Keep practicing with new projects.') +
      '</p></div>',
  );
}
function review(l) {
  const i = rows(l).length;
  screen(
    'today',
    '<div class="focus"><button class="text" data-page="today">← Learning path</button><div class="panel"><small>' +
      l.track + ' / Build</small><h1>' + l.title + '</h1><p class="big">' + h(l.principle) +
      '</p><h3>Try it in a project</h3><p>' + h(l.build) +
      '</p><details><summary>How to verify it</summary><p>' + h(l.check) +
      '</p></details><h3>Evidence</h3><label for="evidence" class="fine">What did you predict, and what actually happened?</label><textarea id="evidence" maxlength="2000" placeholder="Record a measurement, a failed prediction or a link to your own work.">' +
      h(db.notes[l.id] || '') + '</textarea><label class="fine"><input id="passed" type="checkbox" ' +
      (db.builds[l.id] ? 'checked' : '') +
      '> I verified the result against the check above.</label>' +
      '<div class="row"><button class="primary" data-from="' + l.id + '" data-lab="' +
      (related[l.id] || l.id) +
      '">Open related lab</button><button class="text" data-page="today">Back to today</button></div>' +
      '<h3>Answered cases</h3>' +
      rows(l).map((a, k) =>
        '<details><summary>' + labels[k] + ' · ' + (right(l, k) ? 'Correct' : 'Revisit') +
        '</summary><p>' + h(l.questions[k].q) + '</p>' + grade(l, k) + '</details>'
      ).join('') + '</div><p class="fine">' +
      (i < 4 ? 'Next check opens ' + date(due(l)) + '.' : 'All checks recorded.') + '</p></div>',
  );
  const update = () => {
    db.notes[l.id] = $('#evidence').value;
    $('#passed').disabled = !db.notes[l.id].trim();
    if ($('#passed').disabled) $('#passed').checked = false;
    db.builds[l.id] = $('#passed').checked;
    save();
  };
  $('#evidence').oninput = update;
  $('#passed').onchange = update;
  update();
}

function flagPreview() {
  if (count(0) < lessons.length && !db.seen) {
    db.seen = true;
    save();
  }
}
function showLab(id = 'rigid', from = '') {
  flagPreview();
  screen(
    'labs',
    '<div class="heading"><small>Interactive experiments</small><h1>Make a prediction.</h1><p>Change one input, check the result and explain the difference. Lab time is separate from quiz time.</p></div>' +
      '<div class="tabs">' +
      Object.entries(labs).map(([k, name]) =>
        '<button data-from="' + from + '" data-lab="' + k + '" aria-pressed="' + (id === k) + '">' +
        name + '</button>'
      ).join('') + '</div><div id="lab"></div>' +
      '<div class="section row">' +
      (from
        ? '<button class="primary" data-item="' + from + '">Back to ' +
          (rows(byId[from]).length === 1 ? 'example' : 'project') + '</button>'
        : next()
        ? startButton('Resume session')
        : '') +
      '<button class="text" data-page="today">Back to your path</button></div>',
  );
  const el = $('#lab');
  if (id === 'rigid') mountFold(el);
  else if (id === 'clock') mountClock(el);
  else if (id === 'evidence') mountEvidence(el);
  else if (id === 'optimizer') mountOptimizer(el);
  else mountNumbers(el, id);
}
function fieldGuide() {
  flagPreview();
  screen(
    'guide',
    '<div class="focus"><div class="heading"><small>From your repository</small><h1>Field guide</h1><p>Look up the rules and experiments behind the labs. Each excerpt includes the original file and line number.</p></div><label for="search">Search ' +
      guide.length + ' sections</label>' +
      '<input type="search" id="search" placeholder="Try Muon, fold, agent, or token budget">' +
      '<div class="row">' +
      ['Muon', 'fold', 'agent', 'token budget', 'Metal'].map((q) =>
        '<button class="text" data-query="' + q + '">' + q + '</button>'
      ).join('') + '</div><div id="docs"></div></div>',
  );
  function find() {
    const words = [...new Set($('#search').value.toLowerCase().split(/\s+/).filter(Boolean))];
    const scored = guide.map(([path, line, title, body]) => {
      const hay = (path + ' ' + title + ' ' + body).toLowerCase();
      return {
        path,
        line,
        title,
        body,
        score: words.every((w) => hay.includes(w))
          ? words.filter((w) => title.toLowerCase().includes(w)).length
          : -1,
      };
    }).filter((x) => x.score >= 0).sort((a, b) => b.score - a.score);
    $('#docs').innerHTML = '<p class="fine" role="status">' +
      (scored.length ? scored.length + ' sections' : 'No sections found. Try a shorter query.') +
      '</p>' +
      scored.map((x) =>
        '<details class="doc"><summary>' + h(x.title) + '<span>' + h(x.path) + ' · line ' + x.line +
        '</span></summary><pre>' + h(x.body) + '</pre></details>'
      ).join('');
  }
  $('#search').oninput = find;
  root.querySelectorAll('[data-query]').forEach((b) =>
    b.onclick = () => {
      $('#search').value = b.dataset.query;
      find();
    }
  );
  find();
}
const through = (l, i) => sum((db.time[l.id] || []).slice(0, i + 1));
function matched(i) {
  const checked = lessons.filter((l) => rows(l)[i]);
  const missed = checked.filter((l) => !right(l, 0));
  const recovered = missed.filter((l) => right(l, i));
  const ms = sum(missed.map((l) => through(l, i)));
  return {
    total: checked.length,
    initial: checked.length - missed.length,
    correct: checked.filter((l) => right(l, i)).length,
    missed: missed.length,
    recovered: recovered.length,
    ms,
    rate: missed.length >= 3 && ms >= 60000 && recovered.length ? ms / recovered.length : null,
  };
}
function progress() {
  tally();
  active = null;
  const base = count(0) === lessons.length, a = matched(2), w = matched(3), b = matched(1);
  const stats = labels.map((s, i) => {
    const n = count(i), ok = lessons.filter((l) => right(l, i)).length;
    return '<div class="panel"><small>' + s + '</small><strong>' + (n ? ok + ' / ' + n : '—') +
      '</strong><span class="fine">' + (n ? 'correct of answered' : 'Pending') + '</span></div>';
  }).join('');
  const paired = (s, m) =>
    m.total
      ? '<p><b>' + s + '</b> · ' + m.initial + ' / ' + m.total + ' correct at baseline → ' +
        m.correct + ' / ' + m.total + ' on new problems for those same skills.' +
        (m.missed ? ' You recovered ' + m.recovered + ' of ' + m.missed + ' initial misses.' : '') +
        '</p>'
      : '';
  const ms = sum(lessons.map((l) => through(l, 3)));
  const fewMisses = base && lessons.filter((l) => !right(l, 0)).length < 3;
  const title = a.rate
    ? minutes(a.rate) + ' per skill recovered after a day'
    : 'How fast am I learning?';
  const timeText = a.rate
    ? 'You spent ' + minutes(a.ms) + ' across ' + a.missed + ' initially missed skills and solved ' +
      a.recovered + ' of their day reviews.'
    : fewMisses
    ? 'You missed fewer than three skills. There are too few initial misses to estimate a rate. Try the project exercises and track how many you can verify from memory.'
    : 'The first estimate needs day reviews on at least three skills you missed at baseline, one correct day review among those, and a minute of measured work on that group.';
  const weekText = w.rate
    ? '<p>Including the time through the week review, you spent ' + minutes(w.rate) +
      ' per initially missed skill solved that week.</p>'
    : '';
  const cases = lessons.map((l) =>
    '<tr><td><button class="text" data-item="' + l.id + '">' + h(l.title) + '</button></td>' +
    labels.map((_, i) =>
      !rows(l)[i]
        ? '<td>—</td>'
        : !base
        ? '<td>Saved</td>'
        : right(l, i)
        ? '<td class="oktxt">Correct</td>'
        : '<td class="badtxt">' + (rows(l)[i].choice === -1 ? 'Unsure' : 'Miss') + '</td>'
    ).join('') +
    '<td>' + minutes(through(l, 3)) + '</td><td>' + stateText(l) + '</td><td>' +
    (db.builds[l.id] ? 'Checked' : db.notes[l.id] ? 'Draft' : '—') + '</td></tr>'
  ).join('');
  const builds = lessons.filter((l) => db.builds[l.id]).length;
  screen(
    'progress',
    '<div class="heading"><small>Your record &nbsp; / &nbsp; JV</small><h1>What stuck?</h1><p>' +
      minutes(ms) + ' measured so far &nbsp; · &nbsp; ' + builds + ' of ' + lessons.length +
      ' project checks marked complete by you</p></div>' +
      (base
        ? '<div class="stats">' + stats + '</div>'
        : '<div class="note">' + count(0) + ' of ' + lessons.length +
          ' baseline answers recorded. Scores appear after the last one.</div>') +
      '<div class="cols section"><section class="panel"><h2 id="rate">' + title + '</h2><p>' +
      timeText + '</p>' + weekText +
      '<details><summary>What counts as time?</summary><p>Time includes questions and worked examples through the relevant review, including misses. Hidden tabs, long pauses, lab time, the guide and outside work are excluded. Results describe these questions only. Difficulty, guessing and prior practice all matter.</p></details></section>' +
      '<section class="panel"><h2>Same skills, new cases</h2>' +
      (b.total
        ? paired('Practice', b) + paired('Day', a) + paired('Week', w)
        : '<p>First, answer one question per skill without help. After practice, each new case is compared with your first attempt on that skill.</p>') +
      (db.seen
        ? '<p class="fine">You opened a lab or the guide before finishing the baseline. Some problems may have been familiar.</p>'
        : '') +
      '</section></div>' +
      '<section class="section panel"><div class="spread"><h2>Skill history</h2>' +
      (next() ? startButton('Resume session') : '') +
      '</div><p>Choose a skill to continue. Once you’ve tried its new case, you can record a project result. A due review opens first.</p><div class="scroll"><table><thead><tr><th>Skill</th>' +
      labels.map((x) => '<th>' + x + '</th>').join('') +
      '<th>Time</th><th>Next</th><th>Build</th></tr></thead><tbody>' + cases +
      '</tbody></table></div></section>' +
      '<section class="section panel"><h2>Keep your record</h2><p>Save a backup before moving this file, changing browsers or clearing site data. A backup contains your answers, time and notes. Keep it private.</p><div class="row"><button class="primary" id="backup">Export backup</button><button class="outline" id="load">Restore backup</button></div></section>',
  );
  const headers = [...root.querySelectorAll('thead th')].map((th) => th.textContent);
  root.querySelectorAll('tbody td').forEach((td) => td.dataset.label = headers[td.cellIndex]);
  $('#backup').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(db)], { type: 'application/json' }));
    a.download = 'jv-learning.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };
  $('#load').onclick = () => $('#restore').click();
}
$('#restore').onchange = async (e) => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  try {
    if (file.size > 300000) throw Error();
    const saved = validate(JSON.parse(await file.text()));
    if (!confirm('Replace this device’s current answers, times and notes with this backup?')) return;
    active = null;
    db = saved;
    pausedSave = false;
    persistent = true;
    warn('');
    save();
    progress();
    if (persistent) warn('Restored your local backup.');
  } catch {
    warn('Could not read a valid Learning Lab backup. Your existing record is unchanged.');
    window.scrollTo(0, 0);
  }
};
document.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  const d = b.dataset;
  if (d.page) ({ today, labs: showLab, guide: fieldGuide, progress })[d.page]();
  else if ('next' in d) step();
  else if (d.group) group(d.group);
  else if (d.item) openItem(byId[d.item]);
  else if (d.lab) showLab(d.lab, d.from);
});
today();
