// A section of the Seraph city. Same units and 9 m flat region as fold_geometry.py.
function point(x, h, bend, anchor = null) {
  const base = anchor === null ? x : anchor, d = x - base;
  if (!bend) return [x, h];
  const r = 1000 / bend, flat = Math.min(base, 9), a = (base - flat) / r;
  return [
    flat + (r - h) * Math.sin(a) + d * Math.cos(a),
    r - (r - h) * Math.cos(a) + d * Math.sin(a),
  ];
}
function corners({ anchor, bend, rigid }) {
  return [[-4, 0], [4, 0], [4, 20], [-4, 20]].map(([u, h]) =>
    point(anchor + u, h, bend, rigid ? anchor : null)
  );
}
function lengthOf(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}
function foldArt(cfg = { bend: 18, rigid: true, anchor: 42, paint: 0 }) {
  const { bend, rigid, anchor, paint } = cfg, hot = paint ? '#ff9387' : '#ffd076';
  const scale = 6.4, xy = ([x, y]) => [44 + x * scale, 276 - y * scale];
  const pair = (p) => p.map((n) => n.toFixed(2)).join(',');
  const path = (ps) => ps.map((p, i) => (i ? 'L' : 'M') + pair(p)).join('');
  const poly = (ps, c, f, w = 1) =>
    '<path d="' + path(ps) + 'Z" stroke="' + c + '" fill="' + f + '" stroke-width="' + w + '"/>';
  const line = (ps, c, w = 1, dash = '') =>
    '<path d="' + path(ps) + '" fill="none" stroke="' + c + '" stroke-width="' + w +
    '" stroke-dasharray="' + dash + '"/>';
  const dot = (p, r, c) =>
    '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="' + r + '" fill="' + c + '"/>';
  const ground = (x, y = 0) => xy(point(x, y, bend));
  const range = (n, fn) => Array.from({ length: n }, (_, i) => fn(i));
  const tower = (x, w, h, focus = false, dim = false) => {
    const v = (u, t) => xy(point(x + w * u, h * t, bend, focus && !rigid ? null : x));
    const ps = [v(-.5, 0), v(.5, 0), v(.5, 1), v(-.5, 1)];
    const move = (p) => [p[0] + (focus ? 11 : 5), p[1] - (focus ? 8 : 4)];
    const c = focus ? hot : dim ? '#34606c' : '#78bebc';
    let s = poly([ps[1], move(ps[1]), move(ps[2]), ps[2]], c, focus ? '#573f26' : '#112e40');
    s += poly([ps[2], move(ps[2]), move(ps[3]), ps[3]], c, focus ? hot : '#45878c');
    s += poly(ps, c, focus ? '#4b4331' : dim ? '#102b3a' : '#143c49', focus ? 1.8 : 1);
    for (let z = 2; z < h; z += 2) s += line([v(-.5, z / h), v(.5, z / h)], c, .5);
    const n = focus ? 4 : 2;
    for (let i = 1; i < n; i++) s += line([v(i / n - .5, 0), v(i / n - .5, 1)], c, .65);
    if (focus) {
      s += line([v(0, 0), v(0, 1.16)], hot, .9, '4 4');
      for (const p of ps) s += dot(p, 2.6, hot);
      const p = v(0, 0);
      s += '<circle cx="' + p[0] + '" cy="' + p[1] + '" r="8" fill="#132b39" stroke="' + hot + '"/>' +
        dot(p, 3, hot);
    }
    return s;
  };
  const g = range(112, (i) => ground(i - 10));
  let s =
    '<svg viewBox="0 0 560 330" role="img" aria-label="A section of the Seraph city. The highlighted tower follows the slope of the folded ground." xmlns="http://www.w3.org/2000/svg"><defs><pattern id="cross" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M0 24V0H24" stroke="#406273" fill="none" opacity=".39"/><path d="M0 0H2M0 0V2" stroke="#89b7bf" opacity=".45"/></pattern><radialGradient id="bgg"><stop stop-color="#184556"/><stop offset="1" stop-color="#0c2535"/></radialGradient></defs><rect width="560" height="330" fill="url(#bgg)"/><rect width="560" height="330" fill="url(#cross)"/>';
  for (let i = 0; i < 41; i++) {
    s += dot([20 + (i * 137) % 505, 42 + (i * i * 127) % 154], .6 + i % 2 * .38, '#9bc7c7');
  }
  for (const d of [12, 24]) s += line(range(102, (i) => ground(i - 9, d)), '#477a80', .9, '3 5');
  const a = ground(anchor);
  s += line([[a[0], a[1]], [a[0], a[1] - 165]], '#89bbbd', 1, '3 4');
  for (let i = 0; i < 13; i++) {
    let x = i * 6.5;
    if (Math.abs(x - anchor) > 6) {
      s += tower(x, 4 + (i % 3), [6, 11, 8, 14, 10, 7, 11, 8, 5, 13, 6, 7, 4][i], false, true);
    }
  }
  for (
    let [x, w, h] of [
      [-3, 5, 8],
      [4, 6, 12],
      [12, 6, 7],
      [20, 6, 15],
      [27, 5, 6],
      [34, 4, 9],
      [42, 6, 8],
      [50, 5, 7],
      [58, 5, 11],
      [66, 6, 6],
      [74, 5, 10],
      [82, 4, 5],
    ]
  ) {
    if (Math.abs(x - anchor) > 7.5) s += tower(x, w, h);
  }
  s += poly([...g, [700, 335], [-100, 335]], 'none', '#0b2233');
  for (let j = 1; j < 10; j++) s += line(range(105, (i) => ground(i - 10, -1.3 * j)), '#245061', .85);
  for (let j = -5; j < 100; j += 3) s += line([ground(j), ground(j, -15)], '#295668', .8);
  s += line(g, '#8fe2d0', 2);
  s += tower(anchor, 8, 20, true);
  s +=
    '<g font-family="ui-monospace,monospace" font-size="10" letter-spacing="1.3" fill="#bad9db"><text x="22" y="27">SERAPH  /  SECTION 01</text><text x="22" y="45">' +
    bend + ' mrad/m</text></g>';
  s +=
    '<g fill="#acd7d6" font-family="ui-monospace,monospace" font-size="10" letter-spacing="1"><path d="M19 305h64m-64 -4v8m64 -8v8" fill="none" stroke="#a4c9c9"/><text x="92" y="308">10 m</text><text x="538" y="308" text-anchor="end" fill="' +
    hot + '">●  ANCHOR ' + anchor + ' m</text></g></svg>';
  return s;
}
function mountFold(el) {
  const cfg = { bend: 18, rigid: true, anchor: 42, paint: 0 };
  let saved = '';
  el.innerHTML =
    '<div class="labgrid"><div><div id="scene" class="scene"></div><div class="strip" id="dims" aria-live="polite"></div></div><div class="controls"><h2>Bend the city</h2><p>Predict what will happen to an 8 m roof. Try both methods at maximum bend, then repaint the tower.</p><div class="toggle"><button id="frame">Rigid</button><button id="warp">Warp</button></div><label for="bend">Bend <output id="bendval"></output></label><input type="range" id="bend" min="0" max="24" value="18"><label for="anchor">Anchor <output id="anchorval"></output></label><input type="range" id="anchor" min="26" max="54" value="42"><div class="row"><button id="commit" class="primary">Cache corners</button><button id="paint" class="outline">Repaint</button></div><div class="result" id="hit" aria-live="polite"></div></div></div>';
  function draw() {
    $('#scene').innerHTML = foldArt(cfg);
    const p = corners(cfg);
    $('#dims').innerHTML = reading('Base', lengthOf(p[0], p[1]).toFixed(3) + ' m') +
      reading('Roof', lengthOf(p[2], p[3]).toFixed(3) + ' m') + reading('Original', '8.000 m');
    $('#frame').setAttribute('aria-pressed', cfg.rigid);
    $('#warp').setAttribute('aria-pressed', !cfg.rigid);
    $('#bendval').textContent = cfg.bend + ' mrad/m';
    $('#anchorval').textContent = cfg.anchor + ' m';
    $('#hit').textContent = !saved
      ? 'No corners saved yet.'
      : saved === key()
      ? 'Reuse. Every input to the corner calculation still matches.'
      : 'Refresh. A geometry input changed. Restore it to recover the old result.';
  }
  const key = () => [cfg.bend, cfg.anchor, cfg.rigid].join('/');
  for (const k of ['bend', 'anchor']) {
    $('#' + k).oninput = (e) => {
      cfg[k] = +e.target.value;
      draw();
    };
  }
  $('#frame').onclick = () => {
    cfg.rigid = true;
    draw();
  };
  $('#warp').onclick = () => {
    cfg.rigid = false;
    draw();
  };
  $('#paint').onclick = () => {
    cfg.paint = 1 - cfg.paint;
    draw();
  };
  $('#commit').onclick = () => {
    saved = key();
    draw();
  };
  draw();
}
function reading(k, v) {
  return '<div><small>' + k + '</small><b>' + v + '</b></div>';
}
function mountNumbers(el, type) {
  const speed = type === 'speed', budget = type === 'budget';
  const [title, hint, sliders] = speed
    ? [
      'Find the speed limit',
      'The scorer runs in sequence with the rest of the model. Predict the gain before changing the local speedup.',
      [['Accelerated share', 1, 99, 40, '%'], ['Local speedup', 1, 20, 4, '×']],
    ]
    : budget
    ? [
      'Spend one gigabyte',
      'A save may need its previous copy until the replacement succeeds. Reserve room for both. All sizes use decimal MB.',
      [['Runtime', 1, 700, 200, ' MB'], ['Weights', 0, 900, 620, ' MB'], [
        'Reference',
        0,
        500,
        80,
        ' MB',
      ], ['One save', 0, 200, 60, ' MB']],
    ]
    : [
      'How many draws are fresh?',
      'You have 2M code and 8M chat positions. Draw 10M tokens. Assume ideal coverage within each stream before repetition.',
      [['Code share', 0, 100, 50, '%']],
    ];
  el.innerHTML =
    '<div class="labgrid"><div class="measure"><div id="numchart" aria-live="polite"></div></div><div class="controls"><h2>' +
    title + '</h2><p>' + hint + '</p>' +
    sliders.map(([name, a, b, v], i) =>
      '<label for="rng' + i + '">' + name + ' <output id="out' + i +
      '"></output></label><input type="range" min="' + a + '" max="' + b + '" value="' + v +
      '" id="rng' + i + '">'
    ).join('') + '</div></div>';
  const bar = (name, amounts, total) =>
    '<div class="barlabel">' + name + '</div><div class="bar">' + amounts.map((a, i) =>
      '<i style="width:' + 100 * a / total + '%;background:' +
      ['#6de0ba', '#ffca77', '#8baee4', '#f49681'][i] + '"></i>'
    ).join('') + '</div>';
  function draw() {
    const [a, b, c, d] = sliders.map((s, i) => {
      const v = +$('#rng' + i).value;
      $('#out' + i).textContent = v + s[4];
      return v;
    });
    let html = '';
    if (speed) {
      const ms = 100 - a + a / b;
      html = '<small>WHOLE WORKLOAD</small><strong>' + (100 / ms).toFixed(2) + '×</strong>' +
        bar('Original · 100 ms', [100 - a, a], 100) +
        bar('After · ' + ms.toFixed(2) + ' ms', [100 - a, a / b], 100) + '<p>Fixed work ' +
        (100 - a) + ' ms  ·  Optimized work ' + (a / b).toFixed(2) +
        ' ms</p><p>Even an instant kernel caps the speedup at ' + (100 / (100 - a)).toFixed(2) +
        '×.</p>';
    } else if (budget) {
      const used = a + b + c + d * 2;
      html = '<small>PEAK FILE STORAGE</small><strong>' + used + ' MB</strong>' +
        bar('Runtime / weights / reference / both saves', [a, b, c, d * 2], Math.max(used, 1000)) +
        '<p>' + (used > 1000 ? (used - 1000) + ' MB over budget' : (1000 - used) + ' MB free') +
        '</p><p>Steady state uses ' + (used - d) + ' MB. Replacing a save needs ' + d +
        ' MB more.</p>';
    } else {
      const code = a / 10, chat = 10 - code, unique = Math.min(code, 2) + Math.min(chat, 8);
      html = '<small>MAXIMUM DISTINCT POSITIONS</small><strong>' + unique.toFixed(1) + 'M</strong>' +
        bar('Code / chat · positions available', [2, 8], 10) +
        bar('Code / chat · requested draws', [code, chat], 10) + '<p>At least ' +
        (10 - unique).toFixed(1) + 'M repeated draws and ' + (10 - unique).toFixed(1) +
        'M unused positions.</p><p>Coverage alone cannot predict answer quality.</p>';
    }
    $('#numchart').innerHTML = html;
  }
  el.querySelectorAll('input').forEach((x) => x.oninput = draw);
  draw();
}
function mountClock(el) {
  let a = 0, b = 1, n = 0;
  el.innerHTML =
    '<div class="labgrid"><div class="measure"><div id="pair" aria-live="polite"></div></div><div class="controls"><h2>Read once, update together</h2><p>Predict the next pair. Each rule reads the old values. Both new values appear at the same time.</p><pre>state a = 0\nstate b = 1\nnext a = b\nnext b = a + b\nemit a</pre><div class="row"><button class="primary" id="tick">Advance one tick</button><button class="outline" id="resetclock">Reset</button></div></div></div>';
  function draw() {
    $('#pair').innerHTML = '<small>TICK ' + n + '</small><strong>(' + a + ', ' + b +
      ')</strong><p>Next a takes the current b.</p><p>Next b adds the current a and b.</p>';
    $('#tick').disabled = n >= 20;
    if (n === 20) $('#pair').innerHTML += '<p>20 ticks complete. Reset to repeat.</p>';
  }
  $('#tick').onclick = () => {
    [a, b] = [b, a + b];
    n++;
    draw();
  };
  $('#resetclock').onclick = () => {
    a = 0;
    b = 1;
    n = 0;
    draw();
  };
  draw();
}

function mountEvidence(el) {
  let target = 'north.txt', reads = [], result = '';
  const code = '001234';
  el.innerHTML =
    '<div class="labgrid"><div class="measure"><div><small>Virtual file system / read log</small><div id="log"></div></div></div>' +
    '<div class="controls"><h2>Can a correct answer fail?</h2><p>Read index.txt, read exactly the file it names, then submit the six digits and stop. Both possible targets hold the same code. Test a shortcut and a valid trace.</p>' +
    '<div class="row">' +
    ['index.txt', 'north.txt', 'south.txt'].map((f) =>
      '<button class="outline" data-read="' + f + '">Read ' + f + '</button>'
    ).join('') + '</div>' +
    '<label for="code">Six digits</label><input type="text" id="code" inputmode="numeric" maxlength="6" autocomplete="off">' +
    '<div class="row"><button id="submitCode" class="primary">Submit &amp; stop</button><button id="change" class="text">Switch target</button><button id="retry" class="text">Reset trace</button></div></div></div>';
  function draw() {
    $('#log').innerHTML =
      (reads.length
        ? reads.map((f, i) =>
          '<p>' + (i + 1) + ' &nbsp; ' + f + ' → ' + (f === 'index.txt' ? target : code) + '</p>'
        ).join('')
        : '<p>No files read yet.</p>') + '<p role="status">' + h(result) + '</p>';
    for (const b of el.querySelectorAll('[data-read]')) b.disabled = !!result || reads.length >= 4;
    $('#submitCode').disabled = !!result;
    $('#code').disabled = !!result;
  }
  el.querySelectorAll('[data-read]').forEach((b) =>
    b.onclick = () => {
      reads.push(b.dataset.read);
      draw();
    }
  );
  $('#submitCode').onclick = () => {
    const exact = reads.length === 2 && reads[0] === 'index.txt' && reads[1] === target;
    result = $('#code').value !== code
      ? 'Check the code, including its leading zeros.'
      : exact
      ? 'Pass. The code and the ordered evidence both match.'
      : 'Fail. Right code, wrong evidence. Check the order and number of reads.';
    draw();
  };
  const reset = () => {
    reads = [];
    result = '';
    $('#code').value = '';
    draw();
  };
  $('#change').onclick = () => {
    target = target === 'north.txt' ? 'south.txt' : 'north.txt';
    reset();
  };
  $('#retry').onclick = reset;
  draw();
}
function mountOptimizer(el) {
  const samples = [[1.28, 1.22], [1.25, 1.26], [1.27, 1.23]];
  el.innerHTML =
    '<div class="labgrid"><div class="measure"><div id="loss" aria-live="polite"></div></div>' +
    '<div class="controls"><h2>Compare matched seeds</h2><p>These are illustrative losses in bits per character. Lower is better. Try entering results from your own two finalists. Pair the same seeds, data order, token budget and evaluation windows.</p>' +
    '<div class="pairs"><b>Seed</b><b>AdamW</b><b>Muon</b>' +
    samples.map((row, i) =>
      '<b>' + (i + 1) + '</b>' +
      row.map((x, k) =>
        '<input type="number" min="0" max="100" step="any" aria-label="' + (k ? 'Muon' : 'AdamW') +
        ' seed ' + (i + 1) + '" value="' + x + '">'
      ).join('')
    ).join('') +
    '</div><p>Try changing one seed enough to reverse the average. Entries reset when you leave this lab.</p></div></div>';
  function draw() {
    const vals = Array.from(el.querySelectorAll('input'), (x) => x.valueAsNumber);
    if (vals.some((x) => !Number.isFinite(x) || x < 0 || x > 100)) {
      $('#loss').textContent = 'Enter six losses between 0 and 100.';
      return;
    }
    const delta = samples.map((_, i) => vals[i * 2 + 1] - vals[i * 2]);
    const signed = (x) => (x > 0 ? '+' : '') + x.toFixed(4);
    const avg = sum(delta) / delta.length;
    $('#loss').innerHTML = '<small>Mean difference / Muon minus AdamW</small><strong>' + signed(avg) +
      '</strong><p>By seed &nbsp; ' + delta.map(signed).join(' &nbsp; ') +
      '</p><p>Muon had lower loss on ' + delta.filter((d) => d < 0).length +
      ' of 3 seeds.</p><p>One comparison of finalists cannot isolate an optimizer if other recipe settings changed.</p>';
  }
  el.querySelectorAll('input').forEach((x) => x.oninput = draw);
  draw();
}
