// Optional integration check. Build first, then run with Node and Playwright.
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');
const path = require('node:path');
const fs = require('node:fs/promises');
const { pathToFileURL } = require('node:url');
const assert = require('node:assert/strict');
const dest = path.resolve(__dirname, '../out-learning');
const url = pathToFileURL(path.join(dest, 'JV-Learning-Lab.html')).href;

async function check(browser) {
  const ctx = await browser.newContext({ offline: true, viewport: { width: 1360, height: 910 } });
  const p = await ctx.newPage(), errors = [];
  p.setDefaultTimeout(3000);
  p.on('pageerror', (e) => {
    errors.push(e.message);
    console.error(e.message);
  });
  p.on('request', (r) => {
    if (r.url() !== url) errors.push(r.url());
  });
  p.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  await p.addInitScript(() => {
    const realDate = Date.now, realPerf = performance.now.bind(performance);
    window.offset = 0;
    window.studyMillis = 0;
    Date.now = () => realDate() + window.offset;
    performance.now = () => realPerf() + window.studyMillis;
  });
  const click = (s) => p.locator(s).first().click();
  const go = (name) => click('nav [data-page="' + name + '"]');
  const lab = (id) => click('.tabs [data-lab="' + id + '"]');
  const text = (s) => p.locator(s).first().innerText();
  const snap = async (name) => {
    assert.equal(await p.evaluate(() => document.body.scrollWidth > innerWidth), false, name);
    if (process.env.LAB_SCREENSHOTS) {
      await p.screenshot({ path: path.join(dest, 'simulated-tests', name + '.png'), fullPage: true });
    }
  };
  await p.goto(url);
  await snap('desktop');
  await p.setViewportSize({ width: 390, height: 844 });
  await snap('phone');
  await click('[data-next]');
  await snap('baseline');
  for (let j = 0; j < 12; j++) {
    await p.evaluate(() => window.studyMillis += 3000);
    await click('[data-answer="-1"]');
    if (j === 5) {
      await p.evaluate(() => validate(JSON.parse(localStorage.getItem(key))));
      await p.reload();
      assert.equal(await p.evaluate(() => count(0)), 6);
      assert.match(await text('#app'), /6 of 12 answered/i);
      await click('[data-next]');
    }
  }
  assert.match(await text('h1'), /0 of 12/);
  await go('progress');
  await snap('phone-progress');
  await p.setViewportSize({ width: 1360, height: 900 });
  await go('labs');
  await snap('fold');
  assert.match(await text('#dims'), /8.000 m/);
  await click('#commit');
  await click('#paint');
  assert.match(await text('#hit'), /Reuse/);
  await click('#warp');
  assert.match(await text('#hit'), /Refresh/);
  assert.ok(parseFloat(await text('#dims div:nth-child(2) b')) < 8);
  await lab('clock');
  for (let i = 0; i < 5; i++) await click('#tick');
  assert.match(await text('#pair'), /\(5, 8\)/);
  await lab('speed');
  assert.match(await text('#numchart'), /1.43×/);
  await lab('tokens');
  assert.match(await text('#numchart'), /7.0M/);
  await lab('budget');
  assert.match(await text('#numchart'), /20 MB over/);
  await lab('optimizer');
  assert.match(await text('#loss'), /-0.0300/);
  await lab('evidence');
  const submit = async () => {
    await p.fill('#code', '001234');
    await click('#submitCode');
  };
  await click('[data-read="south.txt"]');
  await submit();
  assert.match(await text('#log'), /Fail/);
  await click('#change');
  await click('[data-read="index.txt"]');
  await click('[data-read="south.txt"]');
  await submit();
  assert.match(await text('#log'), /Pass/);
  await go('guide');
  await p.fill('#search', 'Muon');
  await click('details.doc summary');
  assert.match(await text('#docs'), /Muon/i);
  await go('today');
  await click('[data-next]');
  const correct = async () => {
    const k = await p.evaluate(() => byId[active[0]].questions[active[1]].answer);
    await click('[data-answer="' + k + '"]');
  };
  const record = 'Paint <b>stayed</b> at 8 m.';
  for (let j = 0; j < 12; j++) {
    await p.evaluate(() => window.studyMillis += 3000);
    await click('#fresh');
    await correct();
    if (j === 0) {
      await click('[data-item="rigid"]');
      await p.fill('#evidence', record);
      await p.check('#passed');
      await click('[data-from="rigid"]');
      await lab('tokens');
      await click('[data-item="rigid"]');
      assert.equal(await p.inputValue('#evidence'), record);
      await p.reload();
    }
    if (j < 11) await click('[data-next]');
  }
  await go('progress');
  assert.match(await text('#app'), /1 of 12 project/);
  assert.equal(await p.evaluate(() => next()), undefined);
  assert.equal(await p.evaluate(() => matched(2).rate), null);
  await p.evaluate(() => window.offset += 25 * 3600000);
  for (const i of [2, 3]) {
    await go('today');
    for (let j = 0; j < 12; j++) {
      await click('[data-next]');
      if (i === 2 && j === 11) await click('[data-answer="-1"]');
      else await correct();
    }
    await go('progress');
    assert.equal(await p.evaluate((k) => count(k), i), 12);
    assert.equal(await p.evaluate(() => next()), undefined);
    assert.equal(await p.evaluate(() => matched(2).recovered), 11);
    assert.ok(await p.evaluate(() => matched(2).rate > 6000));
    if (i === 2) {
      await p.evaluate(() => window.offset += 5 * 86400000);
      assert.equal(await p.evaluate(() => next()), undefined);
      await p.evaluate(() => window.offset += 86400000);
    }
  }
  await snap('progress');
  const pending = p.waitForEvent('download');
  await click('#backup');
  const backup = await fs.readFile(await (await pending).path());
  assert.equal(JSON.parse(backup).notes.rigid, record);
  const restore = (buffer) =>
    p.setInputFiles('#restore', { name: 'test.json', mimeType: 'application/json', buffer });
  await restore(Buffer.from('{"v":1}'));
  await p.waitForSelector('#alert:not(:empty)');
  assert.equal(await p.evaluate(() => count(3)), 12);
  await p.evaluate(() => {
    db = blank();
    save();
    progress();
  });
  p.once('dialog', (dialog) => dialog.accept());
  await restore(backup);
  await p.waitForFunction(() => count(3) === 12);
  await click('[data-item="rigid"]');
  assert.equal(await p.inputValue('#evidence'), record);
  assert.equal(await p.isChecked('#passed'), true);
  await p.setViewportSize({ width: 360, height: 790 });
  await go('labs');
  for (const id of ['rigid', 'clock', 'speed', 'optimizer', 'budget', 'tokens', 'evidence']) {
    await lab(id);
    await snap('phone-' + id);
  }
  assert.deepEqual(errors, []);
  await ctx.close();
  console.log(
    'Passed offline Chrome, phone layout, 7 labs, guide, 48 answers, delayed reviews, local resume, notes and backup validation.',
  );
}
(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME_PATH });
  try {
    await check(browser);
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
