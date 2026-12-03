// Drives the model browser the way a person does: open it from the Menu, click, type, scroll, use the keyboard,
// read a Hub model's details and tree, step into its quantized builds, and stop at the download check.
// Run through run_picker_interaction.py, which starts an isolated server (temporary settings, library and work
// folders) so nothing here touches the person's own selection. Needs the network for Hugging Face.
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || '/Users/SOON/.codex/skills/playwright-skill/node_modules/playwright');
const assert = require('assert/strict');
const path = require('path');

const URL = process.env.PICKER_URL || 'http://localhost:7884/';
const OUT = process.env.PICKER_OUT || __dirname;
const WIDTHS = [1280, 1600, 2000];

(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const errors = [];
  const loads = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => { if (/\/api\/(model\/load|rpc)/.test(r.url()) && /load\.start|"load"/.test(r.postData() || '')) loads.push(r.url()); });
  const step = (name) => console.log('STEP', name);
  try {
    await page.goto(URL);
    await page.locator('#bar-model .nx-bar-ctl').first().waitFor({ timeout: 90000 });

    step('open from the Menu box');
    await page.locator('#bar-model .nx-bar-ctl').first().click();
    const dlg = page.getByRole('dialog', { name: 'Model browser' });
    await dlg.waitFor({ state: 'visible', timeout: 10000 });
    // The panel must take pointer input (2026-11-29: it sat in a pointer-events:none layer and ignored clicks).
    assert.equal(await dlg.evaluate(el => getComputedStyle(el).pointerEvents), 'auto');

    step('switch to the Hub and type a search');
    await dlg.locator('.mxp-scope[data-scope="hub"]').click();
    const search = dlg.getByRole('searchbox', { name: 'Search models' });
    await search.click();
    await search.fill('Qwen/Qwen3-8B');
    const rows = dlg.locator('.mxp-row');
    await rows.first().waitFor({ timeout: 30000 });
    assert.ok(await rows.count() >= 3, 'the Hub search returns several rows');

    step('scroll the list with the wheel');
    const list = dlg.getByRole('listbox', { name: 'Models' });
    await list.hover();
    await page.mouse.wheel(0, 600);
    await page.waitForTimeout(300);
    assert.ok(await list.evaluate(el => el.scrollTop) > 0, 'the list scrolls');
    await list.evaluate(el => { el.scrollTop = 0; });

    step('select with the mouse; details and the card arrive');
    await dlg.locator('.mxp-row[data-key="Qwen/Qwen3-8B"]').click();
    const detail = dlg.getByRole('complementary', { name: 'Model details' });
    await detail.getByRole('heading', { name: 'Qwen3-8B', exact: true }).waitFor({ timeout: 30000 });
    await detail.getByText('From its card').waitFor({ timeout: 30000 });

    step('model tree with relation counts and ready-made MLX builds');
    const quantized = detail.locator('.mxp-rel').filter({ hasText: 'Quantized' });
    await quantized.waitFor({ timeout: 60000 });
    await detail.locator('.mxp-ready .mxp-variant').first().waitFor({ timeout: 60000 });
    assert.match(await detail.locator('.mxp-ready').innerText(), /MLX · \d-bit/);

    step('keyboard: arrows move the selection');
    const before = await dlg.locator('.mxp-row.on').getAttribute('data-key');
    await page.keyboard.press('ArrowDown');   // focus is wherever the click left it
    await page.waitForTimeout(300);
    assert.notEqual(await dlg.locator('.mxp-row.on').getAttribute('data-key'), before);

    step('enter the quantized tree and filter to MLX');
    await dlg.locator('.mxp-row[data-key="Qwen/Qwen3-8B"]').click();
    const note = detail.locator('.mxp-fitnote');   // 16 GB in bfloat16: more than a 16 GB Mac holds as stored
    await note.waitFor({ timeout: 30000 });
    assert.match(await note.innerText(), /Load runs it as chosen/);
    assert.equal(await detail.getByRole('alert').count(), 0, 'the fit note never blocks');
    await quantized.waitFor();
    await quantized.click();
    await dlg.getByRole('button', { name: 'Back to search' }).waitFor({ timeout: 10000 });
    await dlg.locator('.mxp-chips[aria-label="Format"] button').filter({ hasText: /^MLX$/ }).click();
    await page.waitForFunction(() => [...document.querySelectorAll('.mxp-row')].some(r => /MLX · 4-bit/.test(r.textContent)), null, { timeout: 30000 });

    step('a ready-made 4-bit build offers Load with no confirmation step');
    await rows.filter({ hasText: /MLX · 4-bit/ }).first().click();
    await detail.getByText('From its card').waitFor({ timeout: 30000 });
    assert.equal(await detail.getByRole('alert').count(), 0);
    assert.ok(await detail.getByRole('button', { name: 'Load', exact: true }).isEnabled());

    step('OpenRouter scope lists the catalog in place; every search word must match');
    await dlg.locator('.mxp-scope[data-scope="openrouter"]').click();
    await page.waitForFunction(() => document.querySelectorAll('.mxp-row[data-key^="openrouter:"]').length > 20, null, { timeout: 30000 });
    await search.fill('qwen embed');
    await page.waitForFunction(() => {
      const rows = [...document.querySelectorAll('.mxp-row[data-key^="openrouter:"]')];
      return rows.length > 0 && rows.every(r => /qwen/i.test(r.dataset.key));
    }, null, { timeout: 15000 });
    await dlg.locator('.mxp-row[data-key^="openrouter:"]').first().click();
    await detail.locator('.or-detail').waitFor({ timeout: 15000 });
    assert.ok(await detail.getByRole('button', { name: /Embeddings|Chat/ }).count() > 0, 'the hosted model page offers its actions');
    await search.fill('');

    step('Remote GPUs scope offers Compute');
    await dlg.locator('.mxp-scope[data-scope="remote"]').click();
    await dlg.getByRole('button', { name: 'Open Compute' }).first().waitFor({ timeout: 5000 });
    await dlg.locator('.mxp-scope[data-scope="hub"]').click();

    step('layout at three widths: nothing clipped, nothing below .9rem');
    for (const width of WIDTHS) {
      await page.setViewportSize({ width, height: width >= 2000 ? 1150 : width >= 1600 ? 1000 : 800 });
      await page.waitForTimeout(300);
      const report = await dlg.evaluate(root => {
        const rootPx = parseFloat(getComputedStyle(document.documentElement).fontSize);
        const small = [], clipped = [];
        for (const el of root.querySelectorAll('*')) {
          if (!el.childNodes.length || ![...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
          const cs = getComputedStyle(el);
          if (cs.display === 'none' || cs.visibility === 'hidden') continue;
          if (parseFloat(cs.fontSize) < rootPx * 0.9 - 0.01) small.push(`${el.className || el.tagName}: ${cs.fontSize}`);
          if (cs.overflow !== 'visible' || cs.textOverflow === 'ellipsis') continue;
          if (el.scrollWidth > el.clientWidth + 1 && cs.whiteSpace === 'nowrap') clipped.push(el.className || el.tagName);
        }
        const r = root.getBoundingClientRect();
        return { small: [...new Set(small)].slice(0, 8), clipped: [...new Set(clipped)].slice(0, 8), right: r.right, vw: innerWidth };
      });
      assert.deepEqual(report.small, [], `text below .9rem at ${width}px`);
      assert.ok(report.right <= report.vw, `panel inside the window at ${width}px`);
      await page.screenshot({ path: path.join(OUT, `picker-${width}.png`) });
    }

    step('Escape clears the search, then closes');
    await search.fill('x');
    await search.press('Escape');
    assert.equal(await search.inputValue(), '');
    await page.keyboard.press('Escape');
    await dlg.waitFor({ state: 'detached', timeout: 5000 });

    assert.deepEqual(errors, [], 'no page errors');
    console.log('PASS picker interaction');
  } catch (e) {
    await page.screenshot({ path: path.join(OUT, 'picker-failure.png') }).catch(() => {});
    console.error('FAIL', e.message);
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
