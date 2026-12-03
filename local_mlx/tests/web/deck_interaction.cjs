// Drive the real Menu, picker and launch deck. The runner supplies isolated,
// offline copies of the cached checkpoints and the directory of disk receipts.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');
const { chromium } = require(process.env.PLAYWRIGHT_MODULE ||
  path.join(os.homedir(), '.codex/skills/playwright-skill/node_modules/playwright'));

const SMOL = process.env.DECK_SMOL;
const QWEN = process.env.DECK_QWEN;
const CACHE = 'mlx-affine-k4-v4';
const LOAD_TIMEOUT = 180_000;
const read = file => JSON.parse(fs.readFileSync(path.join(process.env.DECK_SETTINGS, file), 'utf8'));
const same = (actual, expected) => assert.deepEqual(actual, expected);

async function disk(file, check, timeout = 15000) {
  const end = Date.now() + timeout;
  let failure;
  do {
    try {
      const value = read(file);
      check(value);
      return value;
    } catch (error) {
      failure = error;
      await delay(100);
    }
  } while (Date.now() < end);
  throw failure;
}

const cases = [
  { name: 'MLX 4-bit', backend: 'mlx', precision: 'mlx q4', family: 'Affine', quant: /4-bit|mlx q4/i,
    stages: ['build', 'weights', 'quantize'] },
  { name: 'MLX compressed cache', backend: 'mlx', precision: 'keep', family: 'Stored', kv: CACHE,
    model: QWEN || SMOL, quant: QWEN ? /4-bit/i : null, stages: ['build', 'weights'] },
  { name: 'MPS float16, eager attention and kernel measurement', backend: 'torch-mps',
    precision: 'fp16', family: 'Float', option: /^FP16/, dtype: 'float16', attention: 'eager',
    kernel: 'auto', stages: ['build', 'placement', 'attention', 'kernel'] },
  { name: 'MPS NF4', backend: 'torch-mps', precision: 'bitsandbytes_nf4', family: 'Weight-only',
    option: /^NF4/, dtype: 'float16', quant: /NF4/i, stages: ['weights', 'placement', 'quantize'] },
  { name: 'MPS HQQ INT4', backend: 'torch-mps', precision: 'hqq_int4', family: 'Weight-only',
    option: /^HQQ INT4/, dtype: 'float16', quant: /HQQ[_ ]INT4/i, stages: ['weights', 'placement', 'quantize'] },
  { name: 'MPS HQQ INT8', backend: 'torch-mps', precision: 'hqq_int8', family: 'Weight-only',
    option: /^HQQ INT8/, dtype: 'float16', quant: /HQQ[_ ]INT8/i, stages: ['weights', 'placement', 'quantize'] },
  { name: 'MPS float16 after HQQ', backend: 'torch-mps', precision: 'fp16', family: 'Float',
    option: /^FP16/, dtype: 'float16', stages: ['weights', 'placement'] },
  { name: 'CPU dynamic INT8', backend: 'torch-cpu', precision: 'dynamic_int8', family: 'Dynamic',
    option: /^INT8\b|^Dynamic INT8/, quant: /dynamic[_ ]int8/i, stages: ['weights', 'quantize'] },
  { name: 'CPU compilation', backend: 'torch-cpu', precision: 'fp32', family: 'Float', option: /^FP32/,
    dtype: 'float32', compile: true, stages: ['weights', 'execution'] },
  { name: 'CPU compilation off', backend: 'torch-cpu', precision: 'fp32', family: 'Float',
    option: /^FP32/, dtype: 'float32', stages: ['execution'] },
  { name: 'MLX speculative prompt lookup', backend: 'mlx', model: QWEN || SMOL, precision: 'keep', quant: QWEN ? /4-bit/i : null,
    family: 'Stored', spec: 'prompt lookup', stages: ['build', 'weights'] },
  { name: 'MLX speculation off', backend: 'mlx', model: QWEN || SMOL, precision: 'keep', quant: QWEN ? /4-bit/i : null,
    family: 'Stored', stages: ['execution'], reload: true },
];

async function main() {
  const browser = await chromium.launch({ headless: process.env.DECK_HEADED !== '1' });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const bar = page.locator('#bar-model');
  const deck = page.locator('#mpanel');
  const picker = page.getByRole('dialog', { name: 'Model browser' });
  const setup = bar.getByRole('button', { name: /^Setup$/i });
  const footer = deck.getByRole('button', { name: 'Load', exact: true });
  const filter = (label, name) => deck.getByRole('radiogroup', { name: label, exact: true })
    .getByRole('radio', { name, exact: typeof name === 'string' });
  const choice = (note, value) => deck.locator(`button[data-note="${note}"][data-note-option="${value}"]`);
  const ready = () => page.locator('#mpanel:not(.loading) .dk-load').waitFor();
  const speculation = mode => filter('Speculative decoding', mode === 'off' ? 'Off' : 'Prompt lookup');
  const attention = mode => filter('Attention', mode === 'auto' ? 'Auto' : 'Eager');
  const cache = deck.getByRole('combobox', { name: 'Cache format' });
  const compile = deck.getByRole('switch', { name: 'Compile' });
  const weight = c => deck.locator('.dk-wpane').getByRole('radio', { name: c.option });
  const choose = async locator => {
    if (await locator.getAttribute('aria-checked') !== 'true') await locator.click();
  };

  async function select(repo) {
    await bar.locator('.nx-bar-ctl').first().click();
    await picker.getByRole('searchbox').fill(repo);
    await picker.locator(`.mxp-row[data-key="${repo}"]`).click();
    await picker.getByRole('button', { name: 'Set up', exact: true }).click();
    await picker.waitFor({ state: 'detached' });
    await ready();
    assert.equal(await page.locator('#r5-load-panel').count(), 0, 'picker and bar open the same Setup deck');
  }

  function workspaceChoices(workspace, repo, c) {
    same(workspace.repo, repo);
    const saved = workspace.runtime_options;
    same(saved.backend, c.backend);
    same(saved.precision, c.precision);
    same(saved.kv.format, c.kv || 'auto');
    same(saved.speculative.mode, c.spec || 'off');
    same(saved.attention, c.attention || 'auto');
    same(saved.kernel_policy, c.kernel || 'builtin');
    same(saved.compile, Boolean(c.compile));
    if (c.precision === 'fp16') same(saved.dtype_choice, 'float16');
    if (c.quant && c.backend.startsWith('torch')) same(saved.quant_choice, c.precision);
  }

  async function checkControls(c) {
    same(await choice('bistro.execution-backend', c.backend).getAttribute('aria-checked'), 'true');
    same(await filter('Kind of format', c.family).getAttribute('aria-checked'), 'true');
    if (c.option) same(await weight(c).getAttribute('aria-checked'), 'true');
    if (c.kv) same(await cache.inputValue(), c.kv);
    same(await speculation(c.spec || 'off').getAttribute('aria-checked'), 'true');
    if (c.attention) same(await attention(c.attention).getAttribute('aria-checked'), 'true');
    if (c.kernel) same(await choice('bistro.kernels', c.kernel).getAttribute('aria-checked'), 'true');
    if (c.compile) same(await compile.getAttribute('aria-checked'), 'true');
  }

  try {
    await page.goto(process.env.DECK_URL);
    await deck.waitFor({ state: 'attached', timeout: 90000 });
    await setup.click();
    assert.equal(await deck.isVisible(), true, 'Menu Setup opens the launch deck');

    let current;
    for (const [i, c] of cases.entries()) {
      console.log('STEP', c.name);
      const repo = c.model || SMOL;
      if (current !== repo) { await select(repo); current = repo; }
      else { await setup.click(); await ready(); }
      await choose(choice('bistro.execution-backend', c.backend));
      await ready();
      await choose(filter('Kind of format', c.family));
      if (c.option) await choose(weight(c));
      if (c.precision === 'mlx q4') await choose(filter('Bits per weight', /^4-bit/));
      if (await cache.count()) await cache.selectOption(c.kv || 'auto');
      await choose(speculation(c.spec || 'off'));
      if (c.backend.startsWith('torch')) await choose(attention(c.attention || 'auto'));
      if (c.backend === 'torch-mps') await choose(choice('bistro.kernels', c.kernel || 'builtin'));
      if (c.backend === 'torch-cpu' && (await compile.getAttribute('aria-checked') === 'true') !== Boolean(c.compile)) {
        await compile.click();
      }

      await disk('workspace.json', workspace => workspaceChoices(workspace, repo, c));
      if (c.reload) {
        await page.reload();
        await deck.waitFor({ state: 'attached' });
        if (!await deck.isVisible()) await setup.click();
        await ready();
      }
      await checkControls(c);

      const lastOp = i ? read('operation.json').id : null;
      if (i % 2) await deck.getByRole('button', { name: 'Fold the launch deck' }).click();
      const load = i % 2 ? bar.getByRole('button', { name: 'Load model', exact: true }) : footer;
      const [launch] = await Promise.all([
        page.waitForRequest(request => request.url().endsWith('/api/rpc') &&
          request.postDataJSON()?.name === 'engine.load', { timeout: LOAD_TIMEOUT }),
        load.click(),
      ]);
      const request = launch.postDataJSON().args.spec;
      same(request.repo, repo);
      same(request.backend, c.backend);
      same(request.precision, c.precision);
      same(request.kv.format, c.kv || 'auto');
      same(request.speculative.mode, c.spec || 'off');
      same(request.attention, c.attention || 'auto');
      same(request.kernel_policy, c.kernel || 'builtin');
      same(request.compile, Boolean(c.compile));
      const op = await disk('operation.json', op => {
        assert.notEqual(op.id, lastOp);
        if (op.status === 'error' && op.model === repo) return;
        same(op.stage, 'ready');
        same(op.status, 'done');
        same(op.runtime, c.backend);
      }, LOAD_TIMEOUT);
      assert.equal(op.status, 'done', op.error?.message);
      const receipt = read('engine-state.json');
      assert.ok(receipt.loaded);
      same(receipt.backend, c.backend);
      if (c.dtype) same(receipt.dtype, c.dtype);
      else assert.match(receipt.dtype, /^(bfloat16|float16|float32)$/);
      if (c.quant) assert.match(receipt.quantization, c.quant);
      else same(receipt.quantization, 'none');
      if (c.kv) same(receipt.kv.format, c.kv);
      same(receipt.execution.speculative.mode, c.spec || 'off');
      if (c.attention) same(receipt.execution.attention, c.attention);
      same(receipt.execution.compile, c.compile ? 'inductor' : 'off');
      if (c.kernel) assert.ok(receipt.execution.kernel_choice.label);
      for (const stage of c.stages) assert.ok(op.stages.some(row => row.id === stage),
        `expected ${stage}; observed ${op.stages.map(row => row.id).join(', ')}`);
      assert.ok(op.detail.includes(receipt.dtype));
      workspaceChoices(read('workspace.json'), repo, c);
      const header = page.locator('.hx-mc .hx-mc-state.is-loaded');
      await page.waitForFunction(({ dtype, backend, quant, flags }) => {
        const text = document.querySelector('.hx-mc .hx-mc-state.is-loaded')?.innerText;
        return text?.includes(dtype) && text?.toLowerCase().includes(backend.replace('torch-', 'torch · ')) &&
          (!quant || new RegExp(quant, flags).test(text));
      }, { dtype: receipt.dtype, backend: receipt.backend, quant: c.quant?.source, flags: c.quant?.flags });

      const line = await header.innerText();
      if (c.quant) assert.match(line, c.quant);
      assert.doesNotMatch(await page.locator('.hx-mc').innerText(), /\bundefined\b/);
      await deck.waitFor({ state: 'hidden' });
      console.log('PASS', line.trim(), '[' + op.stages.map(row => row.id).join(', ') + ']');
    }
    same(errors, []);
    console.log(`PASS ${cases.length} deck load combinations`);
  } catch (error) {
    if (process.env.DECK_FAILURE_SHOT) {
      await page.screenshot({ path: process.env.DECK_FAILURE_SHOT }).catch(() => {});
    }
    throw error;
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
