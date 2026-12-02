import { h, api } from './core.js';
import { effect, signal, topic } from './rx.js';
import { rpc } from './rpc.js';
import { openDialog, toast } from './ui.js';
import { openTerm } from './term.js';
import { field, table } from './modules/common.js';

const call = (action, body = {}) => api('/api/compute/' + action, body);
const money = n => '$' + Number(n || 0).toFixed(3);
const status = s => ({ starting: 'Starting', ready: 'Ready', busy: 'In use', stopping: 'Stopping',
  release_failed: 'Release pending', stopped: 'Released' })[s] || 'Unknown';
const available = s => s?.state === 'ready';
const set = (el, value) => { if (el.textContent !== value) el.textContent = value; };
const button = (text, action, kind = '') => h('button', { type: 'button', class: 'b ' + kind, onclick: action }, text);
const number = (label, props) => h('input', { type: 'number', class: 'in', 'aria-label': label, ...props });
const providerNames = { colab: 'Colab', runpod: 'RunPod' };
const colabCaps = {
  colab_max_units: ['Colab compute-unit cap', { min: 0, max: 100, step: .1 }],
  colab_usd_per_unit: ['Colab USD per unit', { min: 0, max: 10, step: .001 }],
};
const colabCapKeys = Object.keys(colabCaps);
const idleSetting = ['Colab idle minutes', { min: 1, max: 90, step: 1, value: 13, required: true }];
const spend = s => s.units == null ? money(s.cost_usd) : Number(s.units).toFixed(3) + ' CU · ' + money(s.cost_usd);
const clock = sec => Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0');
const remaining = s => clock(s.seconds_left);
const idle = s => s.idle_active ? 'Idle paused' : s.idle_seconds_left == null ? '' : 'Idle ' + clock(s.idle_seconds_left);
const utilization = hw => hw.gpu_utilization == null ? '—' : Math.round(hw.gpu_utilization * 100) + '%';
const restoredTargets = signal(null);

function machineReadings(masthead = false) {
  const labels = ['GPU', 'VRAM', 'RAM', 'Disk', masthead ? '' : 'Time left', 'Spent'];
  const metrics = labels.map(label =>
    h('span', { class: 'tl-seg' }, label, ' ', h('span', { class: 'tl-n' })));
  const el = h('span', { class: 'nx-remote-readings' }, metrics);
  const gib = bytes => (bytes / 2 ** 30).toFixed(1);
  const used = (free, total) => free == null || !total ? '—' : gib(Math.max(0, total - free)) + '/' + gib(total) + ' GiB';
  function draw(s) {
    const hw = s.hardware || {};
    const values = [utilization(hw), used(hw.device_free_bytes, hw.device_total_bytes),
      used(hw.host_available_bytes, hw.host_total_bytes), used(hw.disk_free_bytes, hw.disk_total_bytes),
      masthead ? (idle(s) || 'Left ' + remaining(s)) : remaining(s), spend(s)];
    metrics.forEach((metric, i) => set(metric.lastElementChild, values[i]));
    metrics.at(-1).dataset.tip = s.cost_basis;
    return values.map((value, i) => [labels[i], value].filter(Boolean).join(' '));
  }
  return { el, draw };
}

export function noteRestoredBackend(id, label) {
  const last = restoredTargets.value;
  const labels = last?.id === id ? last.labels : [];
  if (!labels.includes(label)) restoredTargets.value = { id, labels: [...labels, label] };
}

export function watchCompute(handler) {
  const receipt = e => handler(e.detail);
  window.addEventListener('bistro:compute-released', receipt);
  const stop = effect(() => {
    const state = topic('compute').value;
    if (state) handler(state);
  });
  return () => { stop(); window.removeEventListener('bistro:compute-released', receipt); };
}

export function machineButton(onSelect, { provider, label = providerNames[provider] + '…', selected = false, canUse = available, estimate } = {}) {
  const pick = button(label, () => openMachines(onSelect, canUse, null, provider, estimate), selected ? 'tog on' : 'open');
  pick.setAttribute('aria-haspopup', 'dialog');
  if (selected) pick.setAttribute('aria-pressed', 'true');
  return pick;
}

function openMachines(onSelect, canUse = available, sessionId = null, provider = 'colab', estimate, focus = null) {
  const title = providerNames[provider] + ' machines';
  const colab = provider === 'colab';
  openDialog('nx-remote-machines', {
    title,
    build(body, scope, dialog, close) {
      dialog.setAttribute('aria-label', title);
      dialog.style.setProperty('--dw', '37rem');
      dialog.classList.add('fit');
      const selection = h('select', { class: 'in', 'aria-label': 'Machine' });
      const minutes = number('Session minutes', { min: 1, step: 1, value: 10 });
      const idleMinutes = number(...idleSetting);
      const idleError = h('div', { id: 'nx-colab-idle-error', role: 'status', class: 'nx-remote-feedback', hidden: true },
        'Whole minutes from 1 to 90');
      let idleEdited = false;
      const preview = h('div', { role: 'status', class: 'nx-remote-feedback' });
      const memoryPreview = estimate && h('div', { role: 'status', class: 'nx-remote-feedback' });
      const statusLine = h('div', { role: 'status', class: 'nx-remote-feedback' });
      const details = h('div', { class: 'nx-remote-feedback' });
      const identity = h('strong'), phase = h('span');
      const accountInfo = h('div', { class: 'nx-remote-feedback' });
      const idleInfo = h('div', { class: 'nx-remote-feedback' });
      const assignments = h('div', { class: 'nx-remote-fields', hidden: true });
      const readings = machineReadings();
      // Several machines may be live at once; `picked` is the one shown, or 'new' to start another.
      let state, active, quote, stoppingId, busy = false, gone = false, offerKey = '', picked = focus;
      const switcher = h('div', { class: 'nx-remote-actions', hidden: true });
      scope.add(() => { gone = true; });

      async function act(action) {
        if (busy || gone) return;
        busy = true; update();
        try { await action(); }
        catch (error) { set(statusLine, error.message); }
        finally { busy = false; if (!gone) update(); }
      }
      function clearPreview() {
        quote = null;
        set(preview, '');
        if (memoryPreview) set(memoryPreview, '');
      }
      function invalidate() { clearPreview(); update(); }
      selection.onchange = invalidate; minutes.oninput = invalidate;
      idleMinutes.oninput = () => { idleEdited = true; invalidate(); };

      const use = button('Use this machine', () => {
        if (!canUse(active) || !onSelect) return;
        onSelect(active);
        close();
      }, 'run');
      const notebook = button('Open Colab notebook', () => act(async () => {
        await call('notebook', { id: active.id });
      }), 'open');
      const stop = button('Stop machine', () => act(async () => {
        const id = active?.id;
        if (!id) return;
        stoppingId = id;
        set(statusLine, 'Releasing the machine…');
        const loaded = topic('engine').value?.remote?.session_id === id;
        const next = loaded ? await rpc('engine.remote_disconnect', { session_id: id }) : await call('stop', { id });
        if (next.sessions.some(s => s.id === id && s.state === 'stopped')) {
          window.dispatchEvent(new CustomEvent('bistro:compute-released', { detail: next }));
        }
        draw(next);
      }), 'stop');
      const connect = button(colab ? 'Refresh Colab account' : 'Find RunPod machines', () => act(async () => {
        set(statusLine, 'Checking ' + providerNames[provider] + '…');
        draw(await call('connect', { provider }));
        set(statusLine, '');
      }), 'open');
      const signin = button('Sign in with Google', () => act(async () => {
        set(statusLine, '');
        draw(await call('signin'));
      }), 'open');
      const code = h('input', { type: 'password', class: 'in', autocomplete: 'off', 'aria-label': 'Google authorization code' });
      const sendCode = button('Complete Google sign-in', () => act(async () => {
        const value = code.value.trim();
        code.value = '';
        draw(await call('signin-code', { code: value }));
      }), 'run');
      const consent = h('div', { class: 'nx-remote-fields', hidden: true },
        field('Google authorization code', code, 'Paste the one-time code Google displays after consent.'), sendCode);
      const quoteButton = button('Preview start', () => act(async () => {
        const target = selection.value, duration = Number(minutes.value);
        const idleDuration = colab ? idleMinutes.valueAsNumber : null;
        invalidate();
        const result = await call('quote', { target, minutes: duration, ...(colab ? { idle_minutes: idleDuration } : {}) });
        if (selection.value !== target || Number(minutes.value) !== duration || colab && idleMinutes.valueAsNumber !== idleDuration) return;
        quote = result.quote;
        set(preview, quote.offer.name + ' · ' + quote.minutes + ' min · ' + money(quote.reserved_usd) + ' reserved' +
          (quote.offer.notebook_only ? ' · Opens as a Colab notebook' : ''));
        preview.dataset.tip = quote.basis;
        set(statusLine, '');
        const shown = quote;
        if (estimate && shown.offer.memory_gb && !shown.offer.notebook_only) {
          const drawMemory = text => { if (!gone && quote === shown) set(memoryPreview, text); };
          estimate(shown.offer).then(drawMemory, () => drawMemory('Training memory estimate unavailable.'));
        }
      }));
      const start = button('Start machine', () => act(async () => {
        const q = quote;
        if (!q || active) return;
        stoppingId = null;
        invalidate();
        set(statusLine, 'Requesting the selected machine…');
        const before = new Set(state.sessions.map(s => s.id));
        const next = await call('start', { target: q.offer.id, minutes: q.minutes, reserved_usd: q.reserved_usd,
          ...(colab ? { idle_minutes: q.idle_minutes } : {}), dry_run: false });
        picked = next.sessions.find(s => !before.has(s.id))?.id || null;
        draw(next);
        set(statusLine, '');
      }), 'run');
      const inputs = Object.fromEntries(Object.entries(colabCaps).map(([key, [label, props]]) => [key, number(label, props)]));
      const save = button('Save Colab spending settings', () => act(async () => {
        const values = Object.fromEntries(colabCapKeys.map(key => [key, Number(inputs[key].value)]));
        draw(await call('caps', { set: values }));
        set(statusLine, 'Colab spending settings saved');
      }));
      const budget = h('div', { class: 'nx-remote-fields', hidden: true },
        h('div', { class: 'nx-remote-feedback' }, 'This machine needs a compute-unit cap and the price you paid per unit.'),
        field(colabCaps.colab_max_units[0], inputs.colab_max_units, 'Maximum compute units reserved for one session.'),
        field(colabCaps.colab_usd_per_unit[0], inputs.colab_usd_per_unit, 'The price you paid for one compute unit.'),
        h('div', { class: 'nx-remote-actions' }, save));
      for (const input of Object.values(inputs)) input.oninput = update;
      const choose = h('div', { class: 'nx-remote-fields' },
        h('div', { class: 'nx-remote-actions' }, signin, connect), consent,
        field('Machine', selection, 'Choose the exact hardware to reserve.'),
        field('Session minutes', minutes, 'Includes startup, idle time and teardown. The session is capped in Compute settings.'),
        colab ? h('div', {}, field(idleSetting[0], idleMinutes,
          'Release after this many minutes without compute activity, or at the session time cap if it comes first.'), idleError) : null,
        budget, h('div', { class: 'nx-remote-actions' }, quoteButton, start), preview, memoryPreview);
      const session = h('div', { class: 'nx-remote-fields', hidden: true },
        h('div', { class: 'nx-remote-actions' }, identity, phase), details, readings.el, idleInfo,
        h('div', { class: 'nx-remote-actions' }, use, notebook, stop));
      body.append(h('div', { class: 'nx-remote-fields' }, accountInfo, switcher, choose, session, assignments, statusLine));
      function update() {
        choose.hidden = !!active || !!sessionId;
        session.hidden = !active;
        const offer = state?.offers.find(o => o.id === selection.value);
        const account = state?.providers.find(p => p.id === provider);
        const signing = state?.colab_signin;
        const needsBudget = offer?.requires_paid_budget && colabCapKeys.some(k => !state.caps[k]);
        if (needsBudget && budget.hidden) {
          for (const key of colabCapKeys) inputs[key].value = state.caps[key] || '';
        }
        budget.hidden = !needsBudget;
        for (const input of Object.values(inputs)) input.disabled = busy;
        save.disabled = busy || !colabCapKeys.every(k => {
          const input = inputs[k];
          return input.valueAsNumber > 0 && input.valueAsNumber <= Number(input.max);
        });
        signin.hidden = !colab || !!account?.connected;
        signin.disabled = busy || signing === 'waiting' || signing === 'code';
        consent.hidden = !colab || signing !== 'code';
        sendCode.disabled = busy;
        connect.hidden = colab && !account?.connected;
        connect.disabled = busy;
        const value = idleMinutes.valueAsNumber;
        const invalidIdle = colab && (!Number.isInteger(value) || value < Number(idleMinutes.min) || value > Number(idleMinutes.max));
        idleError.hidden = !invalidIdle;
        idleMinutes.setAttribute('aria-invalid', String(invalidIdle));
        if (invalidIdle) idleMinutes.setAttribute('aria-describedby', idleError.id);
        else idleMinutes.removeAttribute('aria-describedby');
        selection.disabled = minutes.disabled = idleMinutes.disabled = busy;
        quoteButton.disabled = busy || !selection.value || needsBudget || invalidIdle;
        start.disabled = busy || !quote || needsBudget;
        use.hidden = !onSelect || !!active?.notebook_only;
        use.disabled = busy || !canUse(active);
        notebook.hidden = !active?.notebook_only;
        notebook.disabled = busy || active?.state !== 'ready';
        stop.disabled = busy || active?.state === 'stopping';
        set(stop, active?.state === 'release_failed' ? 'Retry release' : 'Stop machine');
      }
      function draw(next) {
        if (!next || gone) return;
        if (state && Object.keys(next.caps).some(k => state.caps[k] !== next.caps[k])) {
          clearPreview();
        }
        state = next;
        const live = next.sessions.filter(s => s.provider === provider && s.state !== 'stopped');
        if (picked && picked !== 'new' && !live.some(s => s.id === picked)) picked = null;
        active = sessionId ? live.find(s => s.id === sessionId) : picked === 'new' ? null : live.find(s => s.id === picked) || live[0];
        const rows = JSON.stringify([live.map(s => [s.id, s.name, s.state]), active?.id || picked || '']);
        if (switcher.dataset.rows !== rows) {
          switcher.dataset.rows = rows;
          switcher.hidden = !!sessionId || !live.length;
          switcher.replaceChildren(...live.map(s => button(s.name.replace(/ · Standard$/, '') + ' · ' + status(s.state),
            () => { picked = s.id; draw(state); }, active?.id === s.id ? 'tog on' : 'open')),
            button('Another machine…', () => { picked = 'new'; clearPreview(); draw(state); }, active ? 'open' : 'tog on'));
        }
        const account = next.providers.find(p => p.id === provider);
        if (colab) {
          if (!idleEdited) idleMinutes.value = next.caps.colab_idle_minutes;
          const quota = account?.free_quota || {};
          const rate = account?.rate == null ? '' : Number(account.rate).toFixed(3) + ' CU/hr';
          const amount = account?.paid_units ? Number(account.paid_units).toFixed(3) + ' paid CU' :
            quota.remaining_tokens != null ? quota.remaining_tokens + ' free quota tokens' : '0 paid CU';
          const refill = quota.next_refill ? 'Refill ' + new Date(Number(quota.next_refill) * 1000).toLocaleString() : '';
          set(accountInfo, account?.connected ? [account.tier, amount, rate, refill,
            account.eligibility ? '' : 'Machine eligibility unavailable'].filter(Boolean).join(' · ') :
            ({ waiting: 'Waiting for Google sign-in…', code: 'Continue sign-in in your browser.', failed: 'Google sign-in did not complete. Try again.' })[next.colab_signin] || '');
        } else set(accountInfo, account?.detail || '');
        minutes.max = next.caps.max_minutes;
        if (Number(minutes.value) > next.caps.max_minutes) {
          minutes.value = next.caps.max_minutes; invalidate();
        }
        const offers = next.offers.filter(o => o.provider === provider);
        const keys = JSON.stringify(offers.map(o => [o.id, o.name, o.price_hr, o.memory_gb, o.requires_paid_budget]));
        if (keys !== offerKey) {
          const old = selection.value;
          offerKey = keys;
          selection.replaceChildren(h('option', { value: '' }, 'Choose…'), ...offers.map(o =>
            h('option', { value: o.id }, [o.name, o.memory_gb ? o.memory_gb + (o.memory_alt_gb ? ' or ' + o.memory_alt_gb : '') + ' GiB' : '',
              o.provider === 'runpod' ? money(o.price_hr) + '/h' : ''].filter(Boolean).join(' · '))));
          if (offers.some(o => o.id === old)) selection.value = old;
          else invalidate();
        }
        const existing = colab && !sessionId ? next.colab_assignments || [] : [];
        const assignmentKey = JSON.stringify(existing);
        if (assignments.dataset.rows !== assignmentKey) {
          assignments.dataset.rows = assignmentKey;
          assignments.hidden = !existing.length;
          assignments.replaceChildren(...existing.map(row => h('div', { class: 'nx-remote-actions' },
            h('span', {}, 'Existing Colab ' + (row.accelerator === 'NONE' ? 'CPU' : row.accelerator) +
              (row.shape === 'HIGH_RAM' ? ' · High-RAM' : '')),
            button('Release assignment', () => act(async () => {
              draw(await call('stop-assignment', { id: row.id }));
              set(statusLine, 'Colab assignment released');
            }), 'stop'))));
        }
        if (active) {
          const hw = active.hardware || {};
          if (statusLine.textContent === 'Reading machine status…') set(statusLine, '');
          set(identity, active.name);
          set(phase, status(active.state));
          set(details, active.error || hw.gpu || '');
          set(idleInfo, idle(active));
          readings.draw(active);
        } else {
          const last = next.sessions.at(-1);
          const released = next.sessions.find(s => s.id === (stoppingId || sessionId) && s.state === 'stopped');
          if (released) {
            const fallback = restoredTargets.value;
            const backOn = fallback?.id === released.id ? ' · back on ' + fallback.labels.join(' and ') : '';
            set(statusLine, 'Machine released' + backOn + (released.error === 'Idle limit reached' ? ' · idle limit reached' : ''));
          }
          else if (sessionId) set(statusLine, 'Reading machine status…');
          else if (last?.error) set(statusLine, last.error);
        }
        update();
      }
      update();
      scope.add(watchCompute(draw));
      act(async () => draw(await call('status')));
      if (colab && !sessionId) call('connect', { provider }).then(draw, () => {});
    },
  });
}

export function mountComputeAccount(host, scope) {
  const fields = {
    max_usd: ['Spending cap · USD', { min: 0, max: 2, step: .1 }],
    max_minutes: ['Session time cap · minutes', { min: 1, max: 120, step: 1 }],
    colab_idle_minutes: idleSetting,
    ...colabCaps,
  };
  const inputs = {};
  const grid = h('div', { class: 'p7-grid' }, ...Object.entries(fields).map(([key, [label, props]]) => {
    const input = inputs[key] = number(label, props);
    input.oninput = () => dirty.add(key);
    return field(label, input, key === 'colab_idle_minutes' ? 'Default for new Colab sessions.' : key.startsWith('colab') ?
      'Set both Colab values to zero for free mode. Paid sessions reserve the unit cap multiplied by the price you enter.' : 'Applies to reservations in the Compute ledger.');
  }));
  const dirty = new Set();
  const ledger = h('div', { class: 'p7-content' });
  const message = h('div', { class: 'p7-basis', role: 'status' });
  let live = false, saving = false, closed = false, lastLedger;
  const save = button('Save caps', async () => {
    saving = save.disabled = true;
    try {
      const next = await call('caps', { set: Object.fromEntries(Object.entries(inputs).map(([k, v]) => [k, Number(v.value)])) });
      dirty.clear();
      draw(next);
      set(message, 'Caps saved');
    } catch (e) { set(message, e.message); }
    finally { saving = false; save.disabled = live; }
  });
  save.disabled = true;
  host.classList.add('p7-fill');
  host.append(h('div', { class: 'nx-remote-actions' }, machineButton(null, { provider: 'colab', label: 'Colab machines…' }),
    button('RunPod sign-in…', () => openTerm('shell'), 'open')),
    grid, h('div', { class: 'nx-remote-actions' }, save), message, ledger);
  const title = h('div', { class: 'nx-page-t' });
  function draw(data) {
    if (closed || !data) return;
    live = data.sessions.some(s => s.state !== 'stopped');
    for (const [key, input] of Object.entries(inputs)) {
      input.disabled = live;
      if (!dirty.has(key)) input.value = data.caps[key];
    }
    save.disabled = live || saving;
    const rows = data.sessions.slice().reverse().map(s => [s.name, status(s.state),
      new Date(s.started * 1000).toLocaleString(), money(s.cost_usd), s.units == null ? '—' : Number(s.units).toFixed(3)]);
    const key = JSON.stringify(rows);
    if (lastLedger !== key) {
      lastLedger = key;
      set(title, 'Ledger · ' + money(data.spent_usd) + ' estimated');
      ledger.replaceChildren(title, table(['Machine', 'State', 'Started', 'Cost', 'Compute units'], rows));
    }
  }
  scope.add(() => { closed = true; });
  scope.add(effect(() => draw(topic('compute').value)));
  call('status').then(draw, e => set(message, e.message));
}

export function mountMachineTelemetry(mast) {
  const frame = mast.querySelector('.nx-mast');
  const brand = frame?.querySelector('.nx-brand-cluster');
  const banner = brand?.querySelector('.nx-wide-banner');
  const tag = frame?.querySelector('.nx-tag');
  const voyage = tag?.querySelector('.nx-voyage');
  const iconSlot = tag?.querySelector('#nx-icon-slot');
  if (!banner || !voyage || !iconSlot) return () => {};
  let machine;
  const provider = h('strong', { class: 'tl-chip' });
  const phase = h('span', { class: 'tl-act' });
  const readings = machineReadings(true);
  const summary = ['tl-chip', 'tl-name', 'tl-n', 'tl-n', 'tl-n'].map(className => h('span', { class: className }));
  const button = h('button', { type: 'button', class: 'nx-remote-status nx-telem-bar', hidden: true,
    'aria-label': 'Remote machine status', 'aria-haspopup': 'dialog',
    onclick: () => { if (machine) openMachines(null, available, null, machine.provider, undefined, machine.id); },
  }, h('span', { class: 'nx-remote-full' }, h('span', { class: 'tl-line' }, provider, phase), readings.el),
  h('span', { class: 'nx-remote-summary' }, summary), h('span', { class: 'nx-remote-dot', 'aria-hidden': 'true' }));
  const host = h('div', { class: 'nx-remote-telem' }, button);
  frame.append(host);

  function layout() {
    if (!machine) return;
    const rect = node => node.getBoundingClientRect();
    const frameBox = rect(frame), tagBox = rect(tag), voyageBox = rect(voyage);
    const icons = rect(tag.querySelector('.nx-icon-line') || iconSlot);
    const left = Math.max(rect(brand).right, rect(banner).right);
    const innerRight = frameBox.right - parseFloat(getComputedStyle(frame).paddingRight);
    // The top band can extend past the icon row's left edge. On a stacked masthead,
    // the area to the right of both rows is also available.
    const bands = [
      [left, frameBox.top, Math.min(tagBox.left, icons.left), frameBox.bottom - frame.clientTop - 3],
      [left, frameBox.top, Math.min(tagBox.left, voyageBox.left), icons.top],
      [Math.max(left, tagBox.right, icons.right), frameBox.top, innerRight, frameBox.bottom - frame.clientTop - 3],
    ];
    const gap = 2;
    for (const view of ['full', 'compact', 'short', 'dot']) {
      host.dataset.view = view;
      const { width, height } = rect(button);
      const band = bands.find(([x, y, right, bottom]) => right - x >= width + 2 * gap && bottom - y >= height + 2 * gap);
      if (!band) continue;
      const [x, y, right, bottom] = band;
      host.style.left = (x + (right - x - width) / 2 - frameBox.left) + 'px';
      host.style.top = (y + (bottom - y - height) / 2 - frameBox.top) + 'px';
      host.style.visibility = 'visible';
      return;
    }
    host.style.visibility = 'hidden';
  }
  const observer = new ResizeObserver(layout);
  for (const el of [frame, brand, banner, tag, voyage, iconSlot]) observer.observe(el);
  call('status').catch(e => toast({ kind: 'err', text: e.message }));
  const stop = effect(() => {
    const s = topic('remote_machine').value;
    machine = s;
    button.hidden = !s;
    if (!s) return;
    const hw = s.hardware || {};
    const providerName = providerNames[s.provider] || s.provider;
    const device = hw.gpu?.replace(/^(NVIDIA|Tesla) /, '') || (hw.device === 'cpu' ? 'CPU' : '');
    set(provider, [providerName, device].filter(Boolean).join(' '));
    set(phase, status(s.state));
    const metrics = readings.draw(s);
    const gpu = hw.gpu_utilization == null ? (s.state === 'release_failed' ? 'Pending' : status(s.state)) : 'GPU ' + utilization(hw);
    const units = s.units == null ? '' : Number(s.units).toFixed(3) + ' CU';
    [provider.textContent, gpu, units, money(s.cost_usd), idle(s) || 'Left ' + remaining(s)].forEach((value, i) => set(summary[i], value));
    summary[2].hidden = !units;
    const others = (s.others || []).map(o => o.name.replace(/ · Standard$/, '') + ' ' + status(o.state).toLowerCase());
    const label = [s.name.replace(/ · Standard$/, ''), status(s.state), ...metrics].join(' · ') +
      (others.length ? ' · also ' + others.join(', ') : '');
    button.setAttribute('aria-label', label);
    button.dataset.tiph = label;
    button.dataset.tip = 'Open machine controls.';
    layout();
  });
  return () => { observer.disconnect(); stop(); host.remove(); };
}
