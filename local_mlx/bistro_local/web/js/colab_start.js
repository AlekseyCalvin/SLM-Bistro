// Run on Colab: the one pop-up that starts a remote GPU for a model. Everything after it happens in the normal
// screens: the start shows as the first stage of the load panel, the model loads through the setup deck's own Load
// on that machine, and it answers in the BISTRO chat and trains in ATELIER like a local model.
// Server side: bistro_local/compute_launch.py (/api/colab/launch, topic colab_launch).
import { h, api } from './core.js';
import { effect, topic } from './rx.js';
import { UI, openDialog, toast } from './ui.js';
import { machineButton } from './compute.js';

const call = (action, body = {}) => api('/api/compute/' + action, body);
const gb = n => n == null ? '' : `${Number(n).toFixed(n < 20 ? 1 : 0)} GB`;
// The A100 arrives with 40 or 80 GB depending on what Colab has free (compute_remote.COLAB_VRAM_ALT_GIB).
const mem = o => o.memory_alt_gb ? `${Number(o.memory_gb).toFixed(0)} or ${gb(o.memory_alt_gb)}` : gb(o.memory_gb);
// Price per hour when the offer carries one, marked "about" until the account's own billing rate has been seen for
// that machine (compute_remote._cu_hr); the free tier says so; otherwise the masthead shows the live rate.
const perHour = o => o.price_hr > 0
  ? (o.price_basis === 'measured' ? '' : 'about ') + '$' + Number(o.price_hr).toFixed(o.price_hr < 1 ? 2 : 1) + '/h'
  : o.free_tier ? 'free tier' : '';

function currentModel() {
  const w = topic('workspace').value;
  return UI.modelPanel?.repo?.() || w?.repo || w?.id || '';
}

function runnable(offers) {
  return (offers || []).filter(o => o.provider === 'colab' && o.device === 'cuda' && !o.notebook_only);
}

export function openColabStart({ model = '', target = '' } = {}) {
  openDialog('nx-colab-start', {
    title: 'Run on Colab',
    build(body, scope, dialog, close) {
      dialog.setAttribute('aria-label', 'Run on Colab');
      dialog.style.setProperty('--dw', '40rem');
      dialog.classList.add('fit', 'cs-dlg');
      let chosen = target, busy = false, gone = false;
      scope.add(() => { gone = true; });

      const account = h('div', { class: 'cs-account', role: 'status', 'data-note': 'bistro.colab-account', 'data-tiph': 'Colab account' });
      const gpus = h('div', { class: 'cs-gpus', role: 'radiogroup', 'aria-label': 'GPU', 'data-note': 'bistro.colab-gpu', 'data-tiph': 'GPU' });
      const modelIn = h('input', { class: 'in cs-model', value: model || currentModel(), spellcheck: false, autocomplete: 'off',
        placeholder: 'owner/model on the Hugging Face Hub', 'aria-label': 'Model', 'data-note': 'bistro.colab-model', 'data-tiph': 'Model' });
      const idleIn = h('input', { type: 'number', class: 'in cs-idle', min: 1, max: 240, step: 1, 'aria-label': 'Release after idle minutes',
        'data-note': 'bistro.colab-idle', 'data-tiph': 'Idle release' });
      const status = h('div', { class: 'cs-status', role: 'status' });
      const signin = h('span', { class: 'cs-signin', hidden: true }, machineButton(null, { provider: 'colab', label: 'Sign in to Colab…' }));
      const start = h('button', { type: 'button', class: 'b primary cs-go', 'data-note': 'bistro.colab-start', 'data-tiph': 'Start' }, 'Start');

      function draw(compute) {
        if (gone) return;
        const acct = compute?.providers?.find(p => p.id === 'colab');
        const offers = runnable(compute?.offers);
        signin.hidden = !!acct?.connected;
        account.textContent = acct?.connected
          ? [acct.tier, acct.paid_units != null ? `${Number(acct.paid_units).toFixed(1)} compute units` : '',
             acct.rate ? `using ${Number(acct.rate).toFixed(2)} units/h now` : ''].filter(Boolean).join(' · ')
          : (acct?.detail || 'Checking your Colab account…');
        if (!chosen || !offers.some(o => o.id === chosen)) {
          const pick = offers.find(o => /T4/i.test(o.name) && !o.requires_paid_budget) || offers.find(o => /L4/i.test(o.name)) || offers[0];
          chosen = pick?.id || '';
        }
        gpus.replaceChildren(...offers.map(o => {
          const on = o.id === chosen;
          const b = h('button', { type: 'button', class: 'cs-gpu' + (on ? ' on' : ''), role: 'radio', 'aria-checked': String(on),
            'data-note': 'bistro.colab-gpu' },
            h('span', { class: 'cs-gpu-name' }, o.name),
            h('span', { class: 'cs-gpu-facts' }, [mem(o), perHour(o)].filter(Boolean).join(' · ')));
          b.onclick = () => { chosen = o.id; draw(topic('compute').value); };
          return b;
        }));
        if (!offers.length) gpus.append(h('div', { class: 'cs-empty' }, acct?.connected ? 'No GPUs offered right now; refresh in a minute.' : 'Sign in to see the GPUs your account offers.'));
        if (!idleIn.value) idleIn.value = String(compute?.caps?.colab_idle_minutes || 15);
        const live = (compute?.sessions || []).filter(s => ['starting', 'ready', 'busy'].includes(s.state));
        start.disabled = busy || !chosen || !modelIn.value.trim();
        if (live.length && !busy) status.textContent = `${live.map(s => (s.name || 'A machine').replace(/ · Standard$/, '')).join(' and ')} ${live.length > 1 ? 'are' : 'is'} running. ` +
          'Start adds another machine and loads the model there; the chat moves to it, and the running machines stay up for training, merges or evaluation until you stop them.';
        else if (!busy && /already (starting|running)/.test(status.textContent)) status.textContent = '';
      }

      start.onclick = async () => {
        const repo = modelIn.value.trim();
        if (!repo || !chosen || busy) return;
        busy = true; draw(topic('compute').value);
        status.textContent = 'Requesting the machine…';
        try {
          await api('/api/model/register', { model: repo, kind: 'model', select: true }).catch(() => null);
          await api('/api/colab/launch', { target: chosen, model: repo, idle_minutes: Number(idleIn.value) || undefined });
          toast({ kind: 'ok', text: `Starting a Colab GPU for ${repo.split('/').pop()}; the load panel shows each step.` });
          close();
        } catch (e) {
          status.textContent = String(e.message || e);
        } finally { busy = false; draw(topic('compute').value); }
      };
      modelIn.oninput = () => draw(topic('compute').value);
      modelIn.onkeydown = e => { if (e.key === 'Enter') start.click(); };

      body.append(h('div', { class: 'cs-body' },
        h('div', { class: 'cs-row' }, account, signin),
        h('label', { class: 'cs-label' }, 'GPU'), gpus,
        h('label', { class: 'cs-label' }, 'Model'), modelIn,
        h('div', { class: 'cs-line' }, h('label', { class: 'cs-label' }, 'Release after'), idleIn, h('span', { class: 'cs-unit' }, 'idle minutes')),
        h('div', { class: 'cs-actions' }, start, status)));
      scope.add(effect(() => draw(topic('compute').value)));
      call('connect', { provider: 'colab' }).then(draw, e => { if (!gone) account.textContent = String(e.message || e); });
      setTimeout(() => modelIn.focus(), 0);
    },
  });
}

// Once the machine is up, hand the model to the setup deck's own Load on that machine.
export function mountColabStart() {
  // Several machines may start at once; each launch's ready or failed state is handled once, by id.
  const handled = new Set();
  try { for (const key of JSON.parse(sessionStorage.getItem('bistro.colab.handled') || '[]')) handled.add(key); } catch {}
  const mark = key => {
    handled.add(key);
    try { sessionStorage.setItem('bistro.colab.handled', JSON.stringify([...handled].slice(-20))); } catch {}
  };
  // Keep the stop handle: Signalium holds watchers through WeakRefs, so an effect nobody references is collected
  // and silently stops reacting (2026-12-01: the T4 came up and nothing loaded).
  UI.stopColabLaunch?.();
  UI.stopColabLaunch = effect(() => {
    const value = topic('colab_launch').value;
    if (!value?.id) return;
    const launches = Object.values(value.launches || { [value.id]: value }).sort((a, b) => (a.started || 0) - (b.started || 0));
    for (const launch of launches) {
      if (launch.state === 'failed' && !handled.has(launch.id + ':failed')) {
        mark(launch.id + ':failed');
        toast({ kind: 'err', title: (launch.name || 'Colab machine') + ' did not start', text: launch.error || 'See Activity for the provider’s message.' });
      }
      if (launch.state !== 'ready' || handled.has(launch.id)) continue;
      mark(launch.id);
      if (topic('engine').value?.remote?.session_id === launch.id) continue;   // already loaded there
      (async () => {
        await UI.modelPanel?.useMachine?.(launch.id);
        await UI.modelPanel?.load?.(launch.model);
      })().catch(e => toast({ kind: 'err', title: 'Load on Colab failed', text: String(e.message || e) }));
    }
  });
  // A Colab entry in the Menu row, beside Load and Setup.
  const addBarButton = () => {
    const bar = document.getElementById('bar-model');
    if (!bar || bar.querySelector('.cs-bar')) return;
    const grp = bar.querySelector('.nx-bar-grp') || bar;
    grp.append(h('button', { type: 'button', class: 'b sm nx-marble cs-bar', 'data-note': 'bistro.colab-start', 'data-tiph': 'Run on Colab',
      onclick: () => openColabStart() }, 'Colab…'));
  };
  window.addEventListener('bistro:bars', addBarButton);
  addBarButton();
}
