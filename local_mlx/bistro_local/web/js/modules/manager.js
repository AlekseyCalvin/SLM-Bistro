import { h, request, error, bytes, table, field, select } from './common.js';
import { S, set, prop } from '../core.js';
import { UI, toast, openDialog } from '../ui.js';
import { rpc } from '../rpc.js';
const DEVICE = { cpu: 'CPU', mps: 'Apple GPU (MPS)', cuda: 'CUDA GPU' };
const NOTES = {
  system_reserve_gb: '**System reserve** is the minimum memory left for the operating system and other applications during inference. Increasing it makes automatic fitting stream more model weights from disk and holds back reusable caches sooner. The existing reserve floor still applies. It is not a promise against every temporary allocation. Training has its own step-boundary governor. Typical: 2–4 GiB on a 16 GiB machine. Source: the kit’s headroom governor.',
  mlx_memory_gb: '**MLX memory limit** is a soft allocator ceiling. Above it, MLX waits for submitted work and releases reusable buffers before allocating again. It cannot make an oversized allocation fit by itself; use automatic disk fitting for that. Zero restores the runtime’s recommended working-set limit. Typical: 0, or a ceiling leaving room for the system reserve. Source: MLX set_memory_limit.',
  mlx_wired: '**Wired memory** stays resident and cannot be swapped or compressed. Off lets the operating system reclaim pages. Model pins up to the loaded model’s weight size; Recommended uses the device’s recommended working set. Wiring too much memory can reduce the room available to other applications. Typical: Off when streaming weights or sharing a small machine. Source: MLX set_wired_limit.',
  mlx_cache_mb: '**MLX buffer pool** retains freed GPU allocations for reuse. A larger pool can reduce allocation overhead; a smaller pool returns memory to other work sooner. Clearing it releases unused buffers, not a loaded model’s weights. Typical: 128–512 MiB. Source: MLX set_cache_limit and clear_cache.',
  mps_watermark: '**MPS allocator fraction** limits this PyTorch process to a fraction of the Apple GPU’s recommended working-set size. It is an allocator limit, not a fraction of all physical memory. A lower value may produce an allocation error sooner. This control applies only when PyTorch MPS is present. Training’s governor can impose a stricter ceiling. Typical: 0.9. Source: PyTorch mps.set_per_process_memory_fraction.',
  torch_threads: '**CPU threads** controls PyTorch intra-operation parallelism. More threads help some large operations but can slow small decoding steps through coordination overhead. Zero uses the kit’s detected default: performance cores on this machine, or the effective CPU quota on a container. Typical: 0 initially, then compare measured throughput. Source: PyTorch set_num_threads.',
  train_device: '**Default training device** is used by PyTorch training when a run does not choose a different target. CPU, an Apple GPU through MPS, and CUDA appear only when detected here. The MLX target remains a separate runtime choice in ATELIER. Source: the local training registry and runtime capability probe.',
  torch_device: '**Interpretability device** chooses where PyTorch tools run while chat uses an MLX backend. SAE, NLA, manifolds and steering use PyTorch hooks. CPU uses ordinary memory; a supported GPU can accelerate compatible operations. Source: the local dual-runtime facade.',
  preflight: '**Oversize models** can be fitted by keeping only part of their weights resident and reading the rest from disk. Dense MLX models stream blocks; mixture-of-experts models cache the exact routed experts. PyTorch uses disk offload; llama.cpp fits its GPU layers. This is slower and preserves the model computation. Load as configured honors explicit placement and can fail if it exceeds memory. Source: the kit’s headroom and offload policy.',
  kv_reuse: '**Prompt reuse** keeps key/value states for compatible prompt prefixes, avoiding repeated prefill work. Each entry is scoped to the model and its generation/cache configuration. Turning reuse off stops reading and inserting reusable prompt entries; it does not remove files already saved. Source: the kit’s KV tiers and mlx-lm prompt-cache matching.',
  kv_persist: '**Persist prompt cache** writes new reusable KV entries to disk so they can survive restarts. Off stops new disk writes; existing compatible disk entries can still be read while reuse is enabled. Clear the disk cache separately to remove those entries. Prompt states may encode private conversation content. Source: KV tiers write-through persistence.',
  kv_hot_mb: '**Hot KV budget** caps reusable prompt states held in memory. Least recently used hot copies are evicted first, and memory pressure can drop them earlier. This budget is separate from the live generation cache and MLX’s freed-buffer pool. Typical: 256 MiB. Source: KV tiers hot-cap enforcement.',
  kv_cold_gb: '**Disk KV budget** caps persisted prompt states. The least recently used disk entries are removed first. A value of zero keeps no persistent entries. This is allocated storage for prompt reuse, separate from model downloads. Typical: 2 GiB. Source: KV tiers disk-cap enforcement.',
};
const LABELS = { system_reserve_gb: 'Memory kept free (GiB)', mlx_memory_gb: 'MLX memory limit (GiB · 0 = default)', mlx_wired: 'MLX wired memory', mlx_cache_mb: 'MLX buffer pool (MiB)', mps_watermark: 'PyTorch MPS allocator fraction', torch_threads: 'CPU threads (0 = automatic)', train_device: 'Default training device', torch_device: 'Interpretability device', preflight: 'Model larger than free memory', kv_reuse: 'Reuse prompt cache', kv_persist: 'Persist prompt cache', kv_hot_mb: 'Hot KV budget (MiB)', kv_cold_gb: 'Disk KV budget (GiB)' };
const BOUNDS = { system_reserve_gb: [0.5, .5], mlx_memory_gb: [0, .5], mlx_cache_mb: [0, 64], mps_watermark: [.05, .05], torch_threads: [0, 1], kv_hot_mb: [0, 32], kv_cold_gb: [0, .25] };
const noteKey = k => ({ mlx_cache_mb: 'manager.mlx-buffer-pool-mb', mlx_wired: 'manager.wired-memory', mlx_memory_gb: 'manager.mlx-memory-ceiling-gb', mps_watermark: 'manager.pytorch-mps-watermark', system_reserve_gb: 'manager.memory-kept-free', kv_hot_mb: 'manager.hot-tier-mb', kv_cold_gb: 'manager.cold-tier-gb', kv_reuse: 'manager.prompt-cache-reuse', kv_persist: 'manager.prompt-cache-persistence' }[k] || '');
function syncLegacy(values) {
  const names = { 'MLX Buffer Pool (MB)': 'mlx_cache_mb', 'MLX Memory Ceiling (GB)': 'mlx_memory_gb', 'Wired Memory': 'mlx_wired', 'KV Tiers (RAM → disk)': 'kv_reuse', 'Hot Tier (MB)': 'kv_hot_mb', 'Cold Tier (GB)': 'kv_cold_gb' };
  for (const key of Object.keys(S.comps)) { const name = names[prop(+key, 'label')]; if (name && name in values) set(+key, values[name], { fire: false }); }
}
function editor(key, data, patch) {
  let input;
  const value = data.values[key];
  if (typeof value === 'boolean') { input = h('input', { type: 'checkbox', checked: value || null, 'aria-label': LABELS[key] }); input.onchange = () => { patch[key] = input.checked; }; }
  else if (BOUNDS[key]) { const [min, step] = BOUNDS[key]; input = h('input', { class: 'in', type: 'number', min, step, value, 'aria-label': LABELS[key] }); input.oninput = () => { patch[key] = Number(input.value); }; }
  else {
    const options = key.endsWith('device') ? data.devices.map(d => [DEVICE[d] || d, d]) : key === 'preflight' ? [['Fit it: stream from disk · slower, same outputs', 'fit'], ['Load as configured', 'as set']] : [['Off', 'off'], ['Loaded model', 'model'], ['Recommended working set', 'recommended']];
    input = select(options, value, v => { patch[key] = v; }, { 'aria-label': LABELS[key] });
  }
  if (key.startsWith('mlx_') && !data.runtimes.some(r => r.runtime === 'MLX' && !/Unavailable/.test(r.device))) input.disabled = true;
  if (key === 'mps_watermark' && !data.devices.includes('mps')) input.disabled = true;
  return field(LABELS[key], input, NOTES[key], noteKey(key));
}

export function hardwarePanel(host, sc) {
  host.classList.add('p7-fill', 'p7-compute'); let dead = false; sc.add(() => { dead = true; });
  const status = h('div', { class: 'p7-basis', role: 'status' }); host.append(status); status.textContent = 'Reading runtime capabilities…';
  request('/api/modules', {}).then(data => {
    if (dead) return;
    syncLegacy(data.values);
    const patch = {}, controls = h('div', { class: 'p7-grid p7-compute-controls' });
    for (const key of ['system_reserve_gb', 'mlx_memory_gb', 'mlx_wired', 'mlx_cache_mb', 'mps_watermark', 'torch_threads', 'train_device', 'torch_device', 'preflight']) controls.append(editor(key, data, patch));
    host.replaceChildren(h('div', { class: 'p7-content p7-runtimes' }, table(['Runtime', 'Computes on', 'Version', 'Used for'], data.runtimes.map(r => [r.runtime, r.device, r.version || 'Not installed', r.use]))), controls,
      h('div', { class: 'p7-row' }, h('button', { class: 'b', onclick: async () => {
        try { const r = await request('/api/modules', { set: patch }); Object.assign(data, r); syncLegacy(r.values); for (const k of Object.keys(patch)) delete patch[k]; status.textContent = 'Saved · applied to idle execution, or on its next operation'; }
        catch (e) { error(e); }
      } }, 'Save hardware'), h('button', { class: 'b quiet', 'data-note': 'manager.kernel-settings', onclick: () => UI.go('manager', 'Kernels') }, 'Kernel settings…'), h('button', { class: 'b quiet', onclick: () => UI.go('manager', 'Runtimes') }, 'Runtime maintenance…')), status);
    status.textContent = 'Capabilities measured by the layout process · settings apply to inference; training keeps its own memory governor';
  }, e => { status.textContent = e.message; error(e); });
}

// the two cache defaults the deck no longer carries (owner, 2026-11-21: prefix cache on by default, its off switch here;
// sliding-window models trim every attention read). They apply as soon as they change.
const CACHE = {
  kv_prefix_reuse: ['Reuse prompt prefixes', '**Prompt prefix reuse** keeps the key/value blocks a prompt prefix produced, hot in memory within a budget and cold on disk, and restores them when a later prompt starts the same way, so the prefix is not computed again. Long conversations and agents resend most of their prompt each turn. On by default.'],
  kv_trim_sliding: ['Trim sliding-window reads', '**Sliding-window trimming** makes a model whose layers attend to a fixed window read only that window in every attention step: prompt chunks and speculative checks as well as single tokens. Outputs are the same; reads are shorter. On by default.'],
};
function cacheSwitches(into, gone) {
  rpc('engine.cache_preferences', {}).then(v => {
    if (gone()) return;
    for (const [key, [label, note]] of Object.entries(CACHE)) {
      const input = h('input', { type: 'checkbox', checked: v?.[key] !== false || null, 'aria-label': label });
      input.onchange = () => rpc('engine.cache_preferences', { update: { [key]: input.checked } })
        .then(r => { input.checked = r?.[key] !== false; toast({ kind: 'ok', text: label + (input.checked ? ' · on' : ' · off') }); }, e => { input.checked = !input.checked; error(e); });
      into.append(field(label, input, note));
    }
  }, () => {});
}

export function cachePanel(host, sc) {
  host.classList.add('p7-fill', 'p7-cache'); let dead = false; sc.add(() => { dead = true; });
  const status = h('div', { class: 'p7-basis', role: 'status' });
  const content = h('div', { class: 'p7-content' }), controls = h('div', { class: 'p7-grid' });
  let patch = {};
  const refresh = async () => {
    try {
      const data = await request('/api/modules', {}); if (dead) return; syncLegacy(data.values); patch = {}; controls.replaceChildren();
      for (const key of ['kv_reuse', 'kv_persist', 'kv_hot_mb', 'kv_cold_gb']) controls.append(editor(key, data, patch));
      const rt = data.runtime;
      cacheSwitches(controls, () => dead);
      const rows = [{ key: 'kv_hot', label: 'Prompt KV in memory', bytes: rt.kv_hot_bytes, policy: 'Least recently used · also released under pressure' }, { key: 'mlx_pool', label: 'MLX freed-buffer pool', bytes: rt.mlx_pool_bytes, policy: 'Reusable allocations · limit set in Hardware' }, ...data.caches];
      content.replaceChildren(table(['Cache', 'Allocated size', 'Policy / location', ''], rows.map(r => [r.label, bytes(r.bytes), h('div', { class: 'p7-path' }, r.policy, r.path ? h('span', null, r.path) : null),
        r.key === 'staging' ? h('button', { class: 'b sm open', onclick: () => UI.go('manager', 'Library') }, 'Manage rows…') : h('button', { class: 'b sm danger', onclick: () => confirmClear(r) }, 'Clear…'),
      ])));
      status.textContent = rt.busy ? 'Runtime busy · live memory sizes unavailable; disk sizes read on refresh' : rt.worker ? 'Actual runtime memory and allocated disk bytes · sizes read on refresh' : 'No execution process · memory caches empty · disk entries can survive restarts';
    } catch (e) { status.textContent = e.message; error(e); }
  };
  const confirmClear = row => openDialog('p7-clear-cache', { title: 'Clear ' + row.label, build(b, cs, dlg, close) {
    dlg.classList.add('fit'); dlg.style.setProperty('--dw', '45rem');
    b.append(h('div', { class: 'p7-path' }, row.path || row.label), h('p', null, 'Cached results will be recomputed. Disk cache clearing is blocked while a model or training run is active.'), h('button', { class: 'b danger', 'data-confirmed': 'true', onclick: async () => {
      try { await request('/api/modules', { clear: row.key }); close(); refresh(); } catch (e) { error(e); }
    } }, 'Clear this cache'));
  } });
  host.append(controls, h('div', { class: 'p7-row' }, h('button', { class: 'b', onclick: async () => { try { await request('/api/modules', { set: patch }); toast({ text: 'Cache policy saved' }); refresh(); } catch (e) { error(e); } } }, 'Save cache policy'), h('button', { class: 'b quiet', onclick: refresh }, 'Refresh sizes')), content, status);
  refresh();
}

const KERNEL_MASTER_NOTES = {
  mac_triton_enabled: '**macOS Triton dispatch** turns on workspace Triton kernel dispatch when a compatible backend is active, falling back cleanly to PyTorch MPS or CPU ops otherwise. Saved immediately across host and worker processes. Source: Triton AppleGPU audit and fallback bridge.',
  mlx_fast_enabled: '**MLX Metal kernels** is the master switch for the custom Metal kernels in mlx_fast (qmm, gqa, norm, mtp, chain). Turning it off forces standard ops across every path while preserving individual preferences. Source: bistro_local mlx_fast registry.',
};

export function kernelsPanel(host, sc) {
  host.classList.add('p7-fill', 'p7-kernels');
  let dead = false;
  sc.add(() => { dead = true; });
  const status = h('div', { class: 'p7-basis', role: 'status' });
  const controls = h('div', { class: 'p7-grid' });
  const content = h('div', { class: 'p7-content' });

  const render = data => {
    const info = data?.kernels;
    if (!info) {
      controls.replaceChildren();
      content.replaceChildren();
      status.textContent = 'Kernel inventory unavailable';
      return;
    }
    const toggles = info.toggles || {};
    const saveToggle = async (key, label, checked, inputEl, noteText) => {
      inputEl.disabled = true;
      try {
        const res = await request('/api/modules', { set: { [key]: checked } });
        if (dead) return;
        render(res);
        toast({ kind: 'ok', text: `${label} · ${checked ? 'on' : 'off'}` });
      } catch (e) {
        inputEl.checked = !checked;
        inputEl.disabled = false;
        if (noteText) status.textContent = noteText;
        error(e);
      }
    };

    const masterSwitch = (key, label, noteKey) => {
      const input = h('input', { type: 'checkbox', checked: toggles[key] !== false || null, 'aria-label': label });
      input.onchange = () => saveToggle(key, label, input.checked, input);
      return field(label, input, KERNEL_MASTER_NOTES[key], noteKey);
    };

    controls.replaceChildren(
      masterSwitch('mac_triton_enabled', 'macOS Triton dispatch', 'manager.macos-triton-build'),
      masterSwitch('mlx_fast_enabled', 'MLX Metal kernels', 'manager.mlx-kernels'),
    );

    const rows = (info.rows || []).map(r => {
      let toggleCell;
      if (r.id === 'macos-triton') {
        toggleCell = h('span', { class: 'p7-path' }, toggles.mac_triton_enabled !== false ? 'Above · on' : 'Above · off');
      } else if (r.setting_key) {
        const box = h('input', { type: 'checkbox', checked: r.enabled !== false || null, 'aria-label': `Enable ${r.name}` });
        box.onchange = () => saveToggle(r.setting_key, r.name, box.checked, box);
        toggleCell = box;
      } else {
        toggleCell = h('span', { class: 'p7-path' }, 'Readout');
      }
      return [
        h('span', { class: 'f-n has-info', 'data-note': r.note_key || 'manager.kernels' }, r.name),
        r.version || 'Unknown',
        r.status || 'Unknown',
        h('div', { class: 'p7-path' }, r.detail || ''),
        toggleCell,
      ];
    });

    content.replaceChildren(table(['Kernel', 'Version', 'Status', 'Detail', 'Toggle'], rows));
    status.textContent = info.summary || 'Kernel status loaded';
  };

  const refresh = async () => {
    status.textContent = 'Reading kernel status…';
    try {
      const data = await request('/api/modules', {});
      if (dead) return;
      syncLegacy(data.values || {});
      render(data);
    } catch (e) {
      if (dead) return;
      status.textContent = e.message;
      error(e);
    }
  };

  host.append(
    controls,
    h('div', { class: 'p7-row' },
      h('button', { class: 'b quiet', 'data-note': 'manager.refresh-kernels', onclick: refresh }, 'Refresh status'),
      h('button', { class: 'b quiet', 'data-note': 'manager.open-components', onclick: () => UI.go('manager', 'Components') }, 'Open Components…'),
    ),
    content,
    status,
  );
  refresh();
}
