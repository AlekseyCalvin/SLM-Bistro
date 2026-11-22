// MANAGER -> Folders: library roots and moving managed checkpoints (NEON4 · H11).
// Exports mountLibraryRoots(host, optsOrScope) -> { refresh(), dispose(), el }.
// Uses Sol's E7 RPCs: engine.storage_roots, engine.set_library_roots, engine.move_model,
// plus engine.status / engine.unload and /api/library for managed checkpoint inventory.

import { S, h, api, ICON } from './core.js';
import { rpc } from './rpc.js';
import { effect, topic } from './rx.js';
import { pickPaths } from './native.js';
import { glyph } from './instruments.js';
import { toast } from './ui.js';
import { ensureHarnessCss } from './talk_list.js';

function formatBytesDec(n) {
  const v = Number(n);
  if (!Number.isFinite(v) || v < 0) return '—';
  if (v >= 1e12) return `${(v / 1e12).toFixed(1)} TB`;
  if (v >= 1e9) return `${(v / 1e9).toFixed(v >= 100e9 ? 0 : 1)} GB`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(v >= 100e6 ? 0 : 1)} MB`;
  if (v >= 1e3) return `${Math.round(v / 1e3)} KB`;
  return `${Math.round(v)} B`;
}

function formatReadSpeed(bps) {
  const v = Number(bps);
  if (!Number.isFinite(v) || v <= 0) return '';
  if (v >= 1e9) return `reads ${(v / 1e9).toFixed(1)} GB/s`;
  if (v >= 1e6) return `reads ${Math.round(v / 1e6)} MB/s`;
  return `reads ${Math.round(v / 1e3)} KB/s`;
}

function shortFolderName(p) {
  const s = String(p || '').replace(/\/+$/, '');
  const parts = s.split('/').filter(Boolean);
  return parts[parts.length - 1] || s || '/';
}

function normalizePath(p) {
  return String(p || '').replace(/\/+$/, '');
}

function isPathInside(child, parent) {
  const c = normalizePath(child);
  const p = normalizePath(parent);
  return !!c && !!p && (c === p || c.startsWith(p + '/'));
}

export function isCheckpointLoaded(item, status) {
  if (!status?.loaded || !item?.path) return false;
  const sp = normalizePath(status.path);
  const ip = normalizePath(item.path);
  if (sp && (isPathInside(sp, ip) || isPathInside(ip, sp))) return true;
  if (!sp && status.repo && item.id && status.repo === item.id) return true;
  return false;
}

export function isMovableCheckpoint(item, roots) {
  if (!item || item.kind !== 'model' || item.status !== 'kept' || !item.path) return false;
  if (item.source === 'legacy-cache' || item.source === 'imported' || item.source === 'staging') return false;
  const p = normalizePath(item.path);
  for (const r of (roots || [])) {
    const rootPath = normalizePath(r.root);
    if (!rootPath) continue;
    if (p.startsWith(rootPath + '/models/') || p.startsWith(rootPath + '/quantized/')) {
      return true;
    }
  }
  return false;
}

function rootOfCheckpoint(item, roots) {
  if (item.root) {
    const nr = normalizePath(item.root);
    const hit = (roots || []).find(r => normalizePath(r.root) === nr);
    if (hit) return hit.root;
  }
  const p = normalizePath(item.path);
  const sorted = [...(roots || [])].sort((a, b) => String(b.root).length - String(a.root).length);
  const hit = sorted.find(r => isPathInside(p, r.root));
  return hit ? hit.root : '';
}

// Viewport-clamped floating menu for Move to… choices.
let activeLibMenu = null;
function closeLibMenu() {
  if (activeLibMenu) {
    const fn = activeLibMenu;
    activeLibMenu = null;
    fn();
  }
}

function openDestinationMenu(anchor, choices, onChoose) {
  closeLibMenu();
  const layer = document.getElementById('layer') || document.body;
  const box = h('div', { class: 'nx-menu2 hx-tl-menu', role: 'menu' });

  const cleanup = () => {
    box.remove();
    document.removeEventListener('mousedown', onDocDown, true);
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('blur', cleanup);
    if (activeLibMenu === cleanup) activeLibMenu = null;
  };
  activeLibMenu = cleanup;
  const onDocDown = e => { if (!box.contains(e.target)) cleanup(); };
  const onKey = e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); cleanup(); } };

  box.append(h('div', { class: 'mh' }, 'Move to folder'));
  for (const r of choices) {
    const speed = formatReadSpeed(r.read_bytes_per_s);
    const meta = [formatBytesDec(r.free_bytes) + ' free', speed].filter(Boolean).join(' · ');
    box.append(h('button', {
      type: 'button',
      role: 'menuitem',
      onclick: e => { e.stopPropagation(); cleanup(); onChoose(r.root); },
    },
      h('span', { class: 'hx-menu-lbl' }, r.root),
      h('span', { class: 'k' }, meta),
    ));
  }

  layer.append(box);
  const pad = 8;
  const ar = anchor.getBoundingClientRect();
  const br = box.getBoundingClientRect();
  let x = ar.right - br.width;
  if (x < pad) x = ar.left;
  x = Math.max(pad, Math.min(x, window.innerWidth - br.width - pad));
  let y = ar.bottom + 4;
  if (y + br.height > window.innerHeight - pad) y = ar.top - br.height - 4;
  y = Math.max(pad, Math.min(y, window.innerHeight - br.height - pad));
  box.style.left = Math.round(x) + 'px';
  box.style.top = Math.round(y) + 'px';

  setTimeout(() => {
    document.addEventListener('mousedown', onDocDown, true);
    document.addEventListener('keydown', onKey, true);
    window.addEventListener('blur', cleanup);
  }, 0);
}

export function mountLibraryRoots(host, optsOrScope = {}) {
  ensureHarnessCss();
  const isScope = optsOrScope && typeof optsOrScope.add === 'function';
  const opts = isScope ? {} : (optsOrScope || {});
  const {
    rpcCall = rpc,
    apiCall = api,
    pickFolder = () => pickPaths({ mode: 'folder', message: 'Choose a library folder' }),
    watchTopics = true,
  } = opts;

  const state = {
    roots: [],
    items: [], itemsRead: false,
    status: null,
    measuring: false,
    savingRoots: false,
    unloading: false,
    dragIndex: -1,
    activeMove: null,    // { path, destRoot, stage, completed, total, file, ctrl }
    moveNote: new Map(), // path -> { kind: 'done'|'cancelled'|'error', text, pct }
    disposed: false,
  };

  const el = h('section', { class: 'hx-lib', 'aria-label': 'Library folders and checkpoint placement' });

  // ── Section 1: Library roots ────────────────────────────────────────────────────────────────────────────
  const addBtn = h('button', {
    type: 'button',
    class: 'b sm',
    'data-tiph': 'Add library folder',
    'data-tipmd': 'Choose an existing folder to store and serve checkpoints. New downloads pick the fastest root that keeps its free-space reserve.',
  },
    h('span', { class: 'hx-lib-ico', html: ICON.folder, 'aria-hidden': 'true' }),
    h('span', null, 'Add folder…'),
  );
  const measureBtn = h('button', {
    type: 'button',
    class: 'b sm',
    'data-tiph': 'Measure read speeds',
    'data-tipmd': 'Run a small uncached sequential read check on any root without a recent reading.',
  }, 'Measure');

  const confirmBar = h('div', { class: 'hx-lib-confirm', hidden: true, role: 'alertdialog', 'aria-label': 'Confirm removal' });
  const rootsList = h('div', { class: 'hx-lib-roots' });

  const rootsSec = h('div', { class: 'hx-lib-sec' },
    h('div', { class: 'hx-lib-head' },
      h('span', { class: 'hx-lib-k' }, 'LIBRARY ROOTS'),
      h('div', { class: 'hx-lib-head-acts' }, addBtn, measureBtn),
    ),
    confirmBar,
    rootsList,
  );

  // ── Section 2: Managed checkpoints (Move to…) ───────────────────────────────────────────────────────────
  const refreshModelsBtn = h('button', {
    type: 'button',
    class: 'b sm quiet',
    onclick: () => refreshAll(),
  }, 'Refresh');
  const modelsList = h('div', { class: 'hx-lib-models' });

  const modelsSec = h('div', { class: 'hx-lib-sec' },
    h('div', { class: 'hx-lib-head' },
      h('span', { class: 'hx-lib-k' }, 'MANAGED CHECKPOINTS'),
      h('div', { class: 'hx-lib-head-acts' }, refreshModelsBtn),
    ),
    modelsList,
  );

  el.append(rootsSec, modelsSec);
  host.append(el);

  const hideConfirm = () => {
    confirmBar.hidden = true;
    confirmBar.textContent = '';
  };

  const syncMeasureBtn = () => {
    measureBtn.disabled = state.measuring || state.savingRoots;
    measureBtn.textContent = '';
    if (state.measuring) {
      measureBtn.append(glyph('turn', 'orn-turn hx-lib-orn'), document.createTextNode('Measuring…'));
    } else {
      measureBtn.textContent = 'Measure';
    }
  };

  const saveRoots = async nextPaths => {
    if (state.savingRoots) return;
    hideConfirm();
    state.savingRoots = true;
    addBtn.disabled = true;
    syncMeasureBtn();
    try {
      const updated = await rpcCall('engine.set_library_roots', { roots: nextPaths });
      if (state.disposed) return;
      state.roots = Array.isArray(updated) ? updated : state.roots;
      renderRoots();
      renderModels();
      S.hooks?.refreshMenu?.();
      window.dispatchEvent(new CustomEvent('bistro:library-changed', { detail: { roots: state.roots } }));
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    } finally {
      state.savingRoots = false;
      addBtn.disabled = false;
      syncMeasureBtn();
    }
  };

  const confirmRemoveRoot = rootObj => {
    confirmBar.textContent = '';
    const shortName = shortFolderName(rootObj.root);
    const yesBtn = h('button', {
      type: 'button',
      class: 'b sm stop',
      onclick: async () => {
        const next = state.roots.map(r => r.root).filter(p => p !== rootObj.root);
        await saveRoots(next);
      },
    }, 'Remove');
    const noBtn = h('button', {
      type: 'button',
      class: 'b sm quiet',
      onclick: hideConfirm,
    }, 'Cancel');
    confirmBar.append(
      glyph('remove', 'hx-lib-orn'),
      h('span', { class: 'hx-lib-confirm-t' }, `Remove "${shortName}" from library roots? Files on disk stay untouched.`),
      yesBtn,
      noBtn,
    );
    confirmBar.hidden = false;
    yesBtn.focus();
  };

  const reorderRoot = async (fromIdx, toIdx) => {
    if (fromIdx === toIdx || fromIdx < 0 || toIdx < 0 || fromIdx >= state.roots.length || toIdx >= state.roots.length) return;
    const paths = state.roots.map(r => r.root);
    const [moved] = paths.splice(fromIdx, 1);
    paths.splice(toIdx, 0, moved);
    await saveRoots(paths);
  };

  const renderRoots = () => {
    rootsList.textContent = '';
    if (!state.roots.length) {
      rootsList.append(h('div', { class: 'hx-lib-empty' }, 'No library folders configured.'));
      return;
    }

    state.roots.forEach((r, idx) => {
      const free = Math.max(0, Number(r.free_bytes || 0));
      const keep = Math.max(0, Number(r.keep_free_bytes || 0));
      const belowReserve = keep > 0 && free <= keep;
      const denom = Math.max(free, keep, 1);
      const rawResPct = keep > 0 ? Math.min(100, (keep / denom) * 100) : 0;
      const resPct = keep > 0 ? Math.max(4, rawResPct) : 0;
      const usablePct = belowReserve ? 0 : Math.max(0, 100 - resPct);

      const speedLabel = formatReadSpeed(r.read_bytes_per_s);
      const gaugeText = belowReserve
        ? `${formatBytesDec(free)} free · below ${formatBytesDec(keep)} reserve`
        : `${formatBytesDec(free)} free · keeps ${formatBytesDec(keep)} free`;

      const tipLines = [
        `Path: \`${r.root}\``,
        `Free space: **${formatBytesDec(free)}** · Reserve kept free: **${formatBytesDec(keep)}**`,
        speedLabel ? `Throughput: **${speedLabel}**${r.measurement_basis ? ` (${r.measurement_basis})` : ''}` : 'Throughput: not measured yet. Click **Measure** to test sequential read speed.',
      ];

      const upBtn = h('button', {
        type: 'button',
        class: 'hx-lib-arr',
        disabled: idx === 0 || state.savingRoots,
        'aria-label': `Move ${shortFolderName(r.root)} up`,
        onclick: () => reorderRoot(idx, idx - 1),
      }, '↑');
      const dnBtn = h('button', {
        type: 'button',
        class: 'hx-lib-arr',
        disabled: idx === state.roots.length - 1 || state.savingRoots,
        'aria-label': `Move ${shortFolderName(r.root)} down`,
        onclick: () => reorderRoot(idx, idx + 1),
      }, '↓');

      const rmBtn = h('button', {
        type: 'button',
        class: 'b sm quiet',
        disabled: state.roots.length <= 1 || state.savingRoots,
        onclick: () => confirmRemoveRoot(r),
      }, 'Remove');

      const row = h('div', {
        class: 'hx-lib-root',
        draggable: state.roots.length > 1 ? 'true' : 'false',
        'data-root': r.root,
        'data-tiph': shortFolderName(r.root),
        'data-tipmd': tipLines.join('\n\n'),
      },
        h('div', { class: 'hx-lib-order' },
          h('span', { class: 'hx-lib-drag', 'aria-hidden': 'true' }, '⋮⋮'),
          upBtn,
          dnBtn,
        ),
        h('div', { class: 'hx-lib-path-col' },
          h('div', { class: 'hx-lib-path', title: r.root }, r.root),
          r.volume && r.volume !== '/' ? h('div', { class: 'hx-lib-vol' }, r.volume) : null,
        ),
        h('div', { class: 'hx-lib-gauge-col' },
          h('div', {
            class: 'hx-lib-gauge',
            'data-state': belowReserve ? 'low' : 'ok',
            role: 'meter',
            'aria-label': `Free space on ${shortFolderName(r.root)}`,
            'aria-valuemin': '0',
            'aria-valuemax': String(Math.round(denom)),
            'aria-valuenow': String(Math.round(free)),
          },
            keep > 0 ? h('div', { class: 'hx-lib-g-res', style: { width: `${resPct.toFixed(1)}%` } }) : null,
            usablePct > 0 ? h('div', { class: 'hx-lib-g-free', style: { width: `${usablePct.toFixed(1)}%` } }) : null,
          ),
          h('div', { class: 'hx-lib-gauge-txt' + (belowReserve ? ' low' : '') }, gaugeText),
        ),
        h('div', { class: 'hx-lib-speed' + (speedLabel ? '' : ' unmeasured') }, speedLabel || 'not measured'),
        h('div', { class: 'hx-lib-root-acts' }, rmBtn),
      );

      if (state.roots.length > 1) {
        row.addEventListener('dragstart', e => {
          state.dragIndex = idx;
          row.classList.add('dragging');
          if (e.dataTransfer) {
            e.dataTransfer.effectAllowed = 'move';
            e.dataTransfer.setData('text/plain', String(idx));
          }
        });
        row.addEventListener('dragover', e => {
          if (state.dragIndex < 0 || state.dragIndex === idx) return;
          e.preventDefault();
          row.classList.add('drag-over');
        });
        row.addEventListener('dragleave', () => row.classList.remove('drag-over'));
        row.addEventListener('drop', e => {
          e.preventDefault();
          row.classList.remove('drag-over');
          const from = state.dragIndex;
          state.dragIndex = -1;
          if (from >= 0 && from !== idx) reorderRoot(from, idx);
        });
        row.addEventListener('dragend', () => {
          state.dragIndex = -1;
          row.classList.remove('dragging', 'drag-over');
        });
      }

      rootsList.append(row);
    });
  };

  // ── Move checkpoint stream ──────────────────────────────────────────────────────────────────────────────
  const startMove = async (item, destRoot) => {
    if (state.activeMove) return;
    if (isCheckpointLoaded(item, state.status)) {
      toast({ kind: 'err', text: 'Unload this model before moving it.' });
      return;
    }

    const ctrl = new AbortController();
    const moveState = {
      path: item.path,
      destRoot,
      stage: 'copy',
      completed: 0,
      total: Number(item.size_bytes || item.size_on_disk || 0),
      file: '',
      ctrl,
    };
    state.activeMove = moveState;
    state.moveNote.delete(item.path);
    renderModels();

    const updateProgressDom = () => {
      const prog = modelsList.querySelector(`.hx-lib-model[data-path="${CSS.escape(item.path)}"] .hx-lib-prog`);
      if (!prog) return;
      const pct = moveState.total > 0 ? Math.min(100, Math.round((moveState.completed / moveState.total) * 100)) : 0;
      prog.className = 'hx-lib-prog ' + (moveState.stage === 'verify' ? 'is-verify' : 'is-copy');
      const fill = prog.querySelector('.hx-lib-pfill');
      if (fill) fill.style.width = `${pct}%`;
      const txt = prog.querySelector('.hx-lib-ptxt');
      if (txt) {
        txt.textContent = '';
        if (moveState.stage === 'verify') {
          txt.append(glyph('turn', 'orn-turn hx-lib-orn'), document.createTextNode(`Verifying ${moveState.file || 'checkpoint'}…`));
        } else {
          const fname = moveState.file ? `${moveState.file} · ` : '';
          const bytesTxt = moveState.total > 0
            ? `${formatBytesDec(moveState.completed)} / ${formatBytesDec(moveState.total)} · ${pct}%`
            : formatBytesDec(moveState.completed);
          txt.textContent = `Copying ${fname}${bytesTxt}`;
        }
      }
    };

    try {
      const res = await rpcCall('engine.move_model', { path: item.path, root: destRoot }, {
        signal: ctrl.signal,
        onData: ev => {
          if (!ev || typeof ev !== 'object' || state.disposed) return;
          if (ev.stage) moveState.stage = ev.stage;
          if (ev.completed != null) moveState.completed = Number(ev.completed);
          if (ev.total != null) moveState.total = Number(ev.total);
          if (ev.file) moveState.file = String(ev.file);
          updateProgressDom();
        },
      });
      if (state.disposed) return;
      if (res && res.moved === true) {
        const destPath = res.path || item.path;
        const msg = res.warning
          ? `Moved to ${shortFolderName(destRoot)} (${res.warning})`
          : `Moved to ${res.root || destRoot}`;
        state.moveNote.set(destPath, { kind: 'done', text: msg, pct: 100 });
        toast({ kind: 'ok', text: `Moved ${item.id} to ${shortFolderName(destRoot)}` });
        S.hooks?.refreshMenu?.();
        window.dispatchEvent(new CustomEvent('bistro:library-changed', { detail: res }));
      } else if (res && res.cancelled) {
        state.moveNote.set(item.path, { kind: 'cancelled', text: 'Move cancelled — source is untouched.', pct: 0 });
      } else {
        state.moveNote.set(item.path, { kind: 'cancelled', text: 'Model was not moved — source is untouched.', pct: 0 });
      }
    } catch (err) {
      if (state.disposed) return;
      if (ctrl.signal.aborted || err?.name === 'AbortError') {
        state.moveNote.set(item.path, { kind: 'cancelled', text: 'Move cancelled — source is untouched.', pct: 0 });
      } else {
        const msg = String(err?.message || err);
        state.moveNote.set(item.path, { kind: 'error', text: `${msg} (source is untouched)`, pct: 0 });
        toast({ kind: 'err', text: msg });
      }
    } finally {
      if (state.activeMove === moveState) state.activeMove = null;
      if (!state.disposed) await refreshAll();
    }
  };

  const renderModels = () => {
    modelsList.textContent = '';
    const movable = state.items.filter(it => isMovableCheckpoint(it, state.roots));
    if (!movable.length) {
      modelsList.append(h('div', { class: 'hx-lib-empty' }, state.itemsRead ? 'No managed checkpoints found inside these library roots.' : 'Reading the library…'));
      return;
    }

    for (const item of movable) {
      const curRoot = rootOfCheckpoint(item, state.roots);
      const otherRoots = state.roots.filter(r => normalizePath(r.root) !== normalizePath(curRoot));
      const loaded = isCheckpointLoaded(item, state.status);
      const movingThis = state.activeMove && state.activeMove.path === item.path;
      const note = !movingThis ? state.moveNote.get(item.path) : null;

      const quantTxt = item.quantization?.scheme
        ? `${item.quantization.scheme}${item.quantization.bits != null ? ` ${item.quantization.bits}-bit` : ''}`
        : (item.format && item.format !== 'unknown' ? item.format : '');
      const metaParts = [
        formatBytesDec(item.size_bytes ?? item.size_on_disk),
        quantTxt,
        curRoot || item.path,
      ].filter(Boolean);

      const acts = h('div', { class: 'hx-lib-model-acts' });
      if (loaded) {
        acts.append(
          h('span', { class: 'hx-lib-loaded-note' }, 'Loaded — unload to move'),
          h('button', {
            type: 'button',
            class: 'b sm',
            disabled: state.unloading,
            onclick: async () => {
              state.unloading = true;
              renderModels();
              try {
                const st = await rpcCall('engine.unload', {});
                if (!state.disposed) {
                  state.status = st || { loaded: false };
                  toast({ kind: 'ok', text: 'Model unloaded' });
                }
              } catch (err) {
                toast({ kind: 'err', text: String(err?.message || err) });
              } finally {
                state.unloading = false;
                if (!state.disposed) await refreshAll();
              }
            },
          }, state.unloading ? 'Unloading…' : 'Unload'),
        );
      } else if (movingThis) {
        acts.append(h('button', {
          type: 'button',
          class: 'b sm stop',
          onclick: () => state.activeMove?.ctrl.abort(),
        }, 'Stop'));
      } else if (!otherRoots.length) {
        acts.append(h('span', { class: 'hx-lib-muted' }, 'Add another root to move'));
      } else {
        const moveBtn = h('button', {
          type: 'button',
          class: 'b sm',
          disabled: !!state.activeMove,
          'aria-haspopup': 'menu',
          onclick: e => {
            e.stopPropagation();
            openDestinationMenu(moveBtn, otherRoots, destRoot => startMove(item, destRoot));
          },
        }, 'Move to…');
        acts.append(moveBtn);
      }

      let progEl = null;
      if (movingThis) {
        const m = state.activeMove;
        const pct = m.total > 0 ? Math.min(100, Math.round((m.completed / m.total) * 100)) : 0;
        const pTxt = h('div', { class: 'hx-lib-ptxt' });
        if (m.stage === 'verify') {
          pTxt.append(glyph('turn', 'orn-turn hx-lib-orn'), document.createTextNode(`Verifying ${m.file || 'checkpoint'}…`));
        } else {
          const fname = m.file ? `${m.file} · ` : '';
          pTxt.textContent = `Copying ${fname}${formatBytesDec(m.completed)} / ${formatBytesDec(m.total)} · ${pct}%`;
        }
        progEl = h('div', { class: 'hx-lib-prog ' + (m.stage === 'verify' ? 'is-verify' : 'is-copy') },
          h('div', { class: 'hx-lib-pbar' }, h('div', { class: 'hx-lib-pfill', style: { width: `${pct}%` } })),
          pTxt,
        );
      } else if (note) {
        progEl = h('div', { class: `hx-lib-prog is-${note.kind}` },
          note.kind === 'done'
            ? h('div', { class: 'hx-lib-pbar' }, h('div', { class: 'hx-lib-pfill', style: { width: '100%' } }))
            : null,
          h('div', { class: 'hx-lib-ptxt' }, note.text),
        );
      }

      modelsList.append(h('div', { class: 'hx-lib-model', 'data-path': item.path },
        h('div', { class: 'hx-lib-model-top' },
          h('div', { class: 'hx-lib-model-info' },
            h('div', { class: 'hx-lib-model-name', title: item.path }, item.id || shortFolderName(item.path)),
            h('div', { class: 'hx-lib-model-meta', title: item.path }, metaParts.join(' · ')),
          ),
          acts,
        ),
        progEl,
      ));
    }
  };

  // ── Actions ─────────────────────────────────────────────────────────────────────────────────────────────
  addBtn.onclick = async () => {
    if (state.savingRoots) return;
    try {
      const picked = await pickFolder();
      const folder = Array.isArray(picked) ? picked[0] : picked;
      if (!folder) return;
      const existing = state.roots.map(r => r.root);
      if (existing.some(p => normalizePath(p) === normalizePath(folder))) {
        toast({ text: 'That folder is already a library root.' });
        return;
      }
      await saveRoots([...existing, folder]);
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  };

  measureBtn.onclick = async () => {
    if (state.measuring) return;
    state.measuring = true;
    syncMeasureBtn();
    try {
      const rows = await rpcCall('engine.storage_roots', { measure: true });
      if (state.disposed) return;
      state.roots = Array.isArray(rows) ? rows : state.roots;
      renderRoots();
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    } finally {
      state.measuring = false;
      syncMeasureBtn();
    }
  };

  // ── Data refresh & engine status sync ───────────────────────────────────────────────────────────────────
  // each answer draws its part as it lands: the roots must not wait on a slow library inventory
  const refreshAll = async () => {
    const roots = rpcCall('engine.storage_roots', { measure: false }).then(rows => {
      if (state.disposed) return;
      if (Array.isArray(rows)) state.roots = rows;
      renderRoots(); renderModels();
    }, err => { if (!state.disposed) toast({ kind: 'err', text: String(err?.message || err) }); });
    const inventory = Promise.all([apiCall('/api/library').catch(() => null), rpcCall('engine.status', {}).catch(() => null)]).then(([invRes, statusRes]) => {
      if (state.disposed) return;
      if (Array.isArray(invRes?.items)) state.items = invRes.items;
      state.itemsRead = true;
      if (statusRes && typeof statusRes === 'object') state.status = statusRes;
      renderModels();
    });
    await Promise.all([roots, inventory]);
  };

  let stopEngineEffect = null;
  if (watchTopics) {
    stopEngineEffect = effect(() => {
      const eng = topic('engine').value;
      if (eng && typeof eng === 'object' && 'loaded' in eng) {
        state.status = eng;
        if (!state.disposed) renderModels();
      }
    });
  }

  const dispose = () => {
    state.disposed = true;
    closeLibMenu();
    if (state.activeMove) {
      try { state.activeMove.ctrl.abort(); } catch { /* noop */ }
      state.activeMove = null;
    }
    stopEngineEffect?.();
    el.remove();
  };

  if (isScope) optsOrScope.add(dispose);
  refreshAll();

  return { refresh: refreshAll, dispose, el };
}
