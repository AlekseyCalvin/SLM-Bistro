// BISTRO Talk List rail block (2026-11-19 redesign · H7):
// - mountTalkList(host, { onOpen, onNew, onApplySettings, onChange, course, setCourse, module, currentId, rpcCall })
//   -> { dispose(), select(id), refresh(), setCourse(id), el }
//
// Sits in BISTRO's left column under the rail sections (or inside the lens slot when the rail folds to glyphs).
// One-line head (`TALKS · [Course ▾] · [search] · [+]`), grouped Pinned · Today · Yesterday · This week · Earlier,
// one-line rows (1rem IBM Plex Mono title + .9rem right-edge time), gold mark on the current talk, no row boxes,
// `⋯` on hover and matching right-click menu (Rename inline · Pin · Fork · Use these settings · Export · Delete + Undo),
// keyboard navigation (ArrowUp/ArrowDown, Enter, F2, /), and dock hover notes via `data-tiph` / `data-tipmd`.

import { h, debounce } from './core.js';
import { rpc } from './rpc.js';
import { downloadText } from './artifacts.js';
import { glyph } from './instruments.js';
import { toast } from './ui.js';

const SEARCH_SVG = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="8.8" cy="8.8" r="5.6"/><path d="M13.1 13.1 17.2 17.2"/></svg>';
const PLUS_SVG = '<svg viewBox="0 0 20 20" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M10 3.8v12.4M3.8 10h12.4"/></svg>';

export function ensureHarnessCss() {
  if (document.getElementById('hx-harness-css')) return;
  const link = document.createElement('link');
  link.id = 'hx-harness-css';
  link.rel = 'stylesheet';
  link.href = '/web/harness.css';
  document.head.append(link);
}

// ── Time grouping & compact right-edge labels (t3code / Oh-My-Pi pattern) ────────────────────────────────────
export function groupSessions(items, nowSec = Date.now() / 1000) {
  const now = new Date(nowSec * 1000);
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const startOfYesterday = startOfToday - 86400;
  const startOfWeek = startOfToday - 6 * 86400;

  const groups = { Pinned: [], Today: [], Yesterday: [], 'This week': [], Earlier: [] };
  for (const it of (items || [])) {
    if (it.pinned) { groups.Pinned.push(it); continue; }
    const ts = Number(it.updated || it.created || 0);
    if (ts >= startOfToday) groups.Today.push(it);
    else if (ts >= startOfYesterday) groups.Yesterday.push(it);
    else if (ts >= startOfWeek) groups['This week'].push(it);
    else groups.Earlier.push(it);
  }
  return Object.entries(groups).filter(([, list]) => list.length > 0);
}

export function formatCompactTime(ts, nowSec = Date.now() / 1000) {
  if (!ts) return '';
  const sec = typeof ts === 'number' ? ts : Date.parse(ts) / 1000;
  if (!Number.isFinite(sec)) return '';
  const diff = Math.max(0, nowSec - sec);
  if (diff < 60) return 'now';
  if (diff < 3600) return `${Math.floor(diff / 60)}m`;
  const d = new Date(sec * 1000);
  const now = new Date(nowSec * 1000);
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  if (sec >= startOfToday) {
    return `${Math.floor(diff / 3600)}h`;
  }
  if (sec >= startOfToday - 86400) return '1d';
  if (sec >= startOfToday - 6 * 86400) {
    return d.toLocaleDateString([], { weekday: 'short' });
  }
  return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
}

export function formatDetailedTime(ts) {
  if (!ts) return '';
  const d = typeof ts === 'number' ? new Date(ts * 1000) : new Date(ts);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

const STATUS_LABELS = {
  done: 'Done',
  interrupted: 'Interrupted',
  error: 'Error',
  pending: 'Pending',
};

export function formatTalkDockMd(s, { courseName = '', parentTitle = '' } = {}) {
  const parts = [];
  if (s.model) parts.push(`**${s.model}**`);
  if (s.status && STATUS_LABELS[s.status]) parts.push(STATUS_LABELS[s.status]);
  const turns = Number(s.turns || 0);
  parts.push(turns === 1 ? '1 turn' : `${turns} turns`);
  const when = formatDetailedTime(s.updated || s.created);
  if (when) parts.push(when);
  if (courseName) parts.push(`Course: ${courseName}`);

  const lines = [parts.join(' · ')];
  if (s.settings_summary) {
    lines.push(`Settings: ${s.settings_summary}`);
  }
  if (s.parent_session) {
    lines.push(parentTitle ? `Forked from ${parentTitle}` : 'Forked conversation');
  }
  if (s.snippet) {
    lines.push(`Match: ${String(s.snippet).replace(/\s+/g, ' ').trim()}`);
  }
  return lines.join('\n\n');
}

export async function exportAndDownload(rpcCall, id, fmt) {
  try {
    const res = await rpcCall('harness.sessions.export', { id, fmt });
    if (res?.content != null) {
      downloadText(res.filename || `talk.${fmt}`, res.content, res.mime || 'text/plain;charset=utf-8');
      toast({ kind: 'ok', text: `Downloaded ${res.filename}` });
    } else if (res?.path) {
      window.open('/api/file?path=' + encodeURIComponent(res.path), '_blank');
      toast({ kind: 'ok', text: `Exported ${res.filename}` });
    }
  } catch (err) {
    toast({ kind: 'err', text: String(err?.message || err) });
  }
}

// ── Floating viewport-clamped context menu ───────────────────────────────────────────────────────────────────
let activeFloatingMenu = null;
function closeFloatingMenu() {
  if (activeFloatingMenu) {
    const fn = activeFloatingMenu;
    activeFloatingMenu = null;
    fn();
  }
}

function openFloatingMenu(anchorOrPoint, items, { onClose } = {}) {
  closeFloatingMenu();
  const layer = document.getElementById('layer') || document.body;
  const box = h('div', { class: 'nx-menu2 hx-tl-menu', role: 'menu' });

  const cleanup = () => {
    box.remove();
    document.removeEventListener('mousedown', onDocDown, true);
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('blur', cleanup);
    if (activeFloatingMenu === cleanup) activeFloatingMenu = null;
    onClose?.();
  };
  activeFloatingMenu = cleanup;

  const onDocDown = e => { if (!box.contains(e.target)) cleanup(); };
  const onKey = e => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); cleanup(); }
  };

  for (const it of items) {
    if (!it) continue;
    if (it === '-') { box.append(h('hr')); continue; }
    if (it.head) { box.append(h('div', { class: 'mh' }, it.head)); continue; }
    const b = h('button', {
      type: 'button',
      role: 'menuitem',
      class: [it.danger ? 'hx-menu-danger' : '', it.active ? 'hx-menu-active' : ''].filter(Boolean).join(' '),
      onclick: e => { e.stopPropagation(); cleanup(); it.run?.(); },
    },
      h('span', { class: 'hx-menu-lbl' },
        it.orn ? glyph(it.orn, 'hx-menu-orn') : null,
        it.label,
      ),
      it.meta ? h('span', { class: 'k' }, it.meta) : null,
    );
    box.append(b);
  }

  layer.append(box);
  const pad = 8;
  const br = box.getBoundingClientRect();
  let x, y;
  if (anchorOrPoint && typeof anchorOrPoint.getBoundingClientRect === 'function') {
    const ar = anchorOrPoint.getBoundingClientRect();
    x = ar.left;
    if (x + br.width > window.innerWidth - pad) x = ar.right - br.width;
    y = ar.bottom + 4;
    if (y + br.height > window.innerHeight - pad) y = ar.top - br.height - 4;
  } else {
    x = Number(anchorOrPoint?.x || 0);
    y = Number(anchorOrPoint?.y || 0);
  }
  x = Math.max(pad, Math.min(x, window.innerWidth - br.width - pad));
  y = Math.max(pad, Math.min(y, window.innerHeight - br.height - pad));
  box.style.left = Math.round(x) + 'px';
  box.style.top = Math.round(y) + 'px';

  setTimeout(() => {
    document.addEventListener('mousedown', onDocDown, true);
    document.addEventListener('keydown', onKey, true);
    window.addEventListener('blur', cleanup);
  }, 0);
  return cleanup;
}

// ── mountTalkList ────────────────────────────────────────────────────────────────────────────────────────────
export function mountTalkList(host, opts = {}) {
  ensureHarnessCss();
  const {
    module = 'bistro',
    onOpen,
    onNew,
    onApplySettings,
    onChange,
    setCourse: onSetCourseExternal,
    rpcCall = rpc,
  } = opts;

  const state = {
    currentId: opts.currentId || '',
    course: opts.course ?? '',
    courses: [],
    openCount: 0,
    totalCount: 0,
    query: '',
    searching: false,
    rows: [],
    undo: null,       // { id, title, timer }
    disposed: false,
    loadingSeq: 0,
  };

  // Root shell (self-scrolling flex column, never scrolls the page)
  const el = h('section', { class: 'hx-tl', 'aria-label': 'Saved talks' });

  // One-line head: TALKS · [Course ▾] · [search] · [+]  (switches in-place to search input)
  const headEl = h('div', { class: 'hx-tl-head' });
  const wordEl = h('span', { class: 'hx-tl-word' }, 'TALKS');
  const courseLbl = h('span', { class: 'hx-tl-course-t' }, 'All');
  const courseBtn = h('button', {
    type: 'button',
    class: 'hx-tl-course',
    'aria-haspopup': 'menu',
    'aria-expanded': 'false',
    'data-tiph': 'Course',
    'data-tipmd': 'Scope talks and tool working folder to a Course project, or view all talks.',
  }, courseLbl, h('span', { class: 'hx-tl-caret', 'aria-hidden': 'true' }, '▾'));

  const findBtn = h('button', {
    type: 'button',
    class: 'hx-tl-icon hx-tl-find-btn',
    html: SEARCH_SVG,
    'aria-label': 'Search talks',
    'data-tiph': 'Search talks',
    'data-tipmd': 'Filter talks by title or full message text (`/`).',
  });
  const newBtn = h('button', {
    type: 'button',
    class: 'hx-tl-icon hx-tl-new-btn',
    html: PLUS_SVG,
    'aria-label': 'New talk',
    'data-tiph': 'New talk',
    'data-tipmd': 'Start a fresh conversation in the current Course.',
    onclick: () => {
      state.currentId = '';
      syncSelectionDom();
      onNew?.();
    },
  });

  const searchIn = h('input', {
    class: 'hx-tl-search',
    type: 'search',
    placeholder: 'Search talks…',
    'aria-label': 'Search talks',
    autocomplete: 'off',
    spellcheck: 'false',
  });
  const searchCloseBtn = h('button', {
    type: 'button',
    class: 'hx-tl-icon hx-tl-search-x',
    'aria-label': 'Close search',
  }, '×');

  const headNormal = h('div', { class: 'hx-tl-head-normal' }, wordEl, courseBtn, h('span', { class: 'hx-tl-head-sp' }), findBtn, newBtn);
  const headSearch = h('div', { class: 'hx-tl-head-search', hidden: true }, searchIn, searchCloseBtn);
  headEl.append(headNormal, headSearch);

  // Scrollable list container
  const scrollEl = h('div', {
    class: 'hx-tl-scroll',
    role: 'listbox',
    'aria-label': 'Conversations',
  });

  // Inline footer undo bar (t3code SidebarThreadUndoNotice pattern — zero jump)
  const undoEl = h('div', { class: 'hx-tl-undo', hidden: true, role: 'status', 'aria-live': 'polite' });

  el.append(headEl, scrollEl, undoEl);
  host.replaceChildren(el);

  // ── Course chooser helpers ────────────────────────────────────────────────────────────────────────────────
  const activeCourseObj = () => state.courses.find(c => c.id === state.course) || null;

  const syncCourseButton = () => {
    const c = activeCourseObj();
    if (!state.course) {
      courseLbl.textContent = 'All';
      courseBtn.dataset.tiph = 'Course · All talks';
      courseBtn.dataset.tipmd = 'Showing conversations across all Courses and the Open table. New talks go to the Open table.';
    } else if (state.course === '_open') {
      courseLbl.textContent = 'Open';
      courseBtn.dataset.tiph = 'Course · Open table';
      courseBtn.dataset.tipmd = 'Showing conversations outside any Course project.';
    } else {
      const name = c?.title || state.course;
      courseLbl.textContent = name;
      courseBtn.dataset.tiph = `Course · ${name}`;
      courseBtn.dataset.tipmd = c?.folder
        ? `Project folder: \`${c.folder}\`\n\nScoped talks and workspace tools run in this Course.`
        : `Showing talks scoped to **${name}**.`;
    }
    courseBtn.classList.toggle('scoped', !!state.course);
  };

  const chooseCourse = async (nextId, { notifyExternal = true } = {}) => {
    const val = nextId == null ? '' : String(nextId);
    state.course = val;
    syncCourseButton();
    if (notifyExternal) {
      try {
        await rpcCall('harness.courses.select', { id: val === '_open' ? '' : val });
      } catch { /* host optional */ }
      onSetCourseExternal?.(val);
      const c = activeCourseObj();
      window.dispatchEvent(new CustomEvent('bistro:course', {
        detail: { id: val, title: c?.title || '', folder: c?.folder || '' },
      }));
    }
    await load();
  };

  const promptCreateCourse = () => {
    headEl.classList.add('searching');
    headNormal.hidden = true;
    headSearch.hidden = false;
    const prevPh = searchIn.placeholder;
    const prevVal = searchIn.value;
    searchIn.placeholder = 'New course name… (Enter)';
    searchIn.value = '';
    searchIn.focus();

    let done = false;
    const finish = async save => {
      if (done) return;
      done = true;
      searchIn.removeEventListener('keydown', onK);
      searchIn.removeEventListener('blur', onB);
      const name = searchIn.value.trim();
      searchIn.placeholder = prevPh;
      searchIn.value = prevVal;
      headEl.classList.remove('searching');
      headNormal.hidden = false;
      headSearch.hidden = true;
      if (save && name) {
        try {
          const created = await rpcCall('harness.courses.create', { title: name });
          await loadCourses();
          if (created?.id) await chooseCourse(created.id);
          toast({ kind: 'ok', text: `Created course "${created?.title || name}"` });
        } catch (err) {
          toast({ kind: 'err', text: String(err?.message || err) });
        }
      }
    };
    const onK = e => {
      if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); finish(true); }
      else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
    };
    const onB = () => finish(false);
    searchIn.addEventListener('keydown', onK);
    searchIn.addEventListener('blur', onB);
  };

  courseBtn.onclick = async e => {
    e.stopPropagation();
    await loadCourses();
    courseBtn.setAttribute('aria-expanded', 'true');
    const items = [
      {
        label: 'All talks',
        meta: state.totalCount ? String(state.totalCount) : '',
        active: !state.course,
        run: () => chooseCourse(''),
      },
      {
        label: 'Open table',
        meta: state.openCount ? String(state.openCount) : '',
        active: state.course === '_open',
        run: () => chooseCourse('_open'),
      },
    ];
    if (state.courses.length) {
      items.push('-', { head: 'Courses' });
      for (const c of state.courses) {
        items.push({
          label: c.title,
          meta: c.count ? String(c.count) : '',
          active: state.course === c.id,
          run: () => chooseCourse(c.id),
        });
      }
    }
    items.push('-', { label: 'New course…', run: () => promptCreateCourse() });
    openFloatingMenu(courseBtn, items, { onClose: () => courseBtn.setAttribute('aria-expanded', 'false') });
  };

  // ── Head search toggle ───────────────────────────────────────────────────────────────────────────────────
  const setSearchOpen = (open, { clear = false } = {}) => {
    state.searching = !!open;
    headEl.classList.toggle('searching', state.searching);
    headNormal.hidden = state.searching;
    headSearch.hidden = !state.searching;
    if (state.searching) {
      searchIn.focus();
      searchIn.select();
    } else if (clear && state.query) {
      state.query = '';
      searchIn.value = '';
      load();
    }
  };

  findBtn.onclick = () => setSearchOpen(true);
  searchCloseBtn.onclick = () => setSearchOpen(false, { clear: true });
  searchIn.addEventListener('input', debounce(() => {
    if (!state.searching) return;
    state.query = searchIn.value.trim();
    load();
  }, 130));
  searchIn.addEventListener('keydown', e => {
    if (!state.searching) return;
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      setSearchOpen(false, { clear: true });
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      scrollEl.querySelector('.hx-tl-row')?.focus();
    } else if (e.key === 'Enter') {
      const first = scrollEl.querySelector('.hx-tl-row');
      if (first?.dataset.id) {
        e.preventDefault();
        openRow(first.dataset.id);
      }
    }
  });

  // ── Inline 5-second Undo & Delete confirmation footer (t3code pattern — zero jump) ───────────────────────
  const clearUndo = () => {
    if (state.undo?.timer) clearTimeout(state.undo.timer);
    state.undo = null;
    undoEl.hidden = true;
    undoEl.textContent = '';
  };

  const showReversibleUndo = (summaryText, onUndo, durationMs = 5000) => {
    clearUndo();
    const undoBtn = h('button', {
      type: 'button',
      class: 'hx-tl-undo-btn',
      onclick: async () => {
        clearUndo();
        try {
          await onUndo?.();
          await load();
        } catch (err) {
          toast({ kind: 'err', text: String(err?.message || err) });
        }
      },
    }, 'Undo');
    const xBtn = h('button', {
      type: 'button',
      class: 'hx-tl-undo-x',
      'aria-label': 'Dismiss',
      onclick: clearUndo,
    }, '×');
    undoEl.textContent = '';
    undoEl.append(h('span', { class: 'hx-tl-undo-t' }, summaryText), undoBtn, xBtn);
    undoEl.hidden = false;
    state.undo = { timer: setTimeout(clearUndo, durationMs) };
  };

  const confirmDeleteRow = s => {
    clearUndo();
    const title = s.title || 'Untitled talk';
    const shortTitle = title.length > 18 ? title.slice(0, 18) + '…' : title;
    const yesBtn = h('button', {
      type: 'button',
      class: 'hx-tl-undo-btn danger',
      onclick: async () => {
        clearUndo();
        try {
          await rpcCall('harness.sessions.delete', { id: s.id });
          onChange?.({ action: 'delete', id: s.id });
          if (s.id === state.currentId) {
            state.currentId = '';
            onNew?.();
          }
          showReversibleUndo(`Trashed "${shortTitle}"`, async () => {
            await rpcCall('harness.sessions.restore', { id: s.id });
            toast({ kind: 'ok', text: `Restored "${title}"` });
            onChange?.({ action: 'restore', id: s.id });
          }, 5000);
          await load();
        } catch (err) {
          toast({ kind: 'err', text: String(err?.message || err) });
        }
      },
    }, 'Delete');
    const noBtn = h('button', {
      type: 'button',
      class: 'hx-tl-undo-x',
      onclick: clearUndo,
    }, 'Cancel');
    undoEl.textContent = '';
    undoEl.append(
      glyph('remove', 'hx-tl-del-orn'),
      h('span', { class: 'hx-tl-undo-t' }, `Delete "${shortTitle}"?`),
      yesBtn,
      noBtn,
    );
    undoEl.hidden = false;
    yesBtn.focus();
  };

  const promptNamedFork = s => {
    headEl.classList.add('searching');
    headNormal.hidden = true;
    headSearch.hidden = false;
    const prevPh = searchIn.placeholder;
    const prevVal = searchIn.value;
    const defaultName = `${s.title || 'Untitled talk'} (fork)`;
    searchIn.placeholder = 'Name the fork… (Enter)';
    searchIn.value = defaultName;
    searchIn.focus();
    searchIn.select();

    let done = false;
    const finish = async save => {
      if (done) return;
      done = true;
      searchIn.removeEventListener('keydown', onK);
      searchIn.removeEventListener('blur', onB);
      const nextName = searchIn.value.trim() || defaultName;
      searchIn.placeholder = prevPh;
      searchIn.value = prevVal;
      headEl.classList.remove('searching');
      headNormal.hidden = false;
      headSearch.hidden = true;
      if (save) {
        try {
          const forked = await rpcCall('harness.sessions.fork', { id: s.id, title: nextName });
          toast({ kind: 'ok', text: `Forked "${forked.title || nextName}" (both branches kept)` });
          await load();
          if (forked?.id) openRow(forked.id);
        } catch (err) {
          toast({ kind: 'err', text: String(err?.message || err) });
        }
      }
    };
    const onK = e => {
      if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); finish(true); }
      else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); finish(false); }
    };
    const onB = () => finish(false);
    searchIn.addEventListener('keydown', onK);
    searchIn.addEventListener('blur', onB);
  };

  // ── Row actions: open, inline rename, pin, fork, apply settings, export, delete ──────────────────────────
  const syncSelectionDom = () => {
    scrollEl.querySelectorAll('.hx-tl-row').forEach(node => {
      const active = !!state.currentId && node.dataset.id === state.currentId;
      node.classList.toggle('active', active);
      node.setAttribute('aria-selected', String(active));
    });
  };

  const openRow = id => {
    if (!id) return;
    state.currentId = id;
    syncSelectionDom();
    onOpen?.(id);
  };

  const startInlineRename = (s, rowEl) => {
    const titleEl = rowEl.querySelector('.hx-tl-title');
    if (!titleEl || rowEl.classList.contains('renaming')) return;
    rowEl.classList.add('renaming');
    const orig = s.title || 'Untitled talk';
    const inp = h('input', {
      class: 'hx-tl-rename',
      type: 'text',
      value: orig,
      'aria-label': 'Rename talk',
    });
    let finished = false;
    const commit = async save => {
      if (finished) return;
      finished = true;
      rowEl.classList.remove('renaming');
      const next = inp.value.trim();
      if (save && next && next !== orig) {
        try {
          await rpcCall('harness.sessions.rename', { id: s.id, title: next });
          s.title = next;
          onChange?.({ action: 'rename', id: s.id, title: next });
          window.dispatchEvent(new CustomEvent('bistro:talk-renamed', { detail: { id: s.id, title: next } }));
        } catch (err) {
          toast({ kind: 'err', text: String(err?.message || err) });
        }
      }
      await load();
      const restored = scrollEl.querySelector(`.hx-tl-row[data-id="${CSS.escape(s.id)}"]`);
      restored?.focus();
    };
    inp.addEventListener('click', e => e.stopPropagation());
    inp.addEventListener('keydown', e => {
      e.stopPropagation();
      if (e.key === 'Enter') { e.preventDefault(); commit(true); }
      else if (e.key === 'Escape') { e.preventDefault(); commit(false); }
    });
    inp.addEventListener('blur', () => commit(true));
    titleEl.replaceWith(inp);
    inp.focus();
    inp.select();
  };

  const applyRowSettings = async s => {
    try {
      const data = await rpcCall('harness.sessions.read', { id: s.id });
      const snap = data?.settings || {};
      const spec = data?.model_spec || {};
      onApplySettings?.(snap, spec, data);
      window.dispatchEvent(new CustomEvent('bistro:apply-settings', {
        detail: { settings: snap, model_spec: spec, session: data },
      }));
      toast({ kind: 'ok', text: `Applied settings from "${s.title || 'talk'}"` });
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  };

  const moveRowToCourse = async (s, targetCourseId, targetLabel) => {
    const prevCourse = s.course || '';
    if (prevCourse === targetCourseId) return;
    try {
      await rpcCall('harness.sessions.move_course', { id: s.id, course: targetCourseId });
      onChange?.({ action: 'move_course', id: s.id, course: targetCourseId });
      await loadCourses();
      await load();
      showReversibleUndo(`Moved to ${targetLabel}`, async () => {
        await rpcCall('harness.sessions.move_course', { id: s.id, course: prevCourse });
        await loadCourses();
        onChange?.({ action: 'move_course', id: s.id, course: prevCourse });
      }, 5000);
    } catch (err) {
      toast({ kind: 'err', text: String(err?.message || err) });
    }
  };

  const buildRowMenuItems = (s, rowEl) => {
    const courseItems = [
      {
        label: 'Open table',
        active: !s.course,
        run: () => moveRowToCourse(s, '', 'Open table'),
      },
      ...state.courses.map(c => ({
        label: c.title,
        active: s.course === c.id,
        run: () => moveRowToCourse(s, c.id, c.title),
      })),
    ];

    return [
      { label: 'Rename', meta: 'F2', run: () => startInlineRename(s, rowEl) },
      {
        label: s.pinned ? 'Unpin' : 'Pin',
        run: async () => {
          const prevPinned = !!s.pinned;
          try {
            await rpcCall('harness.sessions.pin', { id: s.id, on: !prevPinned });
            onChange?.({ action: 'pin', id: s.id, pinned: !prevPinned });
            await load();
            showReversibleUndo(prevPinned ? 'Unpinned talk' : 'Pinned talk', async () => {
              await rpcCall('harness.sessions.pin', { id: s.id, on: prevPinned });
              onChange?.({ action: 'pin', id: s.id, pinned: prevPinned });
            }, 5000);
          } catch (err) {
            toast({ kind: 'err', text: String(err?.message || err) });
          }
        },
      },
      { label: 'Fork…', orn: 'resume', run: () => promptNamedFork(s) },
      { label: 'Use these settings', run: () => applyRowSettings(s) },
      '-',
      { head: 'Move to course' },
      ...courseItems,
      '-',
      { head: 'Export' },
      { label: 'Export Markdown (.md)', run: () => exportAndDownload(rpcCall, s.id, 'md') },
      { label: 'Export JSONL (.jsonl)', run: () => exportAndDownload(rpcCall, s.id, 'jsonl') },
      { label: 'Export HTML (.html)', run: () => exportAndDownload(rpcCall, s.id, 'html') },
      '-',
      {
        label: 'Delete…',
        danger: true,
        run: () => confirmDeleteRow(s),
      },
    ];
  };

  // ── Rendering ────────────────────────────────────────────────────────────────────────────────────────────
  const renderRows = () => {
    const activeEl = document.activeElement;
    const focusedId = activeEl?.classList?.contains('hx-tl-row') ? activeEl.dataset.id : null;

    scrollEl.textContent = '';
    const grouped = groupSessions(state.rows);
    if (!grouped.length) {
      scrollEl.append(h('div', { class: 'hx-tl-empty' },
        state.query ? 'No matching talks.' : 'No saved talks yet.'));
      return;
    }

    const titleById = new Map(state.rows.map(r => [r.id, r.title || 'Untitled talk']));
    const courseById = new Map(state.courses.map(c => [c.id, c.title]));

    for (const [label, items] of grouped) {
      scrollEl.append(h('div', { class: 'hx-tl-grp', role: 'presentation' }, label));
      let prevId = '';
      for (const s of items) {
        const isCurrent = !!state.currentId && s.id === state.currentId;
        const isFork = !!s.parent_session;
        const isDirectForkChild = isFork && prevId && s.parent_session === prevId;
        const titleText = s.title || 'Untitled talk';
        const dockMd = formatTalkDockMd(s, {
          courseName: s.course ? (courseById.get(s.course) || s.course) : '',
          parentTitle: isFork ? (titleById.get(s.parent_session) || '') : '',
        });

        const statusKey = s.status && STATUS_LABELS[s.status] ? s.status : '';
        let markEl = null;
        if (statusKey === 'done') {
          markEl = glyph('bloom', 'hx-tl-orn');
        } else if (statusKey === 'pending') {
          markEl = glyph('turn', 'orn-turn hx-tl-orn');
        } else if (statusKey === 'error') {
          markEl = h('span', { class: 'hx-tl-dot', 'data-status': 'error', 'aria-hidden': 'true' });
        }
        const titleSpan = h('span', { class: 'hx-tl-title' },
          isFork ? h('span', { class: 'hx-tl-fork-mark', 'aria-hidden': 'true' }, '⑂ ') : null,
          titleText,
        );
        const timeSpan = h('span', { class: 'hx-tl-time' }, formatCompactTime(s.updated || s.created));
        const moreBtn = h('button', {
          type: 'button',
          class: 'hx-tl-more',
          tabindex: '-1',
          'aria-label': `Actions for ${titleText}`,
          onclick: e => {
            e.stopPropagation();
            rowEl.classList.add('menu-open');
            openFloatingMenu(moreBtn, buildRowMenuItems(s, rowEl), {
              onClose: () => rowEl.classList.remove('menu-open'),
            });
          },
        }, '⋯');

        const rightSlot = h('span', { class: 'hx-tl-right' }, timeSpan, moreBtn);

        const rowEl = h('div', {
          class: [
            'hx-tl-row',
            isCurrent ? 'active' : '',
            isDirectForkChild ? 'fork-child' : '',
          ].filter(Boolean).join(' '),
          role: 'option',
          tabindex: '0',
          'aria-selected': String(isCurrent),
          'data-id': s.id,
          'data-status': statusKey,
          'data-tiph': titleText,
          'data-tipmd': dockMd,
          onclick: () => {
            if (!rowEl.classList.contains('renaming')) openRow(s.id);
          },
          oncontextmenu: e => {
            e.preventDefault();
            e.stopPropagation();
            rowEl.classList.add('menu-open');
            openFloatingMenu({ x: e.clientX, y: e.clientY }, buildRowMenuItems(s, rowEl), {
              onClose: () => rowEl.classList.remove('menu-open'),
            });
          },
        }, markEl, titleSpan, rightSlot);

        scrollEl.append(rowEl);
        prevId = s.id;
      }
    }

    if (focusedId) {
      const target = scrollEl.querySelector(`.hx-tl-row[data-id="${CSS.escape(focusedId)}"]`);
      if (target) target.focus({ preventScroll: true });
    }
  };

  // ── Keyboard navigation on the list (ArrowUp / ArrowDown / Home / End / Enter / F2 / /) ──────────────────
  const onListKeyDown = e => {
    const row = e.target.closest?.('.hx-tl-row');
    if (!row || row.classList.contains('renaming')) return;
    const all = [...scrollEl.querySelectorAll('.hx-tl-row')];
    const idx = all.indexOf(row);
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      const next = all[Math.min(all.length - 1, idx + 1)];
      if (next) { next.focus(); next.scrollIntoView({ block: 'nearest' }); }
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      const prev = all[Math.max(0, idx - 1)];
      if (prev) { prev.focus(); prev.scrollIntoView({ block: 'nearest' }); }
    } else if (e.key === 'Home') {
      e.preventDefault();
      all[0]?.focus();
    } else if (e.key === 'End') {
      e.preventDefault();
      all[all.length - 1]?.focus();
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      openRow(row.dataset.id);
    } else if (e.key === 'F2') {
      e.preventDefault();
      const s = state.rows.find(r => r.id === row.dataset.id);
      if (s) startInlineRename(s, row);
    } else if (e.key === '/') {
      e.preventDefault();
      setSearchOpen(true);
    }
  };
  scrollEl.addEventListener('keydown', onListKeyDown);

  // ── Data loaders ─────────────────────────────────────────────────────────────────────────────────────────
  const loadCourses = async () => {
    try {
      const r = await rpcCall('harness.courses.list', { module });
      if (state.disposed) return;
      state.courses = Array.isArray(r?.courses) ? r.courses : [];
      state.openCount = Number(r?.open_count || 0);
      state.totalCount = Number(r?.total_count || 0);
      syncCourseButton();
    } catch {
      syncCourseButton();
    }
  };

  const load = async () => {
    const seq = ++state.loadingSeq;
    try {
      const rows = await rpcCall('harness.sessions.list', {
        module,
        query: state.query,
        course: state.course,
      });
      if (state.disposed || seq !== state.loadingSeq) return;
      state.rows = Array.isArray(rows) ? rows : [];
      renderRows();
    } catch (err) {
      if (state.disposed || seq !== state.loadingSeq) return;
      scrollEl.textContent = '';
      scrollEl.append(h('div', { class: 'hx-tl-empty hx-tl-err' }, String(err?.message || err)));
    }
  };

  // Keep synced when the conversation stage sends a turn, opens, renames, or forks a talk.
  const onExternalTalkChanged = ev => {
    const d = ev?.detail || {};
    if (d.sessionId !== undefined) state.currentId = d.sessionId || '';
    load();
  };
  window.addEventListener('bistro:talk-changed', onExternalTalkChanged);

  syncCourseButton();
  loadCourses();
  load();

  return {
    el,
    select(id) {
      state.currentId = id || '';
      syncSelectionDom();
    },
    setCourse(id) {
      return chooseCourse(id, { notifyExternal: false });
    },
    refresh() {
      loadCourses();
      return load();
    },
    dispose() {
      state.disposed = true;
      clearUndo();
      closeFloatingMenu();
      scrollEl.removeEventListener('keydown', onListKeyDown);
      window.removeEventListener('bistro:talk-changed', onExternalTalkChanged);
    },
  };
}
