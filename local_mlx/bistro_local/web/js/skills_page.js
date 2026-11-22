// MANAGER -> Skills, one page (2026-11-19 rebuild, H6).
// Exports mountSkills(host, sc, { rpcCall }):
// - One unified list of all discovered skills (bundled, personal, installed, attached projects)
//   with name, one-line description, location, validity, and an immediate on/off switch (no Apply button).
// - Live search over name and description.
// - Selecting a skill renders its SKILL.md via md.js + lists its resources & scripts; resources open in place;
//   scripts run only while "Allow script calls" is on, through the same ctx.ask permission path tools use.
// - "New skill": plain Name, Description, and Instructions fields (no raw JSON or YAML).

import { h, debounce } from './core.js';
import { rpc } from './rpc.js';
import { md, typeset, hasMath } from './md.js';
import { enhanceCodeBlocks, copyTextExact } from './artifacts.js';
import { toast } from './ui.js';

function ensureHarnessCss() {
  if (document.getElementById('hx-harness-css')) return;
  const link = document.createElement('link');
  link.id = 'hx-harness-css';
  link.rel = 'stylesheet';
  link.href = '/web/harness.css';
  document.head.append(link);
}

function slugify(raw) {
  return String(raw || '').trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 64);
}

function fmtBytes(n) {
  const b = Number(n || 0);
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

export function mountSkills(host, sc, { rpcCall = rpc } = {}) {
  ensureHarnessCss();
  let dead = false;
  sc?.add?.(() => { dead = true; });

  const state = {
    skills: [],
    scriptsAllowed: false,
    libraryDir: '',
    query: '',
    selectedId: '',
    creating: false,
    detail: null,
    openFile: null,      // { path, content, is_script }
    scriptOut: null,     // { path, exit_code, timeout, output, allowed }
  };

  const root = h('div', { class: 'hx-sk-page' });

  // ── Top bar: search · Allow script calls · New skill · Refresh ────────────────────────────────────────────
  const searchIn = h('input', {
    class: 'in hx-sk-search',
    type: 'search',
    placeholder: 'Search skills by name or description…',
    'aria-label': 'Search skills',
  });

  const scriptsChk = h('input', {
    type: 'checkbox',
    role: 'switch',
    class: 'hx-switch',
    'aria-label': 'Allow script calls',
  });
  const scriptsToggle = h('label', {
    class: 'hx-sk-scripts-tog',
    'data-tip': 'Allow running scripts bundled inside skills (still asks for permission before each run)',
  }, scriptsChk, h('span', null, 'Allow script calls'));

  const newBtn = h('button', {
    type: 'button',
    class: 'b sm primary',
    onclick: () => {
      state.creating = true;
      state.openFile = null;
      state.scriptOut = null;
      renderDetail();
    },
  }, 'New skill');

  const refreshBtn = h('button', {
    type: 'button',
    class: 'b sm quiet',
    onclick: () => refreshList(),
  }, 'Refresh');

  const head = h('div', { class: 'hx-sk-head' }, searchIn, scriptsToggle, newBtn, refreshBtn);

  // ── Two-pane body: skill list on left, SKILL.md + files / New skill on right ─────────────────────────────
  const listPane = h('div', { class: 'hx-sk-list', role: 'list', 'aria-label': 'Installed skills' });
  const detailPane = h('div', { class: 'hx-sk-detail' });
  const body = h('div', { class: 'hx-sk-body' }, listPane, detailPane);
  root.append(head, body);
  host.replaceChildren(root);

  // Inline approval prompt inside the script runner pane (same permission path as agent tools).
  const promptScriptApproval = (container, ask) => new Promise(resolve => {
    container.textContent = '';
    const box = h('div', { class: 'hx-ask', role: 'alertdialog', 'aria-label': ask.title || 'Script permission' });
    const btns = h('div', { class: 'hx-ask-btns' });
    const done = (allow, always, label) => {
      btns.replaceWith(h('div', { class: 'hx-ask-done' }, label));
      resolve({ allow, always });
    };
    btns.append(
      h('button', { type: 'button', class: 'b sm primary', onclick: () => done(true, false, 'Allowed once') }, 'Allow once'),
      h('button', { type: 'button', class: 'b sm', onclick: () => done(true, true, 'Allowed for this session') }, 'Allow for this session'),
      h('button', { type: 'button', class: 'b sm stop', onclick: () => done(false, false, 'Denied') }, 'Deny'),
    );
    box.append(
      h('div', { class: 'hx-ask-head' },
        h('span', { class: 'hx-ask-title' }, ask.title || 'PERMISSION REQUIRED'),
        h('span', { class: 'hx-ask-sum' }, ask.summary || ''),
      ),
      ask.detail ? h('pre', { class: 'hx-ask-detail' }, ask.detail) : null,
      btns,
    );
    container.append(box);
  });

  const handleToggle = async (skill, nextOn, inputEl) => {
    if (nextOn && !skill.valid) {
      inputEl.checked = false;
      toast({ kind: 'err', text: `Invalid skill: ${skill.error}` });
      return;
    }
    inputEl.disabled = true;
    try {
      const res = await rpcCall('harness.skills.toggle', { id: skill.id, enabled: nextOn });
      if (dead) return;
      skill.enabled = !!res.enabled;
      inputEl.checked = skill.enabled;
      if (state.detail?.skill?.id === skill.id) {
        state.detail.skill.enabled = skill.enabled;
        renderDetail();
      }
      renderList();
      toast({ kind: 'ok', text: `${skill.name} ${skill.enabled ? 'enabled' : 'disabled'}` });
    } catch (err) {
      if (!dead) {
        inputEl.checked = !!skill.enabled;
        toast({ kind: 'err', text: String(err?.message || err) });
      }
    } finally {
      if (!dead) inputEl.disabled = false;
    }
  };

  scriptsChk.onchange = async () => {
    const next = scriptsChk.checked;
    scriptsChk.disabled = true;
    try {
      const res = await rpcCall('harness.skills.set_scripts', { allow: next });
      if (dead) return;
      state.scriptsAllowed = !!res.scripts_allowed;
      scriptsChk.checked = state.scriptsAllowed;
      if (state.detail) state.detail.scripts_allowed = state.scriptsAllowed;
      renderDetail();
      toast({ kind: 'ok', text: state.scriptsAllowed ? 'Script calls allowed (with approval)' : 'Script calls turned off' });
    } catch (err) {
      if (!dead) {
        scriptsChk.checked = state.scriptsAllowed;
        toast({ kind: 'err', text: String(err?.message || err) });
      }
    } finally {
      if (!dead) scriptsChk.disabled = false;
    }
  };

  const openSkill = async id => {
    state.creating = false;
    state.selectedId = id;
    state.openFile = null;
    state.scriptOut = null;
    renderList();
    detailPane.replaceChildren(h('div', { class: 'hx-sk-empty' }, 'Loading skill…'));
    try {
      const data = await rpcCall('harness.skills.read', { id });
      if (dead || state.selectedId !== id) return;
      state.detail = data;
      state.scriptsAllowed = !!data.scripts_allowed;
      scriptsChk.checked = state.scriptsAllowed;
      renderDetail();
    } catch (err) {
      if (!dead) detailPane.replaceChildren(h('div', { class: 'hx-sk-empty hx-sk-err' }, String(err?.message || err)));
    }
  };

  const renderList = () => {
    listPane.textContent = '';
    const q = state.query.toLowerCase();
    const visible = state.skills.filter(s => {
      if (!q) return true;
      return `${s.name} ${s.description} ${s.location}`.toLowerCase().includes(q);
    });
    if (!visible.length) {
      listPane.append(h('div', { class: 'hx-sk-empty' },
        state.skills.length ? 'No skills match this search.' : 'No skills found yet. Use New skill to create one.'));
      return;
    }
    for (const s of visible) {
      const row = h('div', {
        class: 'hx-sk-row' + (s.id === state.selectedId && !state.creating ? ' active' : '') + (s.valid ? '' : ' invalid'),
        role: 'listitem',
      });
      const pick = h('button', {
        type: 'button',
        class: 'hx-sk-pick',
        onclick: () => openSkill(s.id),
      },
        h('div', { class: 'hx-sk-row-top' },
          h('span', { class: 'hx-sk-name' }, s.name),
          h('span', { class: 'hx-sk-valid ' + (s.valid ? 'ok' : 'bad'), title: s.error || 'Valid SKILL.md' },
            s.valid ? 'valid' : 'invalid'),
        ),
        h('div', { class: 'hx-sk-desc' }, s.description || (s.error ? s.error : 'No description')),
        h('div', { class: 'hx-sk-meta' },
          s.location,
          s.resources_count ? ` · ${s.resources_count} file${s.resources_count === 1 ? '' : 's'}` : '',
          s.scripts_count ? ` · ${s.scripts_count} script${s.scripts_count === 1 ? '' : 's'}` : '',
        ),
      );

      const sw = h('input', {
        type: 'checkbox',
        role: 'switch',
        class: 'hx-switch',
        checked: !!s.enabled,
        disabled: !s.valid && !s.enabled,
        'aria-label': `${s.enabled ? 'Disable' : 'Enable'} ${s.name}`,
        onchange: e => { e.stopPropagation(); handleToggle(s, sw.checked, sw); },
      });

      row.append(pick, sw);
      listPane.append(row);
    }
  };

  const renderNewForm = () => {
    detailPane.textContent = '';
    const nameIn = h('input', { class: 'in', placeholder: 'e.g. code-reviewer', 'aria-label': 'Skill name' });
    const slugHint = h('div', { class: 'hx-sk-meta' }, state.libraryDir ? `Saves to ${state.libraryDir}/<name>/SKILL.md` : '');
    nameIn.oninput = () => {
      const sl = slugify(nameIn.value);
      slugHint.textContent = sl
        ? `Saves to ${state.libraryDir || 'skills'}/${sl}/SKILL.md`
        : (state.libraryDir ? `Saves to ${state.libraryDir}/<name>/SKILL.md` : '');
    };
    const descIn = h('input', { class: 'in', placeholder: 'One-line description of when the agent should use this skill', 'aria-label': 'Description' });
    const bodyTa = h('textarea', {
      class: 'ta hx-sk-body-ta',
      rows: 10,
      placeholder: 'Write plain Markdown instructions for the agent…',
      'aria-label': 'Instructions',
    });
    const enableChk = h('input', { type: 'checkbox', checked: true });
    const errEl = h('div', { class: 'hx-sk-err', role: 'status' });

    const saveBtn = h('button', {
      type: 'button',
      class: 'b sm primary',
      onclick: async () => {
        errEl.textContent = '';
        const nm = nameIn.value.trim();
        const ds = descIn.value.trim();
        const ins = bodyTa.value.trim();
        if (!slugify(nm)) { errEl.textContent = 'Enter a skill name (letters, digits, or hyphens).'; nameIn.focus(); return; }
        if (!ds) { errEl.textContent = 'Enter a short one-line description.'; descIn.focus(); return; }
        if (!ins) { errEl.textContent = 'Enter instructions for the skill.'; bodyTa.focus(); return; }
        saveBtn.disabled = true;
        try {
          const res = await rpcCall('harness.skills.create', {
            name: nm,
            description: ds,
            instructions: ins,
            enable: enableChk.checked,
          });
          if (dead) return;
          toast({ kind: 'ok', text: `Saved skill "${res.skill.name}"` });
          state.creating = false;
          await refreshList(res.skill.id);
        } catch (err) {
          if (!dead) errEl.textContent = String(err?.message || err);
        } finally {
          if (!dead) saveBtn.disabled = false;
        }
      },
    }, 'Save skill');

    const cancelBtn = h('button', {
      type: 'button',
      class: 'b sm quiet',
      onclick: () => {
        state.creating = false;
        renderDetail();
      },
    }, 'Cancel');

    const form = h('div', { class: 'hx-sk-form' },
      h('div', { class: 'hx-sk-det-head' },
        h('div', null,
          h('h3', { class: 'hx-sk-det-title' }, 'NEW SKILL'),
          slugHint,
        ),
      ),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'NAME'), nameIn),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'DESCRIPTION'), descIn),
      h('div', { class: 'hx-ag-field' }, h('span', { class: 'hx-ag-label' }, 'INSTRUCTIONS'), bodyTa),
      h('label', { class: 'hx-ag-chk' }, enableChk, h('span', null, 'Enable this skill for the agent immediately')),
      errEl,
      h('div', { class: 'hx-sk-form-foot' }, saveBtn, cancelBtn),
    );
    detailPane.append(form);
    nameIn.focus();
  };

  const renderDetail = () => {
    if (state.creating) { renderNewForm(); return; }
    detailPane.textContent = '';
    if (!state.detail?.skill) {
      detailPane.append(h('div', { class: 'hx-sk-empty' }, 'Choose a skill to read its instructions and supporting files.'));
      return;
    }
    const { skill, body: mdBody, files = [] } = state.detail;
    const listMatch = state.skills.find(x => x.id === skill.id) || skill;

    // Header
    const detSwitch = h('input', {
      type: 'checkbox',
      role: 'switch',
      class: 'hx-switch',
      checked: !!skill.enabled,
      disabled: !skill.valid && !skill.enabled,
      'aria-label': `Enable ${skill.name}`,
      onchange: () => handleToggle(listMatch, detSwitch.checked, detSwitch),
    });
    const detHead = h('div', { class: 'hx-sk-det-head' },
      h('div', { style: { minWidth: 0 } },
        h('div', { class: 'hx-sk-row-top' },
          h('h3', { class: 'hx-sk-det-title' }, skill.name),
          h('span', { class: 'hx-sk-valid ' + (skill.valid ? 'ok' : 'bad') }, skill.valid ? 'valid' : 'invalid'),
        ),
        h('div', { class: 'hx-sk-det-desc' }, skill.description || ''),
        h('div', { class: 'hx-sk-meta', title: skill.path }, `${skill.location} · ${skill.path}`),
      ),
      h('label', { class: 'hx-sk-det-tog' }, detSwitch, h('span', null, skill.enabled ? 'Enabled' : 'Off')),
    );
    detailPane.append(detHead);

    if (!skill.valid && skill.error) {
      detailPane.append(h('div', { class: 'hx-sk-err-box' }, `Validation issue: ${skill.error}`));
    }

    // Rendered SKILL.md via md.js
    const mdWrap = h('div', { class: 'hx-sk-md hx-msg-body' });
    const blocks = [];
    mdWrap.innerHTML = md(mdBody || '_No instructions body in SKILL.md._', { blocks });
    enhanceCodeBlocks(mdWrap, blocks, { streaming: false });
    if (hasMath(mdBody || '')) typeset(mdWrap);
    detailPane.append(mdWrap);

    // Supporting files (resources and scripts)
    const filesSec = h('div', { class: 'hx-sk-files-sec' },
      h('div', { class: 'hx-ag-label' }, `SUPPORTING FILES (${files.length})`),
    );
    if (!files.length) {
      filesSec.append(h('div', { class: 'hx-sk-meta' }, 'No supporting resources or scripts in this skill folder.'));
    } else {
      const flist = h('div', { class: 'hx-sk-files' });
      for (const f of files) {
        const active = state.openFile?.path === f.path;
        const fbtn = h('button', {
          type: 'button',
          class: 'hx-sk-file-row' + (active ? ' active' : ''),
          onclick: async () => {
            if (state.openFile?.path === f.path) {
              state.openFile = null;
              state.scriptOut = null;
              renderDetail();
              return;
            }
            try {
              const res = await rpcCall('harness.skills.read_resource', { id: skill.id, path: f.path });
              if (dead) return;
              state.openFile = { path: f.path, content: res.content || '', is_script: !!f.is_script, bytes: res.bytes };
              state.scriptOut = null;
              renderDetail();
            } catch (err) {
              toast({ kind: 'err', text: String(err?.message || err) });
            }
          },
        },
          h('span', { class: 'hx-sk-file-path' }, f.path),
          h('span', { class: 'hx-sk-file-meta' }, (f.is_script ? 'script · ' : '') + fmtBytes(f.bytes)),
        );
        flist.append(fbtn);
      }
      filesSec.append(flist);
    }

    // In-place file viewer + script runner
    if (state.openFile) {
      const f = state.openFile;
      const copyBtn = h('button', {
        type: 'button',
        class: 'b sm quiet',
        onclick: async () => {
          await copyTextExact(f.content);
          copyBtn.textContent = 'Copied';
          setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
        },
      }, 'Copy');
      const closeBtn = h('button', {
        type: 'button',
        class: 'b sm quiet',
        onclick: () => { state.openFile = null; state.scriptOut = null; renderDetail(); },
      }, 'Close');

      const viewer = h('div', { class: 'hx-sk-viewer' },
        h('div', { class: 'hx-sk-viewer-h' },
          h('span', { class: 'hx-sk-file-path' }, f.path),
          h('div', { class: 'hx-sk-viewer-acts' }, copyBtn, closeBtn),
        ),
        h('pre', { class: 'hx-tool-pre hx-sk-viewer-pre' }, f.content),
      );

      if (f.is_script) {
        const askSlot = h('div', { class: 'hx-sk-ask-slot' });
        const argIn = h('input', {
          class: 'in hx-sk-args',
          placeholder: 'Optional arguments (e.g. --check sample.json)',
          'aria-label': 'Script arguments',
          disabled: !state.scriptsAllowed,
        });
        const runBtn = h('button', {
          type: 'button',
          class: 'b sm primary',
          disabled: !state.scriptsAllowed,
          onclick: async () => {
            runBtn.disabled = true;
            askSlot.textContent = '';
            try {
              const res = await rpcCall('harness.skills.run_script', {
                id: skill.id,
                path: f.path,
                arguments: argIn.value,
              }, {
                onAsk: ask => promptScriptApproval(askSlot, ask),
              });
              if (dead) return;
              state.scriptOut = { path: f.path, ...res };
              renderDetail();
            } catch (err) {
              if (!dead) toast({ kind: 'err', text: String(err?.message || err) });
            } finally {
              if (!dead) runBtn.disabled = !state.scriptsAllowed;
            }
          },
        }, 'Run script');

        const runner = h('div', { class: 'hx-sk-runner' },
          state.scriptsAllowed
            ? h('div', { class: 'hx-sk-runner-row' }, argIn, runBtn)
            : h('div', { class: 'hx-sk-meta' }, 'Turn on "Allow script calls" above to run this script.'),
          askSlot,
        );
        if (state.scriptOut && state.scriptOut.path === f.path) {
          const st = state.scriptOut;
          const badge = !st.allowed
            ? 'denied'
            : st.timeout
              ? 'timed out'
              : `exit ${st.exit_code}`;
          runner.append(
            h('div', { class: 'hx-tool-sec-label' }, `SCRIPT OUTPUT · ${badge}`),
            h('pre', { class: 'hx-tool-pre' }, st.output || '(no output)'),
          );
        }
        viewer.append(runner);
      }
      filesSec.append(viewer);
    }

    detailPane.append(filesSec);
  };

  const refreshList = async (pickId = '') => {
    listPane.replaceChildren(h('div', { class: 'hx-sk-empty' }, 'Finding skills…'));
    try {
      const data = await rpcCall('harness.skills.list', {});
      if (dead) return;
      state.skills = data?.skills || [];
      state.scriptsAllowed = !!data?.scripts_allowed;
      state.libraryDir = data?.library_dir || '';
      scriptsChk.checked = state.scriptsAllowed;
      renderList();
      const targetId = pickId || state.selectedId || state.skills[0]?.id || '';
      if (targetId && state.skills.some(s => s.id === targetId)) {
        await openSkill(targetId);
      } else {
        state.detail = null;
        renderDetail();
      }
    } catch (err) {
      if (!dead) listPane.replaceChildren(h('div', { class: 'hx-sk-empty hx-sk-err' }, String(err?.message || err)));
    }
  };

  searchIn.addEventListener('input', debounce(() => {
    state.query = searchIn.value.trim();
    renderList();
  }, 100));

  refreshList();
  return { refresh: refreshList, el: root };
}
