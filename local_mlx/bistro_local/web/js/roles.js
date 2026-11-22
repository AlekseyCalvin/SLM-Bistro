// All buttons receive exactly one semantic role, including legacy HTML and the registry-owned views.
// Structural navigation keeps its own geometry. Action buttons use design.css's .b surface.
const ROLES = ['run', 'default', 'open', 'tog', 'quiet', 'danger'];
export function buttonRole(b) {
  if (ROLES.includes(b.dataset.role)) return b.dataset.role;
  const text = (b.textContent || b.getAttribute('aria-label') || b.dataset.tip || '').trim();
  if (b.matches('.nx-tab,.nx-rail-i,.nx-rail-tool') || b.closest('.nx-pager')) return 'tog';
  if (b.matches('.nx-combo-btn,.pick,.nx-ico,.cd-info,.nx-term-btn,.at-model') || b.hasAttribute('data-pop')) return 'open';
  if (b.matches('.primary,.run')) return 'run';
  if (b.matches('.stop,.danger,.jf-x,.fx-rm') || /^(?:delete|remove|clear|forget|unload|stop|deny|discard)\b/i.test(text)) return 'danger';
  if (b.matches('.tog,.nx-tab,.nx-rail-i,.nx-rail-tool,.at-m,.at-target,.rv-tab,.tm-tab,.tm-lv,.ag-i,.at-job') || b.hasAttribute('aria-pressed') || b.closest('.seg,.chips,.mini-seg,.glyphs,.swatches')) return 'tog';
  if (/^(?:find|settings|files|model|choose|manage|new task|fetch|paste text|save as|evaluate…|continue.*…|resume with|from file|agents|tools)\b|…$/.test(text.toLowerCase())) return 'open';
  if (b.matches('.ghost,.quiet,.f-reset,.nx-icon-btn,.jf-tool') || /^(?:copy|cli|re-read|refresh|dismiss|close|cancel|back)\b/i.test(text)) return 'quiet';
  return 'default';
}
function assign(b) {
  const role = buttonRole(b), prev = b.dataset.buttonRole;
  if (prev === role && b.classList.contains(role)) return;
  for (const r of ROLES) b.classList.toggle(r, r === role);
  b.classList.remove('ghost');
  if (b.matches('.chip-btn') || b.closest('.seg,.chips,.mini-seg,.nx-pager')) b.classList.add('b');
  b.dataset.buttonRole = role;
}
export function initRoles(confirm) {
  const scan = root => {
    if (root.nodeType !== 1) return;
    if (root.matches('button')) assign(root);
    root.querySelectorAll('button').forEach(assign);
    root.querySelectorAll('.at-hint').forEach(n => {
      const title = n.closest('.nx-insp-h')?.querySelector('.nx-insp-t');
      if (title) title.dataset.tip = n.textContent;
      n.hidden = true;
    });
    // P3 removes the deprecated Layout action without editing P4's registry-owned module.
    root.querySelectorAll('.at-lay').forEach(n => n.remove());
  };
  scan(document.body);
  const replay = new WeakSet();
  document.addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b || b.dataset.confirmed || replay.has(b) || b.matches('.nx-tab,.nx-rail-i,.nx-rail-tool') || b.closest('.nx-pager')) return;
    const label = b.getAttribute('aria-label') || b.textContent.trim();
    if (!b.matches('.jf-x,.fx-rm') && !/^(delete|remove|clear|forget|discard)\b/i.test(label)) return;
    if (!confirm) return;
    e.preventDefault(); e.stopImmediatePropagation();
    confirm(b, () => { replay.add(b); b.click(); replay.delete(b); });
  }, true);
  new MutationObserver(es => { for (const e of es) { if (e.type === 'attributes') { if (e.target.matches('button')) assign(e.target); } else { e.addedNodes.forEach(scan); if (e.target.matches?.('button')) assign(e.target); } } })
    .observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class', 'aria-pressed'] });
}
