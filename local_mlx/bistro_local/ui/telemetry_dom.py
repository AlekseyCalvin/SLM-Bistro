"""Patch metric DOM nodes in place. No remount, transition reset, focus loss or dashboard-sized repaint."""

VISIBLE = """() => {
  const el = document.querySelector('#nx-monitor-live');
  return [!!el && el.getClientRects().length > 0 && !document.hidden];
}"""

UPDATE = """(html) => {
  const root = document.querySelector('#nx-monitor-live');
  if (!root || !html || !root.getClientRects().length || document.hidden) return;
  const fresh = new DOMParser().parseFromString(html, 'text/html');
  function patch(old, next) {
    if (old.isEqualNode(next)) return;
    if (old.nodeType !== next.nodeType || old.nodeName !== next.nodeName) {
      old.replaceWith(next.cloneNode(true)); return;
    }
    if (old.nodeType === Node.TEXT_NODE) { old.nodeValue = next.nodeValue; return; }
    if (old.nodeType !== Node.ELEMENT_NODE) return;
    const readerState = name => (old.nodeName === 'DETAILS' && name === 'open') ||
      (old.classList.contains('nx-mon-tip') && name === 'style');
    // Disclosure state belongs to the reader, not to the sampling response.
    for (const a of Array.from(old.attributes))
      if (!readerState(a.name) && !next.hasAttribute(a.name)) old.removeAttribute(a.name);
    for (const a of Array.from(next.attributes))
      if (!readerState(a.name) && old.getAttribute(a.name) !== a.value) old.setAttribute(a.name, a.value);
    const desired = Array.from(next.childNodes);
    for (let i = 0; i < desired.length; ++i) {
      const wanted = desired[i], key = wanted.nodeType === 1 && wanted.getAttribute('data-mon-key');
      let existing = old.childNodes[i];
      if (key && (!existing || existing.nodeType !== 1 || existing.getAttribute('data-mon-key') !== key)) {
        const match = Array.from(old.children).find(el => el.getAttribute('data-mon-key') === key);
        if (match) old.insertBefore(match, existing || null);
        else old.insertBefore(wanted.cloneNode(true), existing || null);
        existing = old.childNodes[i];
      }
      if (!existing) old.appendChild(wanted.cloneNode(true));
      else patch(existing, wanted);
    }
    while (old.childNodes.length > desired.length) old.lastChild.remove();
  }
  const oldMonitor = root.querySelector('.nx-monitor');
  const newMonitor = fresh.querySelector('.nx-monitor');
  if (oldMonitor && newMonitor) patch(oldMonitor, newMonitor);
  else if (newMonitor) root.appendChild(newMonitor.cloneNode(true));
}"""
