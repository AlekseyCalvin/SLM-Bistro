// Calm: an idle window costs nothing. After REST seconds with no input and no work in progress, <html> gets
// `nx-calm`: decorative CSS motion pauses (app.css) and the drawn instruments stop redrawing (instruments.js).
// Any pointer, key or wheel input, or any running job, wakes it at once. Owner, 2026-11-19: idle should be ~0% GPU.
import { S } from './core.js';

const REST = 10;            // seconds of quiet before the window comes to rest
let last = performance.now(), calm = false;

const working = () => {
  for (const id of S.running.keys()) {
    const d = S.deps[id];
    if (d && !(d.tg || []).every(([, ev]) => ev === 'tick')) return true;   // timer polls are not work
  }
  return !!document.querySelector('.busy, [aria-busy="true"], .ld-stages li[data-s="run"]');
};

function setCalm(on) {
  if (on === calm) return;
  calm = on;
  document.documentElement.classList.toggle('nx-calm', on);
  if (!on) window.dispatchEvent(new Event('bistro:wake'));
}

export function wake() { last = performance.now(); setCalm(false); }
export const isCalm = () => calm;

export function mountCalm() {
  for (const ev of ['pointermove', 'pointerdown', 'keydown', 'wheel', 'focusin'])
    window.addEventListener(ev, wake, { passive: true, capture: true });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) wake(); });
  setInterval(() => {
    if (document.hidden) return;
    if (working()) { last = performance.now(); setCalm(false); return; }
    if (performance.now() - last > REST * 1000) setCalm(true);
  }, 1000);
}
