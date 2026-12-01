// The page's side of bistro_local/rpc.py: rpc(name, args, { onData, onAsk, signal }) resolves with the function's
// return value, calls onData for each yielded value, and rejects with an Error carrying `.action` (what to do next).
// onAsk(ask) must resolve to { allow, always } for permission requests; without it, they are denied.
let n = 0;
export async function rpc(name, args = {}, { onData, onAsk, signal, keepalive = false } = {}) {
  const rid = `${Date.now().toString(36)}-${(n++).toString(36)}`;
  const ctrl = new AbortController();
  const stop = () => { fetch('/api/rpc/cancel', { method: 'POST', body: JSON.stringify({ rid }), headers: { 'Content-Type': 'application/json' } }).catch(() => {}); ctrl.abort(); };
  signal?.addEventListener('abort', stop, { once: true });
  const r = await fetch('/api/rpc', { method: 'POST', body: JSON.stringify({ name, args, rid }), headers: { 'Content-Type': 'application/json' }, signal: ctrl.signal, keepalive });
  if (!r.ok) throw Object.assign(new Error((await r.text()) || r.statusText), { action: '' });
  const reader = r.body.getReader(), dec = new TextDecoder();
  let buf = '', result, failure = null;
  const handle = async m => {
    if (m.event === 'data') onData?.(m.data);
    else if (m.event === 'ask') {
      const a = onAsk ? await onAsk(m.ask) : { allow: false, always: false };
      await fetch('/api/rpc/answer', { method: 'POST', body: JSON.stringify({ id: m.ask.id, allow: !!a?.allow, always: !!a?.always }), headers: { 'Content-Type': 'application/json' } });
    } else if (m.event === 'end') result = m.value;
    else if (m.event === 'error') failure = Object.assign(new Error(m.message || 'Failed'), { action: m.action || '' });
  };
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf('\n')) >= 0) { const line = buf.slice(0, i); buf = buf.slice(i + 1); if (line.trim()) await handle(JSON.parse(line)); }
    }
    if (buf.trim()) await handle(JSON.parse(buf));
  } finally { signal?.removeEventListener('abort', stop); }
  if (failure) throw failure;
  return result;
}
