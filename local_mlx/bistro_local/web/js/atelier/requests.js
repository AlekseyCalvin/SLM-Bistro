// One trailing, keyed request per endpoint. Never abort an HTTP request merely
// because a newer value arrived: its server work would keep running. Instead
// retain only the latest input and wait for the current request to settle.
export function requestKey(value) {
    return JSON.stringify(value, (_key, v) => v && typeof v === 'object' && !Array.isArray(v)
        ? Object.fromEntries(Object.keys(v).sort().map(k => [k, v[k]])) : v);
}

export function requestLane({ request, success = () => {}, error = () => {}, start = () => {}, wait = 300 }) {
    let latest = null, timer, busy = false, dead = false;
    function arm() {
        clearTimeout(timer);
        if (!dead && latest && !latest.sent)
            timer = setTimeout(drain, Math.max(0, latest.due - Date.now()));
    }
    async function drain() {
        if (dead || busy || !latest || latest.sent) return;
        const ticket = latest;
        if (ticket.due > Date.now()) { arm(); return; }
        ticket.sent = true;
        busy = true;
        try {
            start(ticket.payload);
            const result = await request(ticket.payload);
            if (!dead && latest === ticket) success(result, ticket.payload);
        } catch (e) {
            if (!dead && latest === ticket) error(e, ticket.payload);
        } finally {
            busy = false;
            arm();
        }
    }
    return {
        set(payload, { force = false } = {}) {
            if (dead) return;
            const key = requestKey(payload);
            // Keep the key after both success and failure. Only an input edit
            // or an explicit Re-read can request it again.
            if (!force && latest?.key === key) return;
            latest = payload == null ? null : { key, payload, due: Date.now() + wait, sent: false };
            clearTimeout(timer);
            arm();
        },
        dispose() { dead = true; latest = null; clearTimeout(timer); },
    };
}
