import { h } from '../core.js';
import { displayText } from '../controls.js';
// Constructor metadata has nullable booleans and tuples. Neither is a text/JSON field.
export function parameter(p, value, onInput) {
    const row = h('div', { class: 'a-param', 'data-param': p.key, 'data-tipmd': displayText(p.doc || 'This constructor setting uses the installed optimizer’s default unless you enter an override.') });
    row.append(h('span', { class: 'a-label a-param-title' }, p.label || p.key));
    const numeric = (v, on, scalar = true) => { const n = h('input', { class: 'in', type: typeof v === 'number' || scalar && ['int', 'float'].includes(p.type) ? 'number' : 'text', 'aria-label': p.key, value: v ?? '', step: p.type === 'int' ? 1 : p.step ?? 'any' }); if (p.min != null)
        n.min = p.min; if (p.max != null)
        n.max = p.max; n.onchange = () => on(n.value === '' ? undefined : n.type === 'number' ? Number(n.value) : p.type === 'optional' && /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(n.value) ? Number(n.value) : n.value); return n; };
    if (p.type === 'optional_bool') {
        const s = h('select', { class: 'in', 'aria-label': p.key }, h('option', { value: 'default' }, 'Default'), h('option', { value: 'on' }, 'On'), h('option', { value: 'off' }, 'Off'));
        s.value = value == null ? 'default' : value ? 'on' : 'off';
        s.onchange = () => onInput(s.value === 'default' ? undefined : s.value === 'on');
        row.append(s);
    }
    else if (p.type === 'bool') {
        const n = h('input', { type: 'checkbox', 'aria-label': p.key });
        n.checked = !!value;
        n.onchange = () => onInput(n.checked);
        row.append(n);
    }
    else if (Array.isArray(value)) {
        row.classList.add('a-param-tuple');
        row.append(h('div', { class: 'a-row' }, ...value.map((v, i) => numeric(v, x => { const a = [...value]; a[i] = x; value = a; onInput(a); }, false))));
    } else if (typeof value === 'string' && /^<(?:function|built-in|class)/.test(value))
        row.append(h('div', { class: 'a-read', 'data-tip': 'The installed constructor supplies a Python callable. This page cannot create executable constructor objects.' }, 'Constructor-supplied callable'));
    else
        row.append(numeric(value, onInput));
    return row;
}
