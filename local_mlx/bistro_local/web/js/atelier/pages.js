import { h } from '../core.js';
// Fixed, named sub-tabs. Values never repaginate the settings or move the active tab.
export function pages(body, pager) {
    let units = [], groups = [], name = '';
    const paint = () => {
        body.dispatchEvent(new Event('a-page-before'));
        units.forEach(n => { n.hidden = n.dataset.tab !== name; });
        pager.replaceChildren(...groups.map(label => h('button', { type: 'button', class: 'a-subtab', role: 'tab',
            'aria-selected': String(label === name), 'aria-pressed': String(label === name),
            onclick: () => { name = label; paint(); } }, label)));
        pager.hidden = groups.length < 2;
        body.dispatchEvent(new Event('a-page-after'));
    };
    pager.setAttribute('role', 'tablist');
    return { set(nodes, keepPage = false) {
        body.dispatchEvent(new Event('a-page-before'));
        units = nodes;
        groups = [...new Set(nodes.map(n => n.dataset.tab || 'Settings'))];
        nodes.forEach(n => { n.dataset.tab ||= 'Settings'; });
        if (groups.length > 4) throw Error('ATELIER sections allow at most four named sub-tabs.');
        if (!keepPage || !groups.includes(name)) name = groups[0];
        body.replaceChildren(...units); paint();
    }, refresh: paint, destroy() {} };
}
