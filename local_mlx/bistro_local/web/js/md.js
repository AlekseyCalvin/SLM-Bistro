// Markdown for chat, notes and hover text. KaTeX (bundled with the app's runtime) loads on first math only.
import { esc } from './core.js';

let katex = null, katexLoading = null;
export function loadKatex() {
  if (katex) return Promise.resolve(katex);
  if (!katexLoading) {
    // Gradio ships a scoped stylesheet; the lean page has no Gradio container. Keep its actual
    // KaTeX rules and fonts, removing only that scope and resolving font URLs beside the source CSS.
    const cssUrl = new URL('/vendor/katex.css', location.href);
    const css = fetch(cssUrl).then(r => { if (!r.ok) throw new Error('Could not load math styles'); return r.text(); }).then(text => {
      const style = document.createElement('style'); style.dataset.mathStyles = 'katex';
      style.textContent = text.replace(/\.gradio-container-[\w-]+\s*/g, '')
        .replace(/url\(([^)]+)\)/g, (_, value) => `url("${new URL(value.trim().replace(/^['"]|['"]$/g, ''), cssUrl).href}")`);
      document.head.append(style);
    });
    katexLoading = Promise.all([css, import('/vendor/katex.js')]).then(([, m]) => (katex = m.renderToString ? m : (m.default || m)));
  }
  return katexLoading;
}
// Inline $…$ follows Pandoc's rule so prices stay prices: the closing $ needs a non-space before it and no digit
// after it ("$0.12 an hour, an L4 at $0.17" is text), and \$ is a literal dollar.
const MATH = /\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<![\\\w$])\$(?![\s$])[^$\n]*?[^\s\\$]\$(?!\d)/;
export const hasMath = s => MATH.test(s || '');

function mathHTML(src, display) {
  if (!katex) return `<span class="nx-math" data-tex="${esc(src)}" data-d="${display ? 1 : 0}">${esc(src)}</span>`;
  try { return katex.renderToString(src, { throwOnError: false, displayMode: display, output: 'html' }); }
  catch { return esc(src); }
}
export function typeset(root) {   // always a promise: callers wait on it to measure what the maths occupies
  const nodes = root ? root.querySelectorAll('.nx-math') : [];
  if (!nodes.length) return Promise.resolve();
  return loadKatex().then(() => nodes.forEach(n => { n.outerHTML = mathHTML(n.dataset.tex, n.dataset.d === '1'); }));
}

// safe mode (md(src, { safe: true })) for text from elsewhere: no math, no images, links as text that copies the URL
let safe = false;

// inline: code, math, links, bold, italic, strike
function inline(s) {
  const keep = [];
  const stash = html => `\u0000${keep.push(html) - 1}\u0000`;
  s = s.replace(/`([^`]+)`/g, (_, c) => stash(`<code>${esc(c)}</code>`));
  if (!safe) {
    s = s.replace(/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]/g, (_, a, b) => stash(mathHTML(a ?? b, true)));
    s = s.replace(/\\\(([\s\S]+?)\\\)|(?<![\\\w$])\$(?![\s$])([^$\n]*?[^\s\\$])\$(?!\d)/g, (_, a, b) => stash(mathHTML(a ?? b, false)));
    s = s.replace(/\\\$/g, () => stash('$'));
  }
  s = esc(s);
  s = s.replace(/!\[([^\]]*)\]\(([^)\s]+)\)/g, (_, alt, src) => stash(safe ? `<span class="nx-noimg">[image${alt ? ': ' + alt : ''}]</span>` : `<img alt="${alt}" src="${safeUrl(src)}">`));
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, t, u) => safe ? `<span class="nx-url" role="link" tabindex="0" data-url="${u.replace(/&amp;/g, '&amp;')}">${t}</span>`
    : `<a href="${safeUrl(u)}" target="_blank" rel="noopener">${t}</a>`);
  s = s.replace(/\*\*([^*]+)\*\*|__([^_]+)__/g, (_, a, b) => `<strong>${a ?? b}</strong>`);
  s = s.replace(/(^|[^*\w])\*(?!\s)([^*\n]+?)\*(?!\w)/g, '$1<em>$2</em>');
  s = s.replace(/(^|[^_\w])_(?!\s)([^_\n]+?)_(?!\w)/g, '$1<em>$2</em>');
  s = s.replace(/~~([^~]+)~~/g, '<del>$1</del>');
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}
function safeUrl(u) {
  u = u.replace(/&amp;/g, '&');
  if (/^(https?:|mailto:|\/api\/file|\/web\/|#)/i.test(u)) return esc(u);
  if (u.startsWith('/')) return '/api/file?path=' + encodeURIComponent(u);
  return '#';
}

export function md(src, o = {}) {
  const was = safe;
  safe = !!o.safe;
  try { return render(src, o); } finally { safe = was; }
}
function isInsideInlineCode(line, idx) {
  let ticks = 0;
  for (let k = 0; k < idx; k++) {
    if (line[k] === '`' && (k === 0 || line[k - 1] !== '\\')) ticks++;
  }
  return (ticks % 2) === 1;
}

function findUnfencedStart(line) {
  const re = /<!DOCTYPE\s+html\b|<html(?:\s[^>]*)?>|<svg(?:\s[^>]*)?>/ig;
  let m;
  while ((m = re.exec(line)) !== null) {
    if (!isInsideInlineCode(line, m.index)) {
      const kind = m[0].toLowerCase().startsWith('<svg') ? 'svg' : 'html';
      return { kind, index: m.index };
    }
  }
  return null;
}

function findSvgCloseIndex(text) {
  const tagRe = /<(\/?)svg(?:\s[^>]*)?(\/?)>/ig;
  let depth = 0;
  let m;
  while ((m = tagRe.exec(text)) !== null) {
    const isClose = m[1] === '/';
    const isSelf = m[2] === '/';
    if (isClose) {
      depth--;
      if (depth <= 0) return m.index + m[0].length;
    } else if (isSelf) {
      if (depth === 0) return m.index + m[0].length;
    } else {
      depth++;
    }
  }
  return -1;
}

function render(src, o) {
  src = String(src ?? '').replace(/\r\n?/g, '\n');
  const lines = src.split('\n');
  const out = [];
  let i = 0, para = [];
  const flush = () => { if (para.length) { out.push(`<p>${inline(para.join(o.breaks === false ? ' ' : '\n')).replace(/\n/g, '<br>')}</p>`); para = []; } };
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if ((m = line.match(/^\s*(```+|~~~+)\s*([^\n]*)$/))) {
      flush();
      const fence = m[1];
      const info = (m[2] || '').trim();
      const parts = info ? info.split(/\s+/) : [];
      const lang = parts[0] || '';
      const filename = parts.slice(1).join(' ').replace(/^title=|^file=/, '').replace(/^["']|["']$/g, '');
      const buf = [];
      i++;
      let closed = false;
      while (i < lines.length) {
        if (lines[i].trim().startsWith(fence)) { closed = true; i++; break; }
        buf.push(lines[i++]);
      }
      const rawCode = buf.join('\n');
      if (Array.isArray(o.blocks)) {
        const idx = o.blocks.length;
        o.blocks.push({ lang, filename, code: rawCode, closed });
        out.push(`<div class="hx-code" data-code-idx="${idx}"><pre><code>${esc(rawCode)}</code></pre></div>`);
      } else {
        out.push(`<pre>${lang ? `<span class="lang">${esc(lang)}</span>` : ''}<code>${esc(rawCode)}</code></pre>`);
      }
      continue;
    }
    // Unfenced whole HTML documents (<!DOCTYPE html / <html ... </html>) and top-level <svg ... </svg>
    // render as artifacts (including during streaming once the closing tag arrives).
    if (!safe && Array.isArray(o.blocks)) {
      const hit = findUnfencedStart(line);
      if (hit) {
        const before = line.slice(0, hit.index);
        if (before.trim()) para.push(before.trimEnd());
        flush();
        const restLines = [line.slice(hit.index), ...lines.slice(i + 1)];
        const restText = restLines.join('\n');
        let endOffset = -1;
        if (hit.kind === 'html') {
          const cm = restText.match(/<\/html\s*>/i);
          if (cm) endOffset = cm.index + cm[0].length;
        } else {
          endOffset = findSvgCloseIndex(restText);
        }
        const closed = endOffset !== -1;
        const rawCode = closed ? restText.slice(0, endOffset) : restText;
        const idx = o.blocks.length;
        o.blocks.push({ lang: hit.kind, filename: '', code: rawCode, closed, unfenced: true });
        out.push(`<div class="hx-code" data-code-idx="${idx}"><pre><code>${esc(rawCode)}</code></pre></div>`);
        if (!closed) {
          i = lines.length;
        } else {
          const consumedLines = rawCode.split('\n').length - 1;
          const after = restText.slice(endOffset);
          const nextNl = after.indexOf('\n');
          const sameLineTail = nextNl === -1 ? after : after.slice(0, nextNl);
          if (sameLineTail.trim()) {
            lines[i + consumedLines] = sameLineTail;
            i = i + consumedLines;
          } else {
            i = i + consumedLines + 1;
          }
        }
        continue;
      }
    }
    if (!safe && /^\s*\$\$\s*$/.test(line)) {
      flush();
      const buf = []; i++;
      while (i < lines.length && !/^\s*\$\$\s*$/.test(lines[i])) buf.push(lines[i++]);
      i++;
      out.push(`<div class="katex-display">${mathHTML(buf.join('\n'), true)}</div>`);
      continue;
    }
    if ((m = line.match(/^(#{1,6})\s+(.*)$/))) { flush(); const n = Math.min(m[1].length, 4); out.push(`<h${n}>${inline(m[2])}</h${n}>`); i++; continue; }
    if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out.push('<hr>'); i++; continue; }
    if (/^\s*>/.test(line)) {
      flush();
      const buf = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) buf.push(lines[i++].replace(/^\s*>\s?/, ''));
      out.push(`<blockquote>${render(buf.join('\n'), o)}</blockquote>`);
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      flush();
      const row = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      const head = row(line); i += 2;
      const body = [];
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) body.push(row(lines[i++]));
      out.push(`<table><thead><tr>${head.map(c => `<th>${inline(c)}</th>`).join('')}</tr></thead><tbody>${body.map(r => `<tr>${r.map(c => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
      continue;
    }
    if ((m = line.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/))) {
      flush();
      const ordered = /\d/.test(m[2]);
      const items = [];
      const base = m[1].length;
      while (i < lines.length) {
        const mm = lines[i].match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        if (mm && mm[1].length <= base + 1) { items.push([mm[3]]); i++; continue; }
        if (lines[i].trim() && /^\s{2,}/.test(lines[i]) && items.length) { items[items.length - 1].push(lines[i].trim()); i++; continue; }
        break;
      }
      const tag = ordered ? 'ol' : 'ul';
      out.push(`<${tag}>${items.map(it => `<li>${inline(it.join(' '))}</li>`).join('')}</${tag}>`);
      continue;
    }
    if (!line.trim()) { flush(); i++; continue; }
    para.push(line);
    i++;
  }
  flush();
  return out.join('');
}

// hover text: short markdown + math, rendered once and cached
const cache = new Map();
export function tipHTML(text) {
  let v = cache.get(text);
  if (!v) { v = md(text); cache.set(text, v); }
  return v;
}
