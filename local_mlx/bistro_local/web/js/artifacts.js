// Artifacts & code-block enhancements for the BISTRO transcript:
// - Every fenced code block gets Wrap, byte-exact Copy, and extension-aware Download.
// - HTML blocks render in a sandboxed iframe (`sandbox="allow-scripts allow-forms"`, NEVER allow-same-origin).
// - SVG blocks render sanitized inline.
// - Mermaid blocks render sanitized SVG (uses window.mermaid if present, else a clean offline flowchart SVG fallback).
// Ported security patterns: T3 Code BrowserDocumentFrame.tsx & ProposedPlanCard (MIT); oMLX DOMPurify/SVG hygiene (Apache-2.0).

const EXT_MAP = {
  py: '.py', python: '.py',
  js: '.js', javascript: '.js', mjs: '.mjs', cjs: '.cjs',
  ts: '.ts', typescript: '.ts', tsx: '.tsx', jsx: '.jsx',
  html: '.html', htm: '.html',
  svg: '.svg',
  mermaid: '.mmd', mmd: '.mmd',
  css: '.css', scss: '.scss',
  json: '.json', jsonl: '.jsonl', ndjson: '.ndjson',
  sh: '.sh', bash: '.sh', zsh: '.sh', shell: '.sh',
  sql: '.sql',
  md: '.md', markdown: '.md',
  yaml: '.yaml', yml: '.yaml', toml: '.toml', xml: '.xml',
  rs: '.rs', rust: '.rs', go: '.go',
  c: '.c', h: '.h', cpp: '.cpp', cc: '.cpp', cxx: '.cpp', hpp: '.hpp',
  java: '.java', kt: '.kt', swift: '.swift', rb: '.rb', php: '.php',
  csv: '.csv', txt: '.txt', text: '.txt', diff: '.diff', patch: '.patch',
};

export function extensionForLang(lang, filename = '') {
  if (filename && /\.[A-Za-z0-9]{1,8}$/.test(filename)) return '';
  const key = String(lang || '').trim().toLowerCase();
  return EXT_MAP[key] || '.txt';
}

export function downloadText(filename, content, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyTextExact(text) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  const ta = document.createElement('textarea');
  ta.value = text;
  ta.style.cssText = 'position:fixed;left:-9999px;opacity:0';
  document.body.append(ta);
  ta.select();
  const ok = document.execCommand('copy');
  ta.remove();
  return ok;
}

// Strict DOM-based SVG sanitizer: strips <script>, <iframe>, <foreignObject>, <object>, <embed>,
// event-handler attributes (on*), and javascript:/data:text/html URIs.
const BLOCKED_SVG_TAGS = new Set(['script', 'iframe', 'object', 'embed', 'foreignobject', 'audio', 'video', 'link', 'meta']);
export function sanitizeSvg(rawSvg) {
  const parser = new DOMParser();
  const doc = parser.parseFromString(String(rawSvg || ''), 'image/svg+xml');
  if (doc.querySelector('parsererror')) return null;
  const root = doc.documentElement;
  if (!root || root.localName.toLowerCase() !== 'svg') return null;

  const walk = node => {
    for (const child of Array.from(node.children)) {
      const tag = child.localName.toLowerCase();
      if (BLOCKED_SVG_TAGS.has(tag)) {
        child.remove();
        continue;
      }
      for (const attr of Array.from(child.attributes)) {
        const name = attr.name.toLowerCase();
        const val = attr.value.trim();
        if (name.startsWith('on')) {
          child.removeAttribute(attr.name);
        } else if ((name === 'href' || name === 'xlink:href' || name === 'src') && /^(?:javascript:|data:text\/html|vbscript:)/i.test(val)) {
          child.removeAttribute(attr.name);
        }
      }
      walk(child);
    }
  };
  for (const attr of Array.from(root.attributes)) {
    if (attr.name.toLowerCase().startsWith('on')) root.removeAttribute(attr.name);
  }
  walk(root);
  return document.importNode(root, true);
}

// Offline Mermaid fallback SVG renderer for simple flowchart/graph specs when window.mermaid is absent.
function fallbackMermaidSvg(src) {
  const lines = String(src || '').split('\n').map(l => l.trim()).filter(l => l && !l.startsWith('%%'));
  const nodes = new Map();
  const edges = [];
  const labelOf = token => {
    const m = token.match(/^([A-Za-z0-9_]+)\s*(?:\[([^\]]+)\]|\(([^)]+)\)|\{([^}]+)\})?$/);
    if (!m) return null;
    const id = m[1];
    const text = (m[2] || m[3] || m[4] || id).replace(/^["']|["']$/g, '').trim();
    if (!nodes.has(id)) nodes.set(id, { id, text });
    else if (m[2] || m[3] || m[4]) nodes.get(id).text = text;
    return id;
  };
  for (const line of lines.slice(1)) {
    const em = line.match(/^([^\s-][^->]*?)\s*(?:-->|---|-\.->|==>)\s*(?:\|([^|]+)\|\s*)?(.+?);?$/);
    if (em) {
      const a = labelOf(em[1].trim());
      const b = labelOf(em[3].trim());
      if (a && b) edges.push({ from: a, to: b, label: (em[2] || '').trim() });
    }
  }
  const list = Array.from(nodes.values());
  if (!list.length) return null;
  const horiz = /LR|RL/.test(lines[0] || '');
  const boxW = 148, boxH = 42, gap = 46;
  const pad = 24;
  const w = horiz ? pad * 2 + list.length * boxW + (list.length - 1) * gap : Math.max(320, pad * 2 + boxW + 80);
  const h = horiz ? Math.max(120, pad * 2 + boxH + 30) : pad * 2 + list.length * boxH + (list.length - 1) * gap;
  const pos = new Map();
  list.forEach((n, idx) => {
    pos.set(n.id, horiz
      ? { x: pad + idx * (boxW + gap), y: Math.round((h - boxH) / 2) }
      : { x: Math.round((w - boxW) / 2), y: pad + idx * (boxH + gap) });
  });
  const escXml = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  const svgParts = [
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">`,
    '<defs><marker id="hx-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c9a227"/></marker></defs>',
  ];
  for (const e of edges) {
    const p1 = pos.get(e.from), p2 = pos.get(e.to);
    if (!p1 || !p2) continue;
    const x1 = horiz ? p1.x + boxW : p1.x + boxW / 2;
    const y1 = horiz ? p1.y + boxH / 2 : p1.y + boxH;
    const x2 = horiz ? p2.x : p2.x + boxW / 2;
    const y2 = horiz ? p2.y + boxH / 2 : p2.y;
    svgParts.push(`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#c9a227" stroke-width="1.6" marker-end="url(#hx-arr)"/>`);
    if (e.label) {
      svgParts.push(`<text x="${(x1 + x2) / 2}" y="${(y1 + y2) / 2 - 5}" text-anchor="middle" fill="#b0ac9a" font-family="IBM Plex Mono, monospace" font-size="11">${escXml(e.label)}</text>`);
    }
  }
  for (const n of list) {
    const p = pos.get(n.id);
    svgParts.push(`<rect x="${p.x}" y="${p.y}" width="${boxW}" height="${boxH}" fill="#17181b" stroke="#3ecfe0" stroke-width="1.4"/>`);
    svgParts.push(`<text x="${p.x + boxW / 2}" y="${p.y + boxH / 2 + 5}" text-anchor="middle" fill="#e9e6dd" font-family="IBM Plex Mono, monospace" font-size="12">${escXml(n.text.slice(0, 20))}</text>`);
  }
  svgParts.push('</svg>');
  return sanitizeSvg(svgParts.join(''));
}

export function isArtifactLang(lang, code) {
  const l = String(lang || '').trim().toLowerCase();
  if (l === 'html' || l === 'htm') return 'html';
  if (l === 'svg') return 'svg';
  if (l === 'mermaid' || l === 'mmd') return 'mermaid';
  if (!l && /^\s*<svg[\s>]/i.test(code || '')) return 'svg';
  return '';
}

function buildHtmlFrame(code) {
  const iframe = document.createElement('iframe');
  // Security boundary: NEVER allow-same-origin or allow-top-navigation.
  iframe.setAttribute('sandbox', 'allow-scripts allow-forms');
  iframe.setAttribute('referrerpolicy', 'no-referrer');
  iframe.setAttribute('title', 'Sandboxed HTML artifact preview');
  iframe.srcdoc = code;
  return iframe;
}

async function renderMermaidInto(host, code) {
  host.textContent = '';
  if (window.mermaid?.render) {
    try {
      const id = 'hx-mmd-' + Math.random().toString(36).slice(2, 9);
      const res = await window.mermaid.render(id, code);
      const svg = sanitizeSvg(res?.svg || res);
      if (svg) { host.append(svg); return; }
    } catch { /* fall through */ }
  }
  const fb = fallbackMermaidSvg(code);
  if (fb) host.append(fb);
  else {
    const note = document.createElement('div');
    note.style.cssText = 'font-family:var(--nx-mono);font-size:1rem;color:var(--nx-sepia);padding:.75rem;';
    note.textContent = 'Switch to Code to inspect this Mermaid diagram.';
    host.append(note);
  }
}

export function artifactSignature(idx, info) {
  if (!info || info.closed === false) return '';
  const kind = isArtifactLang(info.lang, info.code);
  if (!kind) return '';
  const raw = String(info.code || '');
  return `${idx}:${kind}:${raw.length}:${raw}`;
}

// Enhance every `.hx-code[data-code-idx]` inside `container` using the exact raw code array from `md(text, { blocks })`.
export function enhanceCodeBlocks(container, blocks, { streaming = false, preserved = null } = {}) {
  if (!container || !Array.isArray(blocks) || !blocks.length) return;
  const nodes = container.querySelectorAll('.hx-code[data-code-idx]');
  nodes.forEach(wrap => {
    const idx = Number(wrap.dataset.codeIdx);
    const info = blocks[idx];
    if (!info) return;
    if (wrap.dataset.enhanced === '1') return;

    const sig = artifactSignature(idx, info);
    if (sig && preserved && preserved.has(sig)) {
      const kept = preserved.get(sig);
      preserved.delete(sig);
      wrap.replaceWith(kept);
      return;
    }

    wrap.dataset.enhanced = '1';
    if (sig) wrap.dataset.artSig = sig;

    const raw = info.code;
    const lang = info.lang || '';
    const filename = info.filename || '';
    const artKind = isArtifactLang(lang, raw);
    const pre = wrap.querySelector('pre');

    const bar = document.createElement('div');
    bar.className = 'hx-code-bar';

    const langEl = document.createElement('span');
    langEl.className = 'hx-code-lang';
    langEl.textContent = lang || (artKind || 'text');
    bar.append(langEl);

    if (filename) {
      const fnEl = document.createElement('span');
      fnEl.className = 'hx-code-file';
      fnEl.textContent = filename;
      bar.append(fnEl);
    }

    const acts = document.createElement('div');
    acts.className = 'hx-code-acts';

    let previewHost = null;
    let showingPreview = false;
    let expanded = false;

    const btn = (label, cls, onClick) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'b sm ' + (cls || '');
      b.textContent = label;
      b.onclick = onClick;
      return b;
    };

    if (artKind) {
      previewHost = document.createElement('div');
      previewHost.className = 'hx-art-preview';
      previewHost.hidden = true;
      wrap.append(previewHost);

      const bPrev = btn('Preview', 'tog', () => setMode(true));
      const bCode = btn('Code', 'tog', () => setMode(false));
      const bExp = btn('Expand', '', () => {
        expanded = !expanded;
        previewHost.classList.toggle('expanded', expanded);
        bExp.textContent = expanded ? 'Shrink' : 'Expand';
      });
      bExp.hidden = true;

      const mountPreview = () => {
        if (previewHost.dataset.mounted === '1') return;
        previewHost.dataset.mounted = '1';
        previewHost.textContent = '';
        if (artKind === 'html') {
          previewHost.append(buildHtmlFrame(raw));
        } else if (artKind === 'svg') {
          const box = document.createElement('div');
          box.className = 'hx-art-svg';
          const svg = sanitizeSvg(raw);
          if (svg) box.append(svg);
          else box.textContent = 'Invalid or empty SVG.';
          previewHost.append(box);
        } else if (artKind === 'mermaid') {
          const box = document.createElement('div');
          box.className = 'hx-art-svg';
          previewHost.append(box);
          renderMermaidInto(box, raw);
        }
      };

      const setMode = prev => {
        showingPreview = !!prev;
        bPrev.setAttribute('aria-pressed', String(showingPreview));
        bCode.setAttribute('aria-pressed', String(!showingPreview));
        if (pre) pre.hidden = showingPreview;
        previewHost.hidden = !showingPreview;
        bExp.hidden = !showingPreview || artKind !== 'html';
        if (showingPreview) mountPreview();
      };

      acts.append(bPrev, bCode, bExp);
      // Auto-preview SVG, Mermaid, and HTML artifacts as soon as the block closes (including while streaming).
      const autoPreview = info.closed !== false;
      setMode(autoPreview);
    }

    const bWrap = btn('Wrap', 'tog', () => {
      const on = wrap.classList.toggle('wrap');
      bWrap.setAttribute('aria-pressed', String(on));
    });
    bWrap.setAttribute('aria-pressed', 'false');

    const bCopy = btn('Copy', '', async () => {
      await copyTextExact(raw);
      bCopy.textContent = 'Copied';
      setTimeout(() => { bCopy.textContent = 'Copy'; }, 1200);
    });

    const dlName = filename || `snippet-${idx + 1}${extensionForLang(lang, filename)}`;
    const bDl = btn('Download', '', () => {
      const mime = artKind === 'html' ? 'text/html;charset=utf-8'
        : artKind === 'svg' ? 'image/svg+xml;charset=utf-8'
        : 'text/plain;charset=utf-8';
      downloadText(dlName, raw, mime);
    });

    acts.append(bWrap, bCopy, bDl);
    bar.append(acts);
    wrap.prepend(bar);
  });
}
