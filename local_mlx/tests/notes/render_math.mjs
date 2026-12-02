// Validate every unique authored formula using the same bundled KaTeX as the page.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
const local = path.resolve(path.dirname(new URL(import.meta.url).pathname), '../..');
const assets = path.join(local, '.venv/lib/python3.12/site-packages/gradio/templates/frontend/assets');
// The page ships its own KaTeX in the lean vendor folder; Gradio's copy moves between
// releases and is absent in some environments. Prefer an explicit override, then the
// Gradio bundle when present, then the vendored page copy.
const gradio = fs.existsSync(assets)
  ? path.join(assets, fs.readdirSync(assets).find(x => /^katex-.*\.js$/.test(x)) || '')
  : '';
const katexFile = [process.env.BISTRO_NOTES_KATEX, gradio,
  path.join(local, 'bistro_local/lean/vendor/katex.js')].find(p => p && fs.existsSync(p));
if (!katexFile) throw new Error('No bundled KaTeX found; set BISTRO_NOTES_KATEX');
const katex = await import(pathToFileURL(katexFile));
const rows = JSON.parse(fs.readFileSync(path.join(local, 'bistro_local/web/notes.json'), 'utf8'));
const formulas = new Map();
for (const [key, row] of Object.entries(rows)) {
  for (const text of [row.core || '', row.md, row.typical, ...Object.values(row.options)]) {
    const prose = text.replace(/`[^`]*`/g, '');
    const pattern = /\$\$([\s\S]+?)\$\$|(?<![\\\w$])\$(?![\s$])([^$\n]*?[^\s\\$])\$(?!\d)/g;   // the page's rule (web/js/md.js)
    if (prose.replace(pattern, '').replace(/\\\$/g, '').replace(/\$(?=\d)/g, '').includes('$')) {   // $ before a digit is a price
      throw new Error(`Unmatched math delimiter in ${key}`);
    }
    for (const m of prose.matchAll(pattern)) {
      const tex = (m[1] || m[2]).trim();
      const display = m[1] !== undefined;
      const id = `${display}:${tex}`;
      if (!formulas.has(id)) formulas.set(id, { tex, key, display });
    }
  }
}
let failures = 0;
for (const { tex, key, display } of formulas.values()) {
  try { katex.renderToString(tex, { throwOnError: true, strict: 'error', displayMode: display }); }
  catch (e) { console.error(`FAIL ${key}: ${tex}: ${e.message}`); failures++; }
}
if (failures) process.exitCode = 1;
else console.log(`PASS ${formulas.size} unique formulas parsed by bundled KaTeX`);
