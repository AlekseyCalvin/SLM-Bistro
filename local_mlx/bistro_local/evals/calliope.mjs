// Scans verse with Calliope-ts. argv[2] is the toolbox folder that holds node_modules/calliope-ts.
// stdin: {"texts": ["poem", …]}   stdout: {"version": "…", "poems": [[{text, meter, family, feet, scansion, certainty, note}, …], …]}
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { readFileSync } from 'node:fs';

const root = join(process.argv[2], 'node_modules', 'calliope-ts');
const log = console.log;
console.log = (...a) => console.error(...a);          // the library may print; stdout carries only the answer
const C = await import(pathToFileURL(join(root, 'dist', 'index.js')).href);
const version = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8')).version;
const input = JSON.parse(readFileSync(0, 'utf8'));
const poems = [];
for (const text of input.texts || []) {
  const rows = [];
  for (const stanza of await C.analyzeStanzas(String(text))) {
    for (const line of stanza) {
      const d = line.phonologicalScansion || {};
      const name = String(d.meter || '');
      rows.push({ text: line.text ?? line.line ?? line.original ?? '', meter: name, family: name.split(' ')[0] || '',
                  feet: d.footCount ?? 0, scansion: d.scansion || '', certainty: d.certainty ?? 0,
                  alone: d.standaloneMeter || '', note: d.rhythmNote || '' });
    }
  }
  poems.push(rows);
}
log(JSON.stringify({ version, poems }));
