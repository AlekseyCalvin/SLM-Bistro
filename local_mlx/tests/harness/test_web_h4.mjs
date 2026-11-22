// Node.js verification for H4 frontend modules (md.js, artifacts.js, talk.js, agents.js, harness.css).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB = path.resolve(__dirname, '../../bistro_local/web');

// 1. Test extension mapping and artifact detection from artifacts.js directly.
const { extensionForLang, isArtifactLang } = await import(path.join(WEB, 'js/artifacts.js'));
assert.equal(extensionForLang('py'), '.py');
assert.equal(extensionForLang('html'), '.html');
assert.equal(extensionForLang('svg'), '.svg');
assert.equal(extensionForLang('mermaid'), '.mmd');
assert.equal(extensionForLang('bash'), '.sh');
assert.equal(extensionForLang('tsx'), '.tsx');
assert.equal(extensionForLang('html', 'scene.html'), '');
assert.equal(isArtifactLang('html', '<div>hi</div>'), 'html');
assert.equal(isArtifactLang('svg', '<svg></svg>'), 'svg');
assert.equal(isArtifactLang('mermaid', 'flowchart LR\nA-->B'), 'mermaid');
assert.equal(isArtifactLang('', '<svg viewBox="0 0 10 10"></svg>'), 'svg');
assert.equal(isArtifactLang('python', 'print(1)'), '');

// 2. Test md.js raw code-block preservation & unfenced HTML/SVG detection.
const mdSrc = fs.readFileSync(path.join(WEB, 'js/md.js'), 'utf8');
assert.ok(mdSrc.includes('Array.isArray(o.blocks)'), 'md.js must collect raw code blocks for artifacts.js');
assert.ok(mdSrc.includes('findUnfencedStart'), 'md.js must detect unfenced HTML documents and top-level SVG');
assert.ok(mdSrc.includes('findSvgCloseIndex'), 'md.js must track SVG nesting to closing </svg>');
// Verify our fence parser regex preserves filename and exact raw lines.
const sampleHtml = '<!doctype html>\n<html lang="en">\n<head><meta charset="utf-8"></head>\n<body><h1>Keep boilerplate</h1></body>\n</html>';
const fenceLines = ('```html scene.html\n' + sampleHtml + '\n```').split('\n');
const m = fenceLines[0].match(/^\s*(```+|~~~+)\s*([^\n]*)$/);
assert.ok(m, 'fence header matches');
const parts = m[2].trim().split(/\s+/);
assert.equal(parts[0], 'html');
assert.equal(parts.slice(1).join(' '), 'scene.html');

// 3. Static safety, aesthetic & contract audits across H4/H5 files.
const artifactsSrc = fs.readFileSync(path.join(WEB, 'js/artifacts.js'), 'utf8');
assert.ok(artifactsSrc.includes("iframe.setAttribute('sandbox', 'allow-scripts allow-forms')"), 'HTML iframe must use allow-scripts allow-forms');
assert.ok(!/sandbox['",\s=]+[^'"]*allow-same-origin/.test(artifactsSrc), 'HTML iframe must NEVER use allow-same-origin');
assert.ok(artifactsSrc.includes('BLOCKED_SVG_TAGS'), 'SVG sanitizer must block dangerous tags');
assert.ok(artifactsSrc.includes("name.startsWith('on')"), 'SVG sanitizer must strip event handlers');
assert.ok(artifactsSrc.includes('const autoPreview = info.closed !== false;'), 'Closed artifacts auto-preview during streaming too');
assert.ok(artifactsSrc.includes('export function artifactSignature('), 'artifacts.js preserves mounted closed previews during streaming');

const talkSrc = fs.readFileSync(path.join(WEB, 'js/talk.js'), 'utf8');
assert.ok(talkSrc.includes('export function mountConversation('), 'talk.js must export mountConversation');
assert.ok(talkSrc.includes('mountTalkList'), 'talk.js must re-export mountTalkList');
assert.ok(!talkSrc.includes('hx-talk-btn') && !talkSrc.includes('talkPicker('), 'TALK picker popover must be removed from composer bar');
assert.ok(!/>CLEAR</i.test(talkSrc) && !/'CLEAR'/.test(talkSrc), 'No CLEAR button in talk.js');
assert.ok(!/\bnative\b/i.test(talkSrc.replace(/import .*from '\.\/native\.js';/, '')), 'Never use the word "native" in talk.js UI');
assert.ok(talkSrc.includes("ag ? ag.name : 'Agent'"), 'Agent button reads Agent when none chosen');
assert.ok(talkSrc.includes('hx-think-eye'), 'Reasoning visibility is an eye toggle at end of THINK segment');
assert.ok(talkSrc.includes('sendStopBtn'), 'SEND and STOP share one button slot');
assert.ok(talkSrc.includes("UI.openSection('bistro', 'n-tools')"), 'TOOLS chip opens rail TOOLS section instead of second popover');
assert.ok(!talkSrc.includes('hx-tools-pop'), 'No duplicate tools popover in talk.js');
assert.ok(talkSrc.includes('adaptComposerToModel') && talkSrc.includes('engine.facts'), 'Composer adapts to model facts');
assert.ok(talkSrc.includes('applySettings') && talkSrc.includes('bistro:apply-settings'), 'Opening talk & Use these settings call apply(snapshot)');
assert.ok(talkSrc.includes("ev.type === 'candidates'") && talkSrc.includes('bistro:candidates'), 'talk.js passes candidates events to sampler lens');
assert.ok(talkSrc.includes('hx-mc-state') && talkSrc.includes('buildEmptyStarters') && talkSrc.includes('fillComposerFromStarter'), 'Empty view is the state-first model menu card with non-sending starters');
assert.ok(talkSrc.includes("'Fork from here'"), 'Messages support named Fork from here');

const tlSrc = fs.readFileSync(path.join(WEB, 'js/talk_list.js'), 'utf8');
assert.ok(tlSrc.includes('export function mountTalkList('), 'talk_list.js must export mountTalkList');
assert.ok(tlSrc.includes("'data-tiph'") && tlSrc.includes("'data-tipmd'"), 'talk rows expose dock hover attributes');
assert.ok(tlSrc.includes('Use these settings'), 'talk row menu includes Use these settings');
assert.ok(tlSrc.includes('harness.sessions.restore') && tlSrc.includes('confirmDeleteRow'), 'talk delete confirms and supports 5s undo via restore');
assert.ok(tlSrc.includes('harness.sessions.move_course'), 'talk row menu supports moving a talk into a Course later');
assert.ok(tlSrc.includes('hx-tl-dot') && tlSrc.includes('STATUS_LABELS'), 'talk rows render lifecycle state mark');
assert.ok(tlSrc.includes("glyph('bloom', 'hx-tl-orn')") && tlSrc.includes("glyph('turn', 'orn-turn hx-tl-orn')"), 'H10: talk rows use glyph(bloom) for done and glyph(turn, orn-turn) for pending');
assert.ok(tlSrc.includes("orn: 'resume'") && tlSrc.includes("glyph('remove', 'hx-tl-del-orn')"), 'H10: row menu Fork uses resume phoenix and Delete confirmation uses remove raven');
assert.ok(talkSrc.includes('hx-mc-wm'), 'H10: empty view includes phenakistoscope watermark element');
assert.ok(tlSrc.includes('harness.courses.list'), 'talk list loads Courses from projects.py host RPC');
assert.ok(tlSrc.includes("e.key === 'F2'") && tlSrc.includes("e.key === 'ArrowDown'"), 'talk list supports Arrow keys + F2 rename');
assert.ok(!/\bnative\b/i.test(tlSrc), 'Never use the word "native" in talk_list.js UI');

// H11: storage_panel.js contract checks
const storageSrc = fs.readFileSync(path.join(WEB, 'js/storage_panel.js'), 'utf8');
assert.ok(storageSrc.includes('export function mountLibraryRoots('), 'H11: storage_panel.js must export mountLibraryRoots');
assert.ok(storageSrc.includes("'engine.storage_roots'") && storageSrc.includes("'engine.set_library_roots'") && storageSrc.includes("'engine.move_model'"), 'H11: calls Sol E7 RPCs');
assert.ok(storageSrc.includes('pickPaths') && storageSrc.includes("mode: 'folder'"), 'H11: reuses existing folder chooser pickPaths');
assert.ok(storageSrc.includes('Loaded — unload to move') && storageSrc.includes("'engine.unload'"), 'H11: loaded model cannot move and offers Unload');
assert.ok(storageSrc.includes("stage === 'verify'"), 'H11: renders verify stage');
assert.ok(storageSrc.includes('res.moved === true'), 'H11: only terminal result counts as moved');
assert.ok(storageSrc.includes('source is untouched') && storageSrc.includes('ctrl.abort()'), 'H11: stop cancels move and reports source untouched');
assert.ok(!/\bnative\b/i.test(storageSrc.replace(/import .*from '\.\/native\.js';/, '')), 'H11: never use the word "native" in storage_panel.js UI');
assert.ok(!/\b(?:macOS|Finder|APFS|exFAT)\b/i.test(storageSrc), 'H11: nothing platform-specific in storage_panel.js UI');
assert.ok(!/[\u{1F300}-\u{1FAFF}]/u.test(storageSrc + talkSrc + tlSrc), 'No emoji in H10/H11 JS');

const agentsSrc = fs.readFileSync(path.join(WEB, 'js/agents.js'), 'utf8');
assert.ok(agentsSrc.includes('export async function agentEditor('), 'agents.js must export rebuilt agentEditor');
assert.ok(!/calculator|current_time|get_weather/i.test(agentsSrc), 'No placeholder tools in agents.js');
assert.ok(agentsSrc.includes('Defining an agent is optional'), 'Agent editor notes defining an agent is optional');

const cssSrc = fs.readFileSync(path.join(WEB, 'harness.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');
assert.ok(!/backdrop-filter/i.test(cssSrc), 'No backdrop-filter on persistent harness surfaces');
assert.ok(!/background-attachment:\s*fixed/i.test(cssSrc), 'No background-attachment: fixed');
assert.ok(cssSrc.includes('/assets/logos/phenakistoscope.svg') && cssSrc.includes('hx-wm-spin 60s linear infinite'), 'H10: phenakistoscope watermark rotates once a minute');
assert.ok(cssSrc.includes('html.nx-calm .hx-mc-wm') && cssSrc.includes('html.nx-still .hx-mc-wm'), 'H10: watermark pauses under nx-calm and stops under nx-still');
assert.ok(!/Popelka|Propaganda|Myra Caps|--nx-poster/i.test(cssSrc + talkSrc + tlSrc), 'H10: no Popelka, Propaganda, or Myra Caps');
assert.ok(!/\.hx-mc-wm[^}]*filter:/i.test(cssSrc), 'H10: no CSS filters on watermark');
assert.ok(cssSrc.includes('.hx-lib-root') && cssSrc.includes('.hx-lib-gauge'), 'H11: styles under .hx-lib prefix in harness.css');
assert.ok(/@container\s+hx-comp\s*\(max-width:\s*640px\)/.test(cssSrc), 'Composer bar has container query at 640px');
const subMinFont = [...cssSrc.matchAll(/font-size:\s*([0-9]*\.?[0-9]+)rem/g)]
  .map(x => Number(x[1]))
  .filter(n => n < 0.9);
assert.deepEqual(subMinFont, [], `Found font-size below 0.9rem in harness.css: ${subMinFont}`);
const midSmallFonts = [...cssSrc.matchAll(/font-size:\s*([0-9]*\.?[0-9]+)rem/g)]
  .map(x => Number(x[1]))
  .filter(n => n > 0.9 && n < 1.0);
assert.deepEqual(midSmallFonts, [], `Found non-hairline font-size between 0.9rem and 1rem in harness.css: ${midSmallFonts}`);

const devHtml = fs.readFileSync(path.join(WEB, 'dev/talk.html'), 'utf8');
assert.ok(devHtml.includes('mountConversation'), 'dev/talk.html mounts conversation');

const skillsSrc = fs.readFileSync(path.join(WEB, 'js/skills_page.js'), 'utf8');
assert.ok(skillsSrc.includes('export function mountSkills('), 'skills_page.js must export mountSkills');
assert.ok(!/'Apply'|"Apply"/.test(skillsSrc), 'skills_page.js must have no Apply button');
assert.ok(!/\bnative\b/i.test(skillsSrc), 'Never use the word "native" in skills_page.js');
assert.ok(skillsSrc.includes('Allow script calls'), 'skills_page.js includes Allow script calls switch');
assert.ok(skillsSrc.includes('harness.skills.run_script') && skillsSrc.includes('onAsk:'), 'skills_page.js runs scripts via ctx.ask permission path');

console.log('H4_WEB_CHECKS_OK');
