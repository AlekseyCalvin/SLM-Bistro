// Sigils: each module speaks one glyph alphabet, and each section's sign stands for what the section does.
// hm = Hermetic (planets, elements, zodiac, Hebrew letters) · al = alchemy-symbols (operations, vessels)
// sb = Hermetic Spellbook (bold woodcut sigils). Fonts are subset by packaging/build_web_fonts.py.
import { h } from './core.js';
import { NLA_RAIL } from './instruments.js';

const M = {
  bistro: { f: 'hm', s: {   // planets and elements
    Model: ['1', 'Sol'], Prompt: ['3', 'Mercury · messenger'], Sampling: ['2', 'Luna · chance'],
    Decoding: ['7', 'Saturn · limit'], Speed: ['5', 'Mars · force'], Quantize: ['P', 'Salt · fixing'],
    Adapters: ['4', 'Venus · union'], GGUF: ['Y', 'Crucible'], Tools: ['8', 'Uranus · invention'],
    Guided: ['Q', 'Sulphur · form'], Retrieval: ['9', 'Neptune · the depths'], Memory: ['V', 'Hour'],
    Export: ['M', 'Air · rising'], Steering: ['ª', 'Sagittarius · aim'],
  }, pool: '6BONRQZD0' },
  atelier: { f: 'al', s: {  // operations of the work
    Data: ['m', 'Bath · flowing matter'], Template: ['O', 'Funnel · shaping'],
    Evaluation: ['\ue012', 'Balance · weighing'], 'Own data': ['}', 'Drop · tincture'], Adapter: ['o', 'Amalgam · joining'],
    GPart: ['\ue007', 'Three principles'], Optimizer: ['z', 'Circulation'], Extras: ['\ue001', 'Sal ammoniac'],
    Checkpoints: ['\ue01a', 'Fixed point'], Predict: ['S', 'Fork · decision'], Arena: ['\ue000', 'Contest'],
    Samples: ['B', 'Specimens'], MLX: ['h', 'Aurum'],
  }, pool: 'XUTaw\ue01b\ue009\ue013d' },
  sae: { f: 'sb', s: {      // woodcut sigils
    Load: ['0', 'Vessel'], Corpus: ['m', 'Sparks'], Features: ['u', 'Star · atoms'], Compare: ['H', 'Balance'],
    SAR: ['6', 'Three · coalitions'], Probe: ['7', 'Quill'], Atlas: ['z', 'Compass'], Train: ['n', 'Lightning'],
  }, pool: 'qFr9XCRkfeg' },
  manifolds: { f: 'hm', s: {  // the zodiac: orbits and cycles
    Concept: ['¡', 'Aries · beginning'], Concepts: ['£', 'Gemini · many'], Behaviour: ['∞', 'Leo · act'],
    Steer: ['ª', 'Sagittarius · aim'], SAE: ['§', 'Virgo · discernment'], Discover: ['–', 'Aquarius · currents'],
    Layers: ['¶', 'Libra · strata'],
  }, pool: '™•º≠¢' },
  nla: { f: 'al', s: Object.fromEntries(Object.entries(NLA_RAIL).map(([k, c]) => [k[0].toUpperCase() + k.slice(1), [c, '']]).concat([['Context', [NLA_RAIL.oracle, '']], ['Question', [NLA_RAIL.oracle, '']], ['Compare texts', [NLA_RAIL.read, '']], ['Read sampling', [NLA_RAIL.read, '']]])), pool: 'XUTaw' },
  manager: { f: 'al', s: {  // vessels and instruments
    Library: ['.', 'Tablet'], Storage: ['d', 'Vessel'], Cache: ['v', 'Brick · stored'], Server: ['!', 'Radiant star'],
    Skills: ['*', 'Tree'], MCP: ['n', 'Conjunction'], Compute: ['e', 'Athanor · furnace'],
    Lifecycle: ['K', 'Arc of the moon'], Sources: ['[', 'Crown · authorities'],
  }, pool: 'XUT\ue01b\ue009\ue013w' },
};

// a section the table does not name takes the module's next unused sign, so no two rail items repeat
export function sectionSigil(mod, title, used) {
  const m = M[mod] || M.manager;
  let [c, name] = m.s[title] || [];
  if (!c || used.has(c) && mod !== 'nla') { c = [...m.pool].find(x => !used.has(x)) || '·'; name = ''; }
  used.add(c);
  return { f: m.f, c, name };
}

export const glyph = (f, c, cls = '') => h('span', { class: `sg sg-${f} ${cls}`.trim(), 'aria-hidden': 'true' }, c);

export const DIALOG = {
  'nx-model-dialog': ['hm', '1'], 'nx-discovery-dialog': ['hm', '9'], 'nx-monitor-dialog': ['hm', '2'],
  'nx-quant-delete-dialog': ['hm', 'P'], 'nx-dataset-dialog': ['al', 'm'],
  'nx-course-dialog': ['hm', '6'], 'nx-agents': ['sb', 'q'],
};

// agent marks: Spellbook sigils, each a planet, element or instrument
export const AGENT_MARKS = ['q', 'F', 'r', '9', 'X', 'C', 'u', 'R', '6', 'k', 'f', 'z', 'n', '7', 'e', 'g'];
