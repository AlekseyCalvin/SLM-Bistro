// Pure model-browser data helpers. No DOM or application state: the picker and its tests share these rules.
export const SIZE_BUCKETS = [
  ['all', 'Any size', 0, Infinity],
  ['lt0.5', 'Under 0.5B', 0, 0.5e9],
  ['0.5-2', '0.5 – 2B', 0.5e9, 2e9],
  ['2-8', '2 – 8B', 2e9, 8e9],
  ['8-20', '8 – 20B', 8e9, 20e9],
  ['20+', '20B and above', 20e9, Infinity],
];

export const SOURCE_LABELS = {
  all: 'All sources',
  recent: 'Loaded and recent',
  local: 'Local library',
  cached: 'Cached checkpoints',
  quantized: 'Quantized copies',
  hub: 'Hugging Face Hub',
  openrouter: 'OpenRouter',
  remote: 'Remote machines',
};

const HASH = /^[0-9a-f]{40}$/i;
const FAMILIES = [
  ['qwen', /qwen/i], ['llama', /llama/i], ['gemma', /gemma/i], ['smollm', /smollm/i],
  ['mistral', /mistral|mixtral/i], ['mamba', /mamba/i], ['rwkv', /rwkv/i], ['falcon', /falcon/i],
  ['lfm', /lfm|liquid/i], ['phi', /phi[-_ ]?\d|microsoft\/phi/i], ['gpt', /(^|[/_-])gpt[-_ ]?\d|gpt2|gpt-neo/i],
  ['zarya', /zarya/i], ['aurora', /aurora/i], ['axiom', /axiom/i], ['poet', /poet/i],
  ['whisper', /whisper/i], ['bge', /bge/i], ['sentence-transformers', /sentence-transformer|all-minilm/i],
];

export function inferFamily(...values) {
  const text = values.filter(Boolean).join(' ');
  return FAMILIES.find(([, re]) => re.test(text))?.[0] || 'other';
}

export function inferModality(item = {}) {
  const text = [item.id, item.name, item.family, item.task, ...(item.tags || [])].filter(Boolean).join(' ').toLowerCase();
  if (/embed|rerank|feature-extraction|sentence-transformer/.test(text)) return 'embeddings';
  if (/whisper|speech|audio|tts|text-to-speech|voice/.test(text)) return 'audio';
  if (/vision|vlm|image|multimodal|florence|moondream|siglip|flux/.test(text)) return 'vision';
  return 'text';
}

export function inferCapabilities(item = {}) {
  const text = [item.id, item.name, item.family, item.task, ...(item.tags || [])].filter(Boolean).join(' ').toLowerCase();
  const thinks = /think|reasoning|deepseek-r1|(^|[/_-])r1([_-]|$)|\bqwen3(?!.*(?:embed|tts|vl))/.test(text) ? true
    : /non-thinking|no-thinking|no_reason/.test(text) ? false : null;
  const tools = /tool|function-call|function_call|hermes|instruct|(^|[/_-])chat([_-]|$)|\bqwen[23]|\bllama[-_ ]?3|mistral|mixtral/.test(text) ? true : null;
  return { thinks, tools };
}

function finite(value) {
  if (value == null || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function firstBits(facts = {}) {
  for (const part of facts.composition || []) {
    const bit = (part.weight_formats || []).map(x => finite(x.bits)).find(x => x > 0);
    if (bit != null) return bit;
  }
  return null;
}

function runtimeTags(backends, runtime, format, library = '') {
  const values = [...(backends || []), runtime, format, library].filter(Boolean).join(' ').toLowerCase();
  const out = [];
  if (/mlx/.test(values)) out.push('mlx');
  if (/llama\.cpp|gguf/.test(values)) out.push('llama.cpp');
  if (/torch|mps|cuda|cpu|transformers/.test(values)) out.push('torch');
  if (/openrouter|remote|hosted/.test(values)) out.push('remote');
  return [...new Set(out)];
}

function revisionOf(row, facts, path, engineRevision = '') {
  const direct = row.revision || engineRevision || facts.revision;
  if (direct) return String(direct);
  const match = String(path || '').match(/snapshots\/([0-9a-f]{40})/i);
  return match?.[1] || '';
}

function nameOf(row, path = '') {
  const raw = row.name || String(row.id || '').split('/').pop() || String(path).split('/').filter(Boolean).pop() || 'Untitled checkpoint';
  return HASH.test(raw) ? String(row.id || '').split('/').pop() || raw.slice(0, 12) : raw;
}

function cacheDeletePath(path = '') {
  const at = path.indexOf('/snapshots/');
  return at >= 0 ? path.slice(0, at) : path;
}

export function normalizeLocalItem(row = {}, engine = {}) {
  const facts = row.facts || engine.facts || {};
  const precision = engine.stored_precision || facts.quantization || {};
  const scheme = precision.scheme || '';
  const format = precision.format || (scheme && scheme !== 'unknown' ? scheme : row.format || facts.format || 'unknown');
  const bits = finite(precision.bits) ?? firstBits(facts);
  const quantized = Boolean(precision.quantized || (bits != null && bits > 0 && bits < 16) || (scheme && scheme !== 'unknown' && !/^(?:bf?16|fp(?:16|32)|f(?:16|32))$/i.test(scheme)));
  const path = engine.path || row.path || '';
  const id = engine.id || row.id || path;
  const sourceGroup = row.source === 'legacy-cache' || engine.source === 'legacy-cache' ? 'cached'
    : /(^|\/)quantized(\/|$)/.test(path) ? 'quantized' : 'local';
  const item = {
    ...row,
    ...engine,
    id,
    key: path || id,
    name: nameOf(row, path),
    path,
    local: true,
    sourceGroup,
    sourceLabel: sourceGroup === 'cached' ? 'Cache' : sourceGroup === 'quantized' ? 'Quantized copy' : 'Local library',
    family: engine.family || inferFamily(id, row.name, path),
    parameters: finite(engine.parameters) ?? finite(facts.parameters) ?? null,
    context: finite(engine.context) ?? finite(facts.context_length) ?? null,
    format,
    bits,
    quantized,
    size_on_disk: finite(engine.size_on_disk) ?? finite(row.size_on_disk) ?? null,
    download_bytes: finite(row.size_bytes) ?? finite(facts.size_bytes) ?? null,
    weight_bytes: finite(facts.weight_bytes) ?? null,
    runtime: runtimeTags(engine.backends, facts.runtime, format),
    runtimeLabel: (engine.backends || []).map(b => ({ mlx: 'MLX', 'mlx-vlm': 'MLX VLM', 'llama.cpp': 'llama.cpp', 'torch-mps': 'torch GPU', 'torch-cuda': 'torch GPU', 'torch-cpu': 'torch CPU' }[b] || b)).join(', ') || facts.runtime || 'Runtime detected at load',
    fits: facts.fits || row.fits || null,
    loaded: Boolean(engine.loaded),
    last_used: finite(engine.last_used) ?? finite(row.last_used) ?? 0,
    revision: revisionOf(row, facts, path, engine.revision),
    saved_copies: engine.saved_copies || row.saved_copies || [],
    gguf_files: engine.gguf_files || facts.variants || [],
    files: facts.files || row.files || [],
    tags: row.tags || facts.tags || [],
    task: row.task || facts.task || '',
    location: row.root || path,
    delete_path: sourceGroup === 'cached' ? cacheDeletePath(path) : path,
    error: row.error || facts.error || '',
  };
  item.modality = inferModality(item);
  item.capabilities = inferCapabilities(item);
  return item;
}

export function normalizeHubItem(row = {}) {
  const quantization = row.quantization || null;
  const format = row.format || row.formats?.[0] || 'unknown';
  const item = {
    ...row,
    key: row.id,
    name: row.name || String(row.id || '').split('/').pop() || 'Untitled checkpoint',
    local: false,
    sourceGroup: 'hub',
    sourceLabel: 'Hugging Face Hub',
    family: inferFamily(row.id, row.name, ...(row.tags || [])),
    parameters: finite(row.parameters),
    context: finite(row.context),
    format,
    bits: finite(quantization?.bits) ?? finite(row.dtype_bits),
    quantized: Boolean(quantization && quantization.scheme !== 'unknown' && (quantization.bits == null || quantization.bits < 16)),
    size_on_disk: null,
    download_bytes: finite(row.size_bytes) ?? finite(row.estimated_bytes),
    size_estimated: finite(row.size_bytes) == null && finite(row.estimated_bytes) != null,
    relation: row.relation || '',
    created: row.created || '',
    runtime: /gguf/i.test(format) ? ['llama.cpp'] : /mlx/i.test(`${format} ${row.library || ''}`) ? ['mlx'] : ['mlx', 'torch'],
    runtimeLabel: /mlx/i.test(`${format} ${row.library || ''}`) ? 'MLX' : /gguf/i.test(format) ? 'llama.cpp' : 'MLX / torch',
    fits: row.fits || null,
    loaded: false,
    last_used: 0,
    revision: row.revision || row.sha || '',
    saved_copies: [],
    files: row.files || [],
    location: row.author ? `huggingface.co/${row.author}` : 'huggingface.co',
    path: '',
    delete_path: '',
  };
  item.modality = inferModality(item);
  item.capabilities = inferCapabilities(item);
  return item;
}

export function normalizeRemoteId(value) {
  const id = String(value || '').trim();
  const provider = id.includes(':') ? id.slice(0, id.indexOf(':')) : 'remote';
  return {
    id, key: id, name: id.slice(id.indexOf(':') + 1), local: false, remoteModel: true,
    sourceGroup: 'remote-model', sourceLabel: 'Remote model', family: provider,
    parameters: null, context: null, format: 'Hosted API', bits: null, quantized: false,
    size_on_disk: null, download_bytes: null, runtime: ['remote'], runtimeLabel: provider,
    fits: { status: 'remote', basis: 'Runs at the provider; local memory fit does not apply.' },
    loaded: false, last_used: 0, revision: '', saved_copies: [], files: [], location: provider,
    modality: 'text', capabilities: { thinks: null, tools: null },
  };
}

export function normalizeMachine(row = {}, offer = false) {
  const hardware = row.hardware || {};
  const provider = row.provider || (row.target || '').split(':')[0] || 'remote';
  const gpu = hardware.gpu || row.device || row.gpu || 'Remote compute';
  const deviceBytes = finite(hardware.device_total_bytes);
  const memoryGb = finite(hardware.memory_gb);
  const memory = deviceBytes ?? (memoryGb != null ? memoryGb * 2 ** 30 : null);
  return {
    ...row,
    key: `${offer ? 'offer' : 'session'}:${row.id || row.target || row.name}`,
    name: row.name || row.target || provider,
    local: false, machine: true, offer,
    sourceGroup: 'remote', sourceLabel: offer ? 'Remote offer' : 'Remote machine',
    family: provider, parameters: finite(hardware.cpu_count), context: null,
    format: gpu, bits: null, quantized: false, size_on_disk: null, memory_bytes: memory,
    runtime: ['remote'], runtimeLabel: row.target || provider,
    fits: { status: 'remote', basis: 'Remote memory and accelerators are provisioned by the provider.' },
    loaded: row.state === 'ready' || row.state === 'running', last_used: finite(row.ended) || finite(row.started) || 0,
    revision: '', saved_copies: [], files: [], location: row.target || provider,
    modality: 'text', capabilities: { thinks: null, tools: null },
  };
}

export function itemKey(item) {
  return item?.key || item?.path || item?.id || '';
}

export function searchText(item) {
  return [item.name, item.id, item.path, item.family, item.format, item.location, item.task,
    item.runtimeLabel, item.modality, ...(item.tags || []),
    item.capabilities?.thinks ? 'thinking reasoning' : '', item.capabilities?.tools ? 'tools function calling' : '']
    .filter(Boolean).join(' ').toLowerCase();
}

export function matchesFilters(item, filters = {}) {
  const source = filters.source || 'all';
  if (source !== 'all') {
    if (source === 'recent' && !item.loaded && !item.last_used) return false;
    if (['local', 'cached', 'quantized', 'hub', 'remote'].includes(source) && item.sourceGroup !== source) return false;
  }
  const query = String(filters.query || '').trim().toLowerCase();
  if (query && !searchText(item).includes(query)) return false;

  const runtime = filters.runtime || 'all';
  if (runtime !== 'all' && !(item.runtime || []).includes(runtime)) return false;

  const bucket = SIZE_BUCKETS.find(([key]) => key === (filters.size || 'all')) || SIZE_BUCKETS[0];
  if (bucket[0] !== 'all') {
    if (item.parameters == null || item.parameters < bucket[2] || item.parameters >= bucket[3]) return false;
  }

  const format = filters.format || 'all';
  if (format !== 'all') {
    const hay = [item.format, item.bits != null ? `${item.bits}bit` : '', item.quantized ? 'quantized' : 'unquantized',
      ...(item.gguf_files || []).map(f => typeof f === 'string' ? f : f.name || '')].filter(Boolean).join(' ').toLowerCase();
    if (!hay.includes(format.toLowerCase())) return false;
  }

  const modality = filters.modality || 'all';
  if (modality !== 'all' && item.modality !== modality) return false;
  for (const key of ['thinks', 'tools']) {
    const wanted = filters[key] || 'all';
    if (wanted === 'all') continue;
    const actual = item.capabilities?.[key];
    if (wanted === 'unknown' ? actual != null : actual !== (wanted === 'yes')) return false;
  }
  const fit = filters.fits || 'all';
  if (fit !== 'all' && (item.fits?.status || 'unknown') !== fit) return false;
  return true;
}

export function sortItems(items, sort = 'recent') {
  const out = [...items];
  if (sort === 'name') out.sort((a, b) => String(a.name || '').localeCompare(String(b.name || '')));
  else if (sort === 'size') out.sort((a, b) => (b.size_on_disk ?? b.download_bytes ?? b.memory_bytes ?? 0) - (a.size_on_disk ?? a.download_bytes ?? a.memory_bytes ?? 0));
  else if (sort === 'parameters') out.sort((a, b) => (b.parameters || 0) - (a.parameters || 0));
  else out.sort((a, b) => (Number(b.loaded) - Number(a.loaded)) || (b.last_used || 0) - (a.last_used || 0) || String(a.name || '').localeCompare(String(b.name || '')));
  return out;
}

export function recentItems(items, limit = 12) {
  return sortItems(items.filter(x => x.loaded || x.last_used), 'recent').slice(0, limit);
}
