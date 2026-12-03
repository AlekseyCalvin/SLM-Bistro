// Generic per-turn OpenRouter receipt readout, mounted by the shared conversation surface.
import { h } from './core.js';

export function renderOpenRouterTurnUsage(usage = {}) {
  const runtime = usage.runtime || {};
  const generationId = runtime.generation_id || usage.generation_id;
  if (!generationId && runtime.backend !== 'openrouter' && usage.backend !== 'openrouter') return null;
  const parts = [];
  if (runtime.provider) parts.push(runtime.provider);
  if (runtime.cost != null) parts.push(`$${Number(runtime.cost).toFixed(6)}`);
  if (runtime.reasoning_tokens) parts.push(`${runtime.reasoning_tokens} reasoning tok`);
  if (runtime.cached_tokens) parts.push(`${runtime.cached_tokens} cached tok`);
  const box = h('span', { class: 'hx-or-usage' });
  if (parts.length) box.append(h('span', null, parts.join(' · ')));
  if (generationId) box.append(' ', h('a', {
    class: 'hx-or-usage-link', href: `https://openrouter.ai/activity?generation=${encodeURIComponent(generationId)}`,
    target: '_blank', rel: 'noopener noreferrer', 'data-note': 'bistro.openrouter-turn-receipt',
  }, 'Generation receipt'));
  return box;
}
