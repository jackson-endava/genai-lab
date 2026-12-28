import { request } from './api';
import type { Citation, SearchOptions } from './retrieval-api';

export type CacheLineage = {
  instance_id: string; scope: 'local'; access: string; policy: string; context: string; route: string;
  prompt_version_id: string | null; system_prompt_version_id?: string | null;
  model: { name: string; digest: string }; model_device: string; max_tokens: number;
  retrieval: SearchOptions | null; embedding: { name: string; digest: string } | null; embedding_device: string | null;
  reranker: { name: string; digest: string } | null; grounding_version: string | null; retrieval_version: string | null;
  indexes: Record<string, string>; revisions: Record<string, number>; equivalence_version: string;
};
export type CacheEntry = {
  entry_id: string; exact_key: string; namespace: string; origin_run_id: string; created_at: string; expires_at: string;
  generation_ms: number; lineage: CacheLineage;
};
export type CacheDecision = {
  verdict: 'exact_hit' | 'semantic_hit' | 'miss' | 'bypassed'; reason: string; namespace: string | null; exact_key: string | null;
  candidates: { entry_id: string; similarity: number | null; verdict: string; mismatches: string[]; remaining_seconds: number | null }[];
  entry: CacheEntry | null;
};
type Invalidation = { sequence: number; namespace: string; revision: number; reason: string; occurred_at: string; origin_run_id?: string | null };
export type CacheStats = {
  enabled: boolean; ttl_seconds: number; minimum_similarity: number; capacity: number; saved_generation_ms: number;
  exact_hits: number; semantic_hits: number; misses: number; bypasses: number; entries: CacheEntry[]; invalidations: Invalidation[];
  recent: { run_id: string; timestamp: string; duration_ms: number | null; decision: CacheDecision }[]; error: string | null;
};
export type CacheProbe = { query: string; model?: string; max_tokens?: number; retrieval?: Partial<SearchOptions> };
export type CacheAudit = {
  hits: number; false_hits: number; false_hit_rate: number | null;
  cases: { expected_reuse: boolean; reused: boolean; correct: boolean; decision: CacheDecision }[];
};

const base = '/api/cache';

async function post<Result>(path: string, body: object, signal?: AbortSignal, key?: string): Promise<Result> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (key) headers['Idempotency-Key'] = key;
  return (await request(`${base}${path}`, { method: 'POST', headers, body: JSON.stringify(body), signal })).json();
}

export async function cacheStats(signal: AbortSignal): Promise<CacheStats> { return (await request(`${base}/stats`, { signal })).json(); }
export function cacheLookup(body: CacheProbe, signal: AbortSignal) {
  return post<CacheDecision & { answer: string | null; citations: Citation[] }>('/lookup', body, signal);
}
export function auditCache(cases: (CacheProbe & { expected_reuse: boolean })[], signal: AbortSignal) {
  return post<CacheAudit>('/audit', { cases }, signal);
}
export function invalidateCache(namespace: string, key: string, signal: AbortSignal) {
  return post<Invalidation>('/invalidate', { namespace, confirm: true }, signal, key);
}

function remove(path: string, signal: AbortSignal) {
  return request(`${base}${path}`, { method: 'DELETE', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ confirm: true }), signal });
}

export async function deleteCacheEntry(identifier: string, signal: AbortSignal): Promise<{ semantic_cleanup_complete: boolean }> {
  return (await remove(`/entries/${encodeURIComponent(identifier)}`, signal)).json();
}

export async function hideCacheInvalidation(sequence: number, signal: AbortSignal) {
  await remove(`/invalidations/${sequence}`, signal);
}