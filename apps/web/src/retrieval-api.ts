import { request } from './api';

export const chunkModes = { fixed: 'Fixed windows', semantic: 'Semantic', hierarchical: 'Parent-child' };
export type ChunkMode = keyof typeof chunkModes;
export type SearchOptions = {
  mode: ChunkMode;
  source: 'upload' | 'folder' | null;
  document_id: string | null;
  top_k: number;
  candidate_k: number;
  rerank: boolean;
  expand_parents: boolean;
};
export const searchDefaults: SearchOptions = {
  mode: 'hierarchical', source: null, document_id: null, top_k: 3, candidate_k: 12, rerank: false, expand_parents: true,
};
export type RetrievalSettings = {
  enabled: boolean;
  embedding_model: string | null;
  reranker_model: string | null;
  chunk_mode: ChunkMode | null;
  error: string | null;
};
export type Citation = {
  number: number;
  name: string;
  document_id: string;
  version_id: string;
  index_id: string;
  chunk_id: string;
  passage_id: string;
  page: number | null;
  section: string | null;
  start_offset: number;
  end_offset: number;
};
export type GroundedResult = { status: 'cited' | 'abstained'; citations: Citation[]; answer_kind?: 'generated' | 'source_excerpt' | null };
export type RankEvidence = {
  chunk_id: string;
  index_id: string;
  document_id: string;
  version_id: string;
  parent_id: string | null;
  page: number | null;
  dense_rank: number | null;
  dense_score: number | null;
  sparse_rank: number | null;
  sparse_score: number | null;
  fusion_rank: number;
  fusion_score: number;
  rerank_score: number | null;
  final_rank: number | null;
};
export type RetrievalEvidence = {
  config_version: string;
  embedding: { name: string; digest: string };
  dimension: number | null;
  index_ids: string[];
  reranker_model: string | null;
  reranker_revision?: string | null;
  timings_ms: Record<string, number>;
  candidates: RankEvidence[];
};
export type IndexInfo = {
  index_id: string;
  document_id: string;
  version_id: string;
  name: string;
  mode: ChunkMode;
  chunker_version: string;
  embedding_model: string;
  embedding_digest: string;
  dimension: number;
  chunk_count: number;
  parent_count: number;
};
export type IndexedSource = { document_id: string; name: string; source: 'upload' | 'folder' };
export type EmbeddingInventory = {
  schema_version: 1;
  indexes: (IndexInfo & { stored_vectors: number })[];
  next_offset: number | null;
};
export type Passage = {
  chunk_id: string;
  parent_id: string | null;
  page: number | null;
  section: string | null;
  start_offset: number;
  end_offset: number;
  token_estimate: number;
  text: string;
};
export type Candidate = RankEvidence & Passage & { name: string; source: 'upload' | 'folder'; parent: Passage | null };
export type SearchResult = Omit<RetrievalEvidence, 'candidates'> & {
  schema_version: 1; config: SearchOptions; candidates: Candidate[];
};
export type Comparison = { left: SearchResult; right: SearchResult };
export type ChunkPreview = { index: IndexInfo; chunks: Passage[]; total: number };

export async function retrievalSettings(signal?: AbortSignal): Promise<RetrievalSettings> {
  return (await request('/api/retrieval/settings', { signal })).json();
}

export async function indexes(signal: AbortSignal, documentId?: string): Promise<IndexInfo[]> {
  const search = documentId ? `?document_id=${encodeURIComponent(documentId)}` : '';
  return (await request(`/api/retrieval/indexes${search}`, { signal })).json();
}

export async function indexedSources(signal: AbortSignal): Promise<IndexedSource[]> {
  return (await request('/api/retrieval/sources', { signal })).json();
}

export async function embeddingInventory(offset: number, signal: AbortSignal): Promise<EmbeddingInventory> {
  return (await request(`/api/retrieval/inventory?offset=${offset}`, { signal })).json();
}

export function indexUrl(indexId: string) { return `/retrieval-lab?index=${encodeURIComponent(indexId)}`; }

export async function chunks(indexId: string, offset: number, signal: AbortSignal): Promise<ChunkPreview> {
  return (await request(`/api/retrieval/indexes/${encodeURIComponent(indexId)}/chunks?offset=${offset}`, { signal })).json();
}

async function submit(path: string, body: object, signal: AbortSignal) {
  return (await request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body), signal })).json();
}

export function search(query: string, options: SearchOptions, signal: AbortSignal): Promise<SearchResult> {
  return submit('/api/retrieval/search', { query, ...options }, signal);
}

export function compare(query: string, left: SearchOptions, right: SearchOptions, signal: AbortSignal): Promise<Comparison> {
  return submit('/api/retrieval/compare', { query, left, right }, signal);
}