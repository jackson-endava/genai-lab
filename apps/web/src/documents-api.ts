import { eventStream, request } from './api';
import type { Problem, RunStatus, Span } from './api';
import type { ChunkMode } from './retrieval-api';

const DOCUMENTS = '/api/documents';
const RUNS = `${DOCUMENTS}/sync-runs`;

export type Source = {
  document_id: string;
  name: string;
  source: 'upload' | 'folder';
  scope: 'local';
  state: 'ready' | 'failed' | 'deleted';
  active_version_id: string | null;
  deletion_reason: 'requested' | 'missing' | null;
  updated_at: string;
};
export type Version = {
  version_id: string;
  version: number;
  sha256: string;
  size_bytes: number;
  parser_version: string;
  state: 'parsed' | 'failed';
  text_sha256: string | null;
  text_characters: number | null;
  page_count: number | null;
  problem: Problem | null;
  created_at: string;
};
export type History = { document: Source; versions: Version[] };
export type Job = {
  run_id: string;
  trace_id: string;
  request_id: string;
  status: RunStatus | 'queued';
  operation: 'upload' | 'scan' | 'delete' | 'reindex' | 'rechunk' | 'flush';
  started_at: string;
  processing_at: string | null;
  ended_at: string | null;
  retry_of: string | null;
  config_snapshot: { trigger: 'manual' | 'watch' | 'retry'; parsers: Record<string, string> };
};
export type DocumentEvent = Omit<Span, 'stage' | 'usage' | 'retrieval'> & {
  stage: 'queue' | 'workflow' | 'scan' | 'detect' | 'parse' | 'chunk' | 'embed' | 'stage_index' | 'verify_index'
    | 'activate' | 'reconcile' | 'tombstone' | 'index_cleanup';
  document_id: string | null;
  before_version_id: string | null;
  after_version_id: string | null;
  attempted_version_id: string | null;
  outcome: string | null;
  counts: Record<string, number> | null;
  metadata?: {
    source: Source['source'];
    sha256: string | null;
    previous_sha256: string | null;
    size_bytes: number | null;
    parser_version: string | null;
    page_count: number | null;
    text_characters: number | null;
    inbox_entries: number | null;
    index_ids?: string[] | null;
    indexed_chunks?: number | null;
    embedding_model?: string | null;
    embedding_digest?: string | null;
    vector_dimension?: number | null;
  } | null;
};

export async function sources(includeDeleted: boolean, signal: AbortSignal): Promise<Source[]> {
  return (await request(`${DOCUMENTS}?include_deleted=${includeDeleted}`, { signal })).json();
}

export async function jobs(signal: AbortSignal): Promise<Job[]> {
  return (await request(RUNS, { signal })).json();
}

export async function job(runId: string, signal: AbortSignal): Promise<Job> {
  return (await request(`${RUNS}/${encodeURIComponent(runId)}`, { signal })).json();
}

export async function history(documentId: string, signal: AbortSignal): Promise<History> {
  return (await request(`${DOCUMENTS}/${encodeURIComponent(documentId)}/versions`, { signal })).json();
}

export function artifactUrl(documentId: string, versionId: string, kind: 'raw' | 'text') {
  return `${DOCUMENTS}/${encodeURIComponent(documentId)}/versions/${encodeURIComponent(versionId)}/artifact?kind=${kind}`;
}

export function sourceUrl(documentId: string, versionId: string, offsets?: { start_offset: number; end_offset: number }) {
  const params = new URLSearchParams({ document: documentId, version: versionId });
  if (offsets) { params.set('start', String(offsets.start_offset)); params.set('end', String(offsets.end_offset)); }
  return `/knowledge-base?${params}`;
}

async function action(path: string, method: 'POST' | 'DELETE', key: string, file?: File): Promise<Job> {
  const headers: Record<string, string> = { 'Idempotency-Key': key };
  if (file) headers['Content-Type'] = 'application/octet-stream';
  return (await request(path, { method, headers, body: file })).json();
}

export function upload(file: File, key: string) {
  return action(`${DOCUMENTS}/upload?filename=${encodeURIComponent(file.name)}`, 'POST', key, file);
}
export function scan(key: string) { return action(`${DOCUMENTS}/sync`, 'POST', key); }
export function remove(documentId: string, key: string) { return action(`${DOCUMENTS}/${encodeURIComponent(documentId)}`, 'DELETE', key); }
export function reindex(documentId: string, key: string) { return action(`${DOCUMENTS}/${encodeURIComponent(documentId)}/reindex`, 'POST', key); }
export function retry(runId: string, key: string) { return action(`${RUNS}/${encodeURIComponent(runId)}/retry`, 'POST', key); }

async function maintenance(path: string, key: string, body: object): Promise<Job> {
  return (await request(`${DOCUMENTS}/${path}`, { method: 'POST',
    headers: { 'Idempotency-Key': key, 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();
}

export function rechunk(mode: ChunkMode, key: string) { return maintenance('rechunk', key, { mode, confirm: true }); }
export function flush(confirmation: string, key: string) { return maintenance('flush', key, { confirmation }); }

export function follow(jobId: string, onSpan: (span: DocumentEvent) => void, signal: AbortSignal) {
  return eventStream(`${RUNS}/${encodeURIComponent(jobId)}/events`, (event, data) => {
    if (event === 'span') onSpan(JSON.parse(data) as DocumentEvent);
    if (event === 'problem') throw new Error((JSON.parse(data) as Problem).message);
  }, { signal });
}