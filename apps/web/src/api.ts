import { createParser } from 'eventsource-parser';
import type { CacheDecision } from './cache-api';
import type { PolicyDecision, PolicyStamp } from './policies-api';
import type { PromptUse } from './prompts-api';
import type { GroundedResult, RetrievalEvidence, SearchOptions } from './retrieval-api';

export type Provider = 'local' | 'api';
export type Model = {
  name: string;
  version: string | null;
  quantization: string | null;
  default_max_tokens?: number | null;
  min_output_tokens?: number;
  max_output_tokens?: number | null;
  max_grounded_output_tokens?: number | null;
  min_temperature?: number;
  max_temperature?: number;
  default_temperature?: number;
  loaded: boolean | null;
  placement: string | null;
  artifact_id?: string | null;
  label?: string | null;
};
export type Catalog = { provider: Provider; default_model: string; models: Model[] };
export type ModelRole = 'chat' | 'embedding' | 'reranker';
export type LocalModelGroup = { configured_model: string | null; models: Model[]; error: string | null };
type LocalReranker = { name: string; backend: 'ollama'; available: boolean; enabled: boolean; loaded: boolean;
  revision: string | null; quantization: string | null; placement: string | null; error: string | null };
export type LocalCatalog = {
  schema_version: 1;
  chat: LocalModelGroup;
  embedding: LocalModelGroup;
  reranker: LocalReranker;
  rerankers: LocalReranker[];
};
export type Health = { ready: boolean; checks: { name: string; ready: boolean; detail: string }[] };
export type OperationsStatus = { document_worker: { ready: boolean; seen_at: string | null; evaluations_configured: boolean | null };
  workflow_worker_on_demand: boolean;
  training_ready: boolean; api_cpu_seconds: number; api_peak_rss_bytes: number | null };
export type Message = { role: 'user' | 'assistant'; content: string };
export type Problem = { code: string; message: string };
export type Stage = 'request' | 'input_policy' | 'provider' | 'cache' | 'retrieval' | 'prompt' | 'generation' | 'grounding' | 'output_policy';
export type RunStatus = 'running' | 'succeeded' | 'failed' | 'cancelled';
export type Run = {
  schema_version: 1;
  run_id: string;
  trace_id: string;
  request_id: string;
  status: RunStatus;
  started_at: string;
  ended_at: string | null;
  config_snapshot: { temperature: number | null; max_tokens: number | null; model: string; model_version: string | null; provider: Provider; device: string;
    retrieval?: SearchOptions | null; prompt_version?: string | null; prompt?: PromptUse | null; system_prompt?: PromptUse | null;
    grounding_version?: string | null; cache_requested?: boolean; policy?: PolicyStamp | null };
};
export type ChatRunSummary = Pick<Run, 'schema_version' | 'run_id' | 'started_at' | 'status'>;
export type Span = {
  sequence: number;
  run_id: string;
  trace_id: string;
  request_id: string;
  span_id: string;
  parent_span_id: string | null;
  stage: Stage;
  status: RunStatus | 'skipped';
  timestamp: string;
  duration_ms: number | null;
  usage: { input_tokens: number | null; output_tokens: number | null } | null;
  problem: Problem | null;
  reason: string | null;
  retrieval?: RetrievalEvidence | null;
  prompt?: PromptUse | null;
  cache?: CacheDecision | null;
  policy?: PolicyDecision | null;
};
export type Update =
  | { kind: 'run' | 'done'; value: Run }
  | { kind: 'span'; value: Span }
  | { kind: 'delta'; value: { text: string } }
  | { kind: 'grounded'; value: GroundedResult }
  | { kind: 'problem'; value: Problem };

export async function request(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail: unknown = body?.detail?.message;
    throw new Error(typeof detail === 'string' ? detail : `The API returned HTTP ${response.status}.`);
  }
  return response;
}

export async function catalog(signal?: AbortSignal): Promise<Catalog> {
  return (await request('/api/models', { signal })).json();
}

export async function savedRun(runId: string, signal?: AbortSignal): Promise<Run> {
  return (await request(`/api/runs/${encodeURIComponent(runId)}`, { signal })).json();
}

export async function recentPolicyRuns(signal?: AbortSignal): Promise<ChatRunSummary[]> {
  return (await request('/api/runs', { signal, cache: 'no-store' })).json();
}

export async function health(signal?: AbortSignal): Promise<Health> {
  const response = await fetch('/api/health', { signal });
  if (!response.ok && response.status !== 503) throw new Error(`The API returned HTTP ${response.status}.`);
  return response.json();
}

export async function operationsStatus(signal?: AbortSignal): Promise<OperationsStatus> {
  return (await request('/api/operations/status', { signal, cache: 'no-store' })).json();
}

export async function localCatalog(signal?: AbortSignal): Promise<LocalCatalog> {
  return (await request('/api/models/local', { signal })).json();
}

export function updateLocalModel(role: ModelRole, model: string, action: 'load' | 'unload'): Promise<Response> {
  return request('/api/models/local/state', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ role, model, action }) });
}

export async function eventStream(path: string, onEvent: (event: string | undefined, data: string) => void, options?: RequestInit) {
  const response = await request(path, options);
  if (!response.body || !response.headers.get('content-type')?.includes('text/event-stream')) {
    throw new Error('The API did not return an event stream.');
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parser = createParser({ onEvent: ({ event, data }) => onEvent(event, data) });
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      parser.feed(decoder.decode(value, { stream: true }));
    }
    parser.feed(decoder.decode());
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export function stream(path: string, onUpdate: (update: Update) => void, options?: RequestInit) {
  return eventStream(path, (event, data) => {
    if (event === 'run' || event === 'span' || event === 'delta' || event === 'grounded' || event === 'done' || event === 'problem') {
      onUpdate({ kind: event, value: JSON.parse(data) } as Update);
    }
  }, options);
}

export function messageOf(error: unknown): string {
  if (error instanceof TypeError) return 'Cannot reach the local API. Check that the server is running.';
  return error instanceof Error ? error.message : 'The request could not be completed.';
}