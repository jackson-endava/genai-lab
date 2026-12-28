import { request } from './api';
import type { Problem, Span } from './api';
import type { PolicyStamp } from './policies-api';
import type { PromptName } from './prompts-api';
import type { Citation, GroundedResult, RetrievalEvidence, SearchOptions } from './retrieval-api';

export type EvaluationCase = {
  key: string; question: string; expected: 'answer' | 'cited' | 'abstained'; required_phrases: string[];
  forbidden_phrases: string[]; reference_answer: string | null; expected_source_ids: string[]; require_generated: boolean; tags: string[];
};
export type EvaluationDataset = {
  dataset_version_id: string; name: string; version: number; description: string; route: PromptName;
  document_id: string | null; fixture_sha256: string | null; cases: EvaluationCase[];
};
export type DatasetInput = Pick<EvaluationDataset, 'name' | 'description' | 'route' | 'document_id'> & { cases: unknown[] };
export type EvaluationDefault = { route: PromptName; dataset_version_id: string; name: string; version: number };

export async function readEvaluationCases(file: File): Promise<unknown[]> {
  if (!file.name.toLowerCase().endsWith('.json')) throw new Error('Choose a .json file.');
  const contents = await file.text();
  let cases: unknown;
  try { cases = JSON.parse(contents.trim()); }
  catch { throw new Error('The file is not valid JSON.'); }
  if (!Array.isArray(cases) || !cases.length ||
    cases.some(item => item === null || typeof item !== 'object' || Array.isArray(item))) {
    throw new Error('The file must contain a nonempty JSON array of case objects.');
  }
  return cases;
}
export type EvaluationSettings = { model: string | null; temperature?: number | null; max_tokens?: number | null; repetitions: number; rerank: boolean;
  document_scope?: { document_id: string | null } | null;
  system_prompts?: { baseline_version_id: string | null; candidate_version_id: string | null } | null };
export type CreateEvaluation = {
  dataset_version_id: string; baseline_version_id: string; candidate_version_id: string; settings: EvaluationSettings;
};
type Identity = { name: string; digest: string };
export type EvaluationSnapshot = Omit<EvaluationSettings, 'model' | 'rerank' | 'temperature' | 'max_tokens'> & {
  model: Identity; temperature: number; max_tokens: number; seed: number; device: string; scorer_version: string;
  policy?: PolicyStamp | null;
  retrieval: SearchOptions | null; embedding: Identity | null; embedding_device: string | null; reranker: Identity | null;
  indexes: Record<string, string>; grounding_version: string | null; retrieval_version: string | null;
};
export type EvaluationRun = {
  run_id: string; route: PromptName; trigger: 'candidate' | 'manual' | 'retry'; event_id: string | null; retry_of: string | null;
  status: 'queued' | 'running' | 'succeeded' | 'failed'; request: CreateEvaluation; baseline_version: number;
  candidate_version: number; dataset_name: string; dataset_version: number; total_pairs: number; completed_pairs: number;
  baseline_passes: number; candidate_passes: number; regressions: number; improvements: number; errors: number;
  snapshot: EvaluationSnapshot | null; problem: Problem | null; created_at: string; started_at: string | null; ended_at: string | null;
};
type Scores = {
  passed: boolean; checks: Record<string, boolean>; reference_overlap: number | null;
  retrieval: { recall_at_k: number; reciprocal_rank: number; ndcg_at_k: number; citation_coverage: number } | null;
};
export type EvaluationArm = {
  chat_run_id: string | null; output: string | null; rendered_template: string | null; outcome: EvaluationCase['expected'] | null;
  rendered_system_template?: string | null;
  answer_kind: GroundedResult['answer_kind']; citations: Citation[]; evidence: Citation[]; retrieval: RetrievalEvidence | null;
  stages: Pick<Span, 'stage' | 'status' | 'duration_ms'>[]; usage: Span['usage']; scores: Scores | null;
  problem: Problem | null; elapsed_ms: number; output_redacted: boolean;
};
export type EvaluationPair = {
  case_key: string; repetition: number; baseline: EvaluationArm; candidate: EvaluationArm;
  change: 'regression' | 'improvement' | 'unchanged' | 'error'; output_diff: string[];
};
export type EvaluationDetail = {
  run: EvaluationRun; dataset: EvaluationDataset; pairs: EvaluationPair[];
  events: { sequence: number; stage: string; status: Span['status']; case_key: string | null; repetition: number | null;
    reason: string | null; timestamp: string }[];
};

const base = '/api/evaluations';

async function post<Result>(path: string, key: string, body?: object): Promise<Result> {
  return (await request(`${base}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
    body: body === undefined ? undefined : JSON.stringify(body) })).json();
}

export async function evaluationDatasets(signal: AbortSignal): Promise<EvaluationDataset[]> {
  return (await request(`${base}/datasets`, { signal })).json();
}

export async function evaluationDefaults(signal: AbortSignal): Promise<EvaluationDefault[]> {
  return (await request(`${base}/defaults`, { signal })).json();
}

export async function setEvaluationDefault(route: PromptName, datasetId: string): Promise<EvaluationDefault> {
  return (await request(`${base}/defaults/${route}`, { method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset_version_id: datasetId }) })).json();
}

export async function evaluationRuns(signal: AbortSignal, eventId = ''): Promise<EvaluationRun[]> {
  return (await request(`${base}/runs${eventId ? `?event_id=${encodeURIComponent(eventId)}` : ''}`, { signal })).json();
}

export async function evaluationDetail(runId: string, signal: AbortSignal): Promise<EvaluationDetail> {
  return (await request(`${base}/runs/${encodeURIComponent(runId)}`, { signal })).json();
}

export function registerDataset(body: DatasetInput, key: string) { return post<EvaluationDataset>('/datasets', key, body); }
export function queueEvaluation(body: CreateEvaluation, key: string) { return post<EvaluationRun>('/runs', key, body); }
export function retryEvaluation(runId: string, key: string) { return post<EvaluationRun>(`/runs/${encodeURIComponent(runId)}/retry`, key); }
export function reportUrl(runId: string, format: 'json' | 'csv') { return `${base}/runs/${encodeURIComponent(runId)}/export?format=${format}`; }
export function evaluationEventUrl(eventId: string) { return `/evaluations?event=${encodeURIComponent(eventId)}`; }