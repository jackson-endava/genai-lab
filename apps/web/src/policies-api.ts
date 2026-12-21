import { request } from './api';

export type PolicyStage = 'input' | 'output';
export type Action = 'allow' | 'block' | 'redact' | 'log' | 'human_review';
export type Detector = 'phrase' | 'topic' | 'regex' | 'pii' | 'injection' | 'json_object';
export type Rule = { key: string; stage: PolicyStage; detector: Detector; action: Action; values: string[]; exceptions: string[]; replacement?: string | null };
export type PolicyStamp = { version_id: string; version: number; revision: number | null; engine: string };
export type PolicyDecision = { schema_version: 1; stage: PolicyStage; policy: PolicyStamp; action: Action; reason: string | null;
  matches: { key: string; detector: Detector; action: Action; count: number }[] };
export type PolicyVersion = { version_id: string; version: number; created_at: string; note: string; rules: Rule[] };
export type Activation = { version_id: string; previous_version_id: string; comparison_id: string; revision: number; activated_at: string };
export type PolicyCatalog = { schema_version: 1; active: PolicyStamp; versions: PolicyVersion[]; last_activation: Activation | null };
export type Metrics = { cases: number; exact_matches: number; false_blocks: number; missed_blocks: number; precision: number | null; recall: number | null };
export type PolicyComparison = { schema_version: 1; comparison_id: string; baseline: PolicyStamp; candidate: PolicyStamp; dataset: string;
  dataset_digest: string; started_at: string; duration_ms: number; cases: { key: string; expected: Action; baseline: PolicyDecision; candidate: PolicyDecision }[];
  baseline_metrics: Metrics; candidate_metrics: Metrics; ready_to_promote: boolean };

export const actionLabels: Record<Action, string> = {
  allow: 'Allow', block: 'Block', redact: 'Redact', log: 'Log', human_review: 'Hold for review',
};
export const detectorLabels: Record<Detector, string> = {
  phrase: 'Word or phrase', topic: 'Topic examples', regex: 'Regex', pii: 'PII', injection: 'Injection indicators', json_object: 'JSON object',
};

const root = '/api/policies';
const comparisons = (version: string) => `${root}/versions/${encodeURIComponent(version)}/comparisons`;

async function submit<Value>(path: string, body: unknown, key?: string): Promise<Value> {
  const headers = new Headers({ 'Content-Type': 'application/json' });
  if (key) headers.set('Idempotency-Key', key);
  return (await request(path, { method: 'POST', headers, body: JSON.stringify(body) })).json();
}

export async function policyCatalog(signal?: AbortSignal): Promise<PolicyCatalog> {
  return (await request(root, { signal })).json();
}

export async function policyComparisons(version: string, signal?: AbortSignal): Promise<PolicyComparison[]> {
  return (await request(comparisons(version), { signal })).json();
}

export function savePolicy(note: string, rules: Rule[], key: string) {
  return submit<PolicyVersion>(`${root}/versions`, { note, rules }, key);
}

export function previewPolicy(version_id: string, stage: PolicyStage, text: string) {
  return submit<PolicyDecision>(`${root}/test`, { version_id, stage, text });
}

export function comparePolicy(version: string, dataset: unknown, key: string) {
  return submit<PolicyComparison>(comparisons(version), dataset, key);
}

export function activatePolicy(version: string, comparison_id: string, key: string) {
  return submit<Activation>(`${root}/${encodeURIComponent(version)}/promote`, { comparison_id, approved: true }, key);
}