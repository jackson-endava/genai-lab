import { request } from './api';

export const promptNames = { chat: 'Chat', 'document-selection': 'Document selection' } as const;
export type PromptName = keyof typeof promptNames;
export type PromptState = 'draft' | 'candidate' | 'active' | 'retired';
export type PromptDecision = 'submit' | 'approve' | 'reject' | 'promote' | 'rollback';
export type Values = Record<string, string | number | boolean>;
export type PromptUse = {
  name: PromptName; version_id: string; version: number; source: 'active' | 'selected' | 'trial';
  role: 'system' | 'user'; rendered_characters: number;
};
export type PromptContent = {
  template: string; owner: string; change_note: string; model_constraints: string[];
  variables: Record<string, { type: 'text' | 'integer' | 'number' | 'boolean'; default?: Values[string] | null }>;
};
export type PromptVersion = PromptContent & {
  version_id: string; version: number; state: PromptState; approved_revision: number | null;
  has_served: boolean; created_at: string;
};
type PromptEvent = {
  schema_version: 1; event_id: string; action: 'save_draft' | 'save_candidate' | PromptDecision; version_id: string;
  version: number; state: PromptState; before_active_version_id: string; after_active_version_id: string; timestamp: string;
  active_revision: number;
  evaluation: { schema_version: 1; event_id: string; baseline_version_id: string; candidate_version_id: string } | null;
};
export type PromptDetail = {
  schema_version: 1; name: PromptName; role: 'system' | 'user'; active_version_id: string; active_revision: number;
  versions: PromptVersion[]; events: PromptEvent[];
};
export type RenderedPrompt = { text: string | null; error: string | null };
export type PromptComparison = {
  schema_version: 1; active_version: number; selected_version: number; active_revision: number;
  diff: string[]; active: RenderedPrompt; selected: RenderedPrompt;
};

function promptRoute(name: PromptName) { return `/api/prompts/${name}`; }
function versionRoute(name: PromptName, version: string) { return `${promptRoute(name)}/versions/${encodeURIComponent(version)}`; }

async function post<Result>(path: string, body: object, key?: string, signal?: AbortSignal): Promise<Result> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (key) headers['Idempotency-Key'] = key;
  return (await request(path, { method: 'POST', headers, body: JSON.stringify(body), signal })).json();
}

export async function promptDetail(name: PromptName, signal?: AbortSignal): Promise<PromptDetail> {
  return (await request(promptRoute(name), { signal })).json();
}

export function savePrompt(name: PromptName, content: PromptContent, state: 'draft' | 'candidate', evaluation: boolean, key: string) {
  return post<PromptEvent>(`${promptRoute(name)}/versions`, { content, state, request_evaluation: evaluation }, key);
}

export function decidePrompt(name: PromptName, version: string, action: PromptDecision, revision: number, evaluation: boolean, key: string) {
  if (action === 'rollback') return post<PromptEvent>(`${promptRoute(name)}/rollback`, { version_id: version, expected_revision: revision }, key);
  const body = action === 'submit' ? { request_evaluation: evaluation } : { expected_revision: revision };
  return post<PromptEvent>(`${versionRoute(name, version)}/${action}`, body, key);
}

export function comparePrompts(name: PromptName, version: string, values: Values, signal?: AbortSignal) {
  return post<PromptComparison>(`${versionRoute(name, version)}/compare`, { values }, undefined, signal);
}