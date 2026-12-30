import { eventStream, request } from './api';
import type { Problem } from './api';

export type TrainingKind = 'classifier' | 'adapter';
export type Modality = 'text' | 'image';
export type DatasetFormat = 'auto' | 'json' | 'jsonl' | 'csv' | 'tsv' | 'parquet';
export type DatasetTextMode = 'paired' | 'messages' | 'continuation';
export type DatasetImport = { schema_version?: 1 | 2; format: DatasetFormat; text_mode?: DatasetTextMode | null; train_rows?: string | null;
  validation_rows?: string | null; test_rows?: string | null; input_field?: string | null; target_field?: string | null;
  context_field?: string | null; input_fields?: string[] | null; context_fields?: string[] | null;
  split_field?: string | null; license?: string | null };
export type DatasetCheck = { schema_version: 1; mapping: DatasetImport; record_paths: string[]; fields: string[]; sampled_rows: number;
  examples: { input: string; target: string }[]; problem: string | null };
export type DatasetSplit = { mode: 'percentages'; train: number; validation: number; test: number } | { mode: 'provided' };
export type Setting = 'seed' | 'epochs' | 'learning_rate' | 'base_epochs' | 'base_learning_rate' | 'batch_size' | 'max_tokens' | 'lora_rank';
type BaseChoice = { base_model_id?: string };
export type JobInput = BaseChoice & { huggingface_model?: string; huggingface_revision?: string; split?: DatasetSplit } & Partial<Record<Setting, number>>;
type HubCheckInput = { huggingface_model: string };
type TuningControl = { name: Setting; label: string; default: number; minimum: number; maximum: number; integer: boolean };
export type HubCompatibility = HubCheckInput & { schema_version: 1; huggingface_revision: string; parameter_count: number; download_bytes: number; controls: TuningControl[] };
export type TrainingModel = { model_id: string; name: string; kind: TrainingKind; modality: Modality; image_size: number | null; controls: TuningControl[] };
export type Dataset = { name: string; version: number; kind: TrainingKind; license: string; provenance: string;
  digest: string; modality: Modality; base_examples: number; train_examples: number; validation_examples: number; test_examples: number;
  upload_bytes?: number | null; mapping_digest?: string | null };
type Recipe = { kind: TrainingKind; revision: string; base_model: string; base_model_id: string | null; seed: number; epochs: number; learning_rate: number;
  base_epochs: number; base_learning_rate: number; batch_size: number; max_tokens: number; lora_rank: number | null;
  huggingface_model: string | null; huggingface_revision: string | null };
type Backend = { device: 'cpu' | 'cuda' | null; libraries: Record<string, string> };
export type TrainingStatus = Backend & { schema_version: 1; ready: boolean; starting: boolean; managed: boolean; busy: boolean;
  loaded_base_model: string | null; models: TrainingModel[]; datasets: Dataset[]; problem: Problem | null;
  huggingface_downloads: boolean; huggingface_max_mib: number; dataset_max_bytes: number };
export type TrainingJob = { schema_version: 1; run_id: string; trace_id: string; started_at: string; ended_at: string | null;
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled'; problem: Problem | null;
  config_snapshot: Backend & { operation: 'train' | 'compare'; dataset: Dataset; recipe: Recipe;
    dataset_split: DatasetSplit | null; source_artifact_id: string | null; retry_of: string | null } };
export type TrainingStage = 'request' | 'validate' | 'base' | 'train' | 'compare' | 'register';
export type Loss = { series: 'pretrain' | 'baseline' | 'candidate'; epoch: number; epochs: number; loss: number; checkpoint: boolean };
export type TrainingEvent = { sequence: number; span_id: string; stage: TrainingStage; status: Exclude<TrainingJob['status'], 'queued'> | 'skipped';
  timestamp: string; duration_ms: number | null; problem: Problem | null; reason: string | null; progress: Loss | null };
export type Artifact = { schema_version: 1; artifact_id: string; training_run_id: string; kind: TrainingKind; version: number;
  dataset: Dataset; recipe: Recipe; digest: string; base_digest: string; trainable_parameters: number; total_parameters: number;
  display_name: string | null; approved_at: string | null; deleted_at: string | null; imported_at: string | null; chat_compatible: boolean };
export const artifactName = (artifact: Artifact) => artifact.display_name ?? `${artifact.recipe.base_model} v${artifact.version}`;
export const artifactStatus = (artifact: Artifact) => artifact.deleted_at ? 'Deleted' : artifact.imported_at ? 'Imported' : artifact.approved_at ? 'Approved' : 'Trained';
type Score = { correct: number; total: number; loss: number };
type HeldOutScores = { baseline: Score; candidate: Score };
type ComparisonSummary = HeldOutScores & { schema_version: 1; metric: 'intent_accuracy' | 'classification_accuracy' | 'format_exact_match'; test: HeldOutScores | null };
type CaseResult = { prompt: string; expected: string; baseline: string; candidate: string };
export type Comparison = ComparisonSummary & { cases: CaseResult[]; test_cases: CaseResult[] };
export type ModelCard = { schema_version: 1; artifact: Artifact; trained_at: string; device: Backend['device']; libraries: Backend['libraries'];
  comparison: ComparisonSummary | null };
export type TrainingDetail = { schema_version: 1; run: TrainingJob; events: TrainingEvent[]; artifact: Artifact | null; comparison: Comparison | null };

const root = '/api/training';

async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  return (await request(`${root}${path}`, { signal })).json();
}

export function trainingStatus(signal: AbortSignal) { return read<TrainingStatus>('/status', signal); }
export function trainingJobs(signal: AbortSignal) { return read<TrainingJob[]>('/jobs', signal); }
export function trainingArtifacts(signal: AbortSignal) { return read<Artifact[]>('/artifacts', signal); }
export function trainingModelCard(id: string, signal?: AbortSignal) { return read<ModelCard>(`/artifacts/${encodeURIComponent(id)}`, signal); }
export function trainingDetail(id: string, signal: AbortSignal) { return read<TrainingDetail>(`/jobs/${encodeURIComponent(id)}`, signal); }

export function artifactDownload(id: string, variant: 'base' | 'adapter' | 'trained') {
  return `${root}/artifacts/${encodeURIComponent(id)}/download/${variant}`;
}

export async function renameTrainingArtifact(id: string, displayName: string): Promise<Artifact> {
  return (await request(`${root}/artifacts/${encodeURIComponent(id)}`, { method: 'PATCH',
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ display_name: displayName }) })).json();
}

export async function checkHubModel(body: HubCheckInput, signal: AbortSignal): Promise<HubCompatibility> {
  return (await request(`${root}/hub/check`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })).json();
}

export async function checkTrainingDataset(file: File, mapping: DatasetImport, signal: AbortSignal): Promise<DatasetCheck> {
  const sample = file.slice(0, 512 * 1024);
  const query = new URLSearchParams({ filename: file.name, mapping: JSON.stringify(mapping), partial: String(sample.size < file.size) });
  return (await request(`${root}/datasets/check?${query}`, { method: 'POST', body: sample, signal,
    headers: { 'Content-Type': 'application/octet-stream' } })).json();
}

export function changeTrainingArtifact(id: string, action: 'approve' | 'import' | 'delete') {
  const path = `${root}/artifacts/${encodeURIComponent(id)}`;
  return request(action === 'delete' ? path : `${path}/${action}`, { method: action === 'delete' ? 'DELETE' : 'POST',
    headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ confirm: true }) });
}

export async function enableTraining(choice: BaseChoice): Promise<TrainingStatus> {
  return (await request(`${root}/enable`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(choice) })).json();
}

export async function stopTraining(): Promise<TrainingStatus> {
  return (await request(`${root}/stop`, { method: 'POST' })).json();
}

export async function submitTraining(path: string, key: string, body?: JobInput, dataset?: File, mapping?: DatasetImport,
  signal?: AbortSignal): Promise<TrainingJob> {
  if (dataset && body) {
    const query = new URLSearchParams({ settings: JSON.stringify(body), filename: dataset.name });
    if (mapping) query.set('mapping', JSON.stringify(mapping));
    return (await request(`${root}/jobs/upload?${query}`, { method: 'POST', body: dataset, signal,
      headers: { 'Content-Type': 'application/octet-stream', 'Idempotency-Key': key } })).json();
  }
  return (await request(`${root}${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': key },
    body: body ? JSON.stringify(body) : undefined })).json();
}

export async function trainingEvents(id: string, after: number, signal: AbortSignal, onSpan: (event: TrainingEvent) => void) {
  let done = false;
  await eventStream(`${root}/jobs/${encodeURIComponent(id)}/events`, (name, value) => {
    if (name === 'span') onSpan(JSON.parse(value) as TrainingEvent);
    if (name === 'done') done = true;
    if (name === 'problem') throw new Error((JSON.parse(value) as Problem).message);
  }, { signal, headers: { 'Last-Event-ID': String(after) } });
  if (!done) throw new Error('Training events disconnected. Refresh to reopen the saved job.');
}