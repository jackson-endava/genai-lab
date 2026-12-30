import { ClipboardList, Database, Download, Play, RefreshCw, Save, Star } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf, operationsStatus } from './api';
import type { Model, OperationsStatus } from './api';
import { EvaluationIssue, EvaluationResults } from './evaluation-results';
import { evaluationDatasets, evaluationDefaults, evaluationDetail, evaluationRuns, queueEvaluation, readEvaluationCases, registerDataset, retryEvaluation, setEvaluationDefault } from './evaluations-api';
import type { CreateEvaluation, DatasetInput, EvaluationCase, EvaluationDataset, EvaluationDefault, EvaluationDetail, EvaluationRun } from './evaluations-api';
import { IndexedDocumentSelect } from './indexed-document-select';
import { promptDetail, promptNames } from './prompts-api';
import type { PromptDetail, PromptName } from './prompts-api';
import { useOutputTokens, useTemperature } from './sampling';
import { clock, TraceState } from './trace';

type SampleCase = Pick<EvaluationCase, 'key' | 'question' | 'expected'> & Partial<EvaluationCase>;

const chatExample: SampleCase[] = [
  {
    key: 'bedrock-provider',
    question: 'Which cloud provider operates Amazon Bedrock?',
    expected: 'answer',
    required_phrases: ['AWS'],
    forbidden_phrases: ['Microsoft Azure', 'Google Cloud'],
    reference_answer: 'Amazon Web Services (AWS) operates Amazon Bedrock.',
    tags: ['aws', 'bedrock'],
  },
  {
    key: 'aws-full-name',
    question: 'What does the acronym AWS stand for?',
    expected: 'answer',
    required_phrases: ['Amazon Web Services'],
    reference_answer: 'AWS stands for Amazon Web Services.',
    tags: ['aws', 'acronym'],
  },
];
const ragExample: SampleCase[] = [
  {
    key: 'knowledge-bases-vectors',
    question: 'How do Amazon Bedrock Knowledge Bases use a vector store?',
    expected: 'cited',
    required_phrases: ['embeddings', 'vector store'],
    forbidden_phrases: ['does not need embeddings'],
    reference_answer: 'Amazon Bedrock Knowledge Bases use a vector store to index and retrieve document embeddings.',
    expected_source_ids: [],
    require_generated: false,
    tags: ['bedrock', 'retrieval'],
  },
  {
    key: 'knowledge-bases-price-unknown',
    question: 'What is the monthly subscription price for Amazon Bedrock Knowledge Bases in New Zealand dollars?',
    expected: 'abstained',
    tags: ['bedrock', 'missing-evidence'],
  },
];
const datasetExamples = {
  chat: { name: 'bedrock-chat-checks', description: 'Short checks for AWS and Amazon Bedrock answers.', cases: chatExample },
  'document-selection': { name: 'bedrock-study-note-checks', description: 'Citation and abstention checks against the indexed Bedrock study note.', cases: ragExample },
};
const routeLabels: Record<PromptName, string> = { chat: 'Chat / System', 'document-selection': 'Document selection / RAG' };
type CasesPreview = { name: string; cases: unknown[]; sample?: true };

function routeForCases(cases: unknown[]): PromptName | undefined {
  if (!cases.length) return undefined;
  const expected = cases.map(item => item && typeof item === 'object' && 'expected' in item ? item.expected : undefined);
  if (expected.every(value => value === 'answer')) return 'chat';
  if (expected.every(value => value === 'cited' || value === 'abstained')) return 'document-selection';
  return undefined;
}

function useActionKey() {
  const last = useRef<{ payload: string; key: string } | null>(null);
  return {
    get(payload: object) {
      const signature = JSON.stringify(payload);
      if (last.current?.payload !== signature) last.current = { payload: signature, key: crypto.randomUUID() };
      return last.current.key;
    },
    clear() { last.current = null; },
  };
}

function DatasetEditor({ from, onSaved }: { from: EvaluationDataset | null; onSaved: (item: EvaluationDataset) => void }) {
  const [name, setName] = useState(from?.fixture_sha256 || from?.name === 'bedrock-chat' ? '' : from?.name ?? '');
  const [description, setDescription] = useState(from?.description ?? '');
  const [route, setRoute] = useState<PromptName>(from?.route ?? 'chat');
  const [documentId, setDocumentId] = useState(from?.document_id ?? '');
  const [preview, setPreview] = useState<CasesPreview | null>(from ? { name: from.name, cases: from.cases } : null);
  const [error, setError] = useState('');
  const [saving, setSaving] = useState(false);
  const [reading, setReading] = useState(false);
  const keys = useActionKey();
  const rag = route === 'document-selection';
  const example = datasetExamples[route];
  const sampleJson = JSON.stringify(example.cases, null, 2);
  const busy = saving || reading;

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !preview) return;
    setSaving(true); setError('');
    try {
      const requiredRoute = routeForCases(preview.cases);
      if (requiredRoute && requiredRoute !== route) {
        setRoute(requiredRoute);
        setDocumentId('');
        throw new Error(requiredRoute === 'document-selection'
          ? 'These cases expect cited answers or abstention. Switched to Document selection. Review the scope, then register.'
          : 'These cases expect ordinary answers. Switched to Chat; review the route and register again.');
      }
      const body: DatasetInput = { name: name.trim(), description: description.trim(), route, document_id: rag ? documentId || null : null, cases: preview.cases };
      const saved = await registerDataset(body, keys.get(body));
      keys.clear(); onSaved(saved);
    } catch (issue) { setError(messageOf(issue)); }
    finally { setSaving(false); }
  }

  function changeRoute(next: PromptName) {
    setRoute(next);
    setDocumentId('');
    setError('');
    if (preview?.sample) {
      const nextExample = datasetExamples[next];
      setName(current => current === example.name ? nextExample.name : current);
      setDescription(current => current === example.description ? nextExample.description : current);
      setPreview({ name: 'Built-in sample', cases: nextExample.cases, sample: true });
    }
  }

  function loadSample() {
    setName(current => current || example.name);
    setDescription(current => current || example.description);
    setPreview({ name: 'Built-in sample', cases: example.cases, sample: true });
    setError('');
  }

  async function loadFile(file: File) {
    setReading(true); setPreview(null); setError('');
    try {
      const cases = await readEvaluationCases(file);
      const next = routeForCases(cases);
      if (next && next !== route) changeRoute(next);
      setPreview({ name: file.name, cases });
    } catch (issue) { setError(messageOf(issue)); }
    finally { setReading(false); }
  }

  return <section className="surface" aria-label="Register a dataset version">
    <div className="panel-heading"><h2><Database size={16} /> Register dataset version</h2></div>
    <form className="prompt-form" onSubmit={submit}>
      <div className="prompt-pair">
        <label>Dataset name<input required value={name} onChange={event => setName(event.target.value)} pattern="[a-z][a-z0-9\-]{0,47}" maxLength={48}
          placeholder={example.name} title="Start with a lowercase letter; use lowercase letters, digits, or hyphens." /></label>
        <label>Route<select value={route} disabled={busy} onChange={event => changeRoute(event.target.value as PromptName)}>
          {Object.entries(routeLabels).map(([key, title]) => <option key={key} value={key}>{title}</option>)}
        </select></label>
      </div>
      <label>Description<input value={description} required maxLength={1200} placeholder={example.description} onChange={event => setDescription(event.target.value)} /></label>
      {rag && <IndexedDocumentSelect label="Dataset document scope" allLabel="All indexed documents" value={documentId}
        onChange={setDocumentId} disabled={busy} />}
      <label>Upload cases JSON<input type="file" accept=".json,application/json" disabled={busy} onChange={event => {
        const file = event.currentTarget.files?.[0];
        event.currentTarget.value = '';
        if (file) void loadFile(file);
      }} /></label>
      {preview && <div className="prompt-output">
        <h3>JSON preview</h3>
        <p className="quiet" role="status">{preview.name} / {preview.cases.length} {preview.cases.length === 1 ? 'case' : 'cases'}</p>
        <pre tabIndex={0} aria-label="Evaluation cases JSON">{JSON.stringify(preview.cases, null, 2)}</pre>
      </div>}
      {error && <EvaluationIssue message={error} />}
      <div className="evaluation-actions">
        <button className="button" type="button" disabled={busy} onClick={loadSample}>
          <ClipboardList size={15} /> Load sample cases</button>
        <a className="button" href={`data:application/json;charset=utf-8,${encodeURIComponent(sampleJson)}`} download={`${example.name}.json`}>
          <Download size={15} /> Download sample JSON</a>
        <button className="button prompt-primary" disabled={busy || !preview}>
          <Save size={15} /> {saving ? 'Saving...' : reading ? 'Reading file...' : 'Register version'}</button>
      </div>
    </form>
  </section>;
}

function Datasets({ datasets, unavailable, defaults, savingDefault, onSaved, onDefault }: {
  datasets: EvaluationDataset[] | null; unavailable: boolean; defaults: EvaluationDefault[]; savingDefault: boolean;
  onSaved: (item: EvaluationDataset) => void; onDefault: (item: EvaluationDataset) => void;
}) {
  const [from, setFrom] = useState<{ dataset: EvaluationDataset; revision: number } | null>(null);
  return <div className="evaluation-detail">
    <section className="surface" aria-label="Dataset versions">
      <div className="panel-heading"><h2><Database size={17} /> Dataset versions</h2></div>
      <ul className="service-list evaluation-datasets">{datasets?.map(item => {
        const selected = defaults.some(value => value.dataset_version_id === item.dataset_version_id);
        return <li key={item.dataset_version_id}>
          <div><strong>{item.name}</strong><p className="quiet">Version {item.version} / {routeLabels[item.route]} / {item.cases.length} {item.cases.length === 1 ? 'case' : 'cases'}</p>
            <p className="quiet">{item.description}</p></div>
          <div className="evaluation-actions">
            <button className="button compact" type="button" disabled={savingDefault || selected} onClick={() => onDefault(item)}>
              <Star size={14} /> {selected ? `${promptNames[item.route]} default` : `Set as ${item.route === 'chat' ? 'Chat' : 'RAG'} default`}</button>
            <button className="button compact" type="button" onClick={() => setFrom(previous => ({ dataset: item, revision: (previous?.revision ?? 0) + 1 }))}>
              <ClipboardList size={14} /> Use as template</button>
          </div>
        </li>;
      })}</ul>
      {!datasets?.length && <p className="quiet padded" role="status">{unavailable ? 'Dataset versions unavailable' :
        datasets ? 'No dataset versions yet' : 'Loading dataset versions...'}</p>}
    </section>
    <DatasetEditor from={from?.dataset ?? null} key={from?.revision ?? 0} onSaved={onSaved} />
  </div>;
}

function RunForm({ dataset, models, preferredModel, onQueued }: {
  dataset: EvaluationDataset; models: Model[]; preferredModel?: string; onQueued: (run: EvaluationRun) => void;
}) {
  const [prompts, setPrompts] = useState<PromptDetail | null>(null);
  const [systemPrompts, setSystemPrompts] = useState<PromptDetail | null>(null);
  const [left, setLeft] = useState('');
  const [right, setRight] = useState('');
  const [leftSystem, setLeftSystem] = useState('');
  const [rightSystem, setRightSystem] = useState('');
  const [document, setDocument] = useState('');
  const [modelChoice, setModelChoice] = useState<string>();
  const model = modelChoice !== undefined && (!modelChoice || models.some(item => item.name === modelChoice)) ? modelChoice : preferredModel ?? '';
  const [repetitions, setRepetitions] = useState(1);
  const selectedModel = models.find(item => item.name === model);
  const temperature = useTemperature(selectedModel, 0);
  const rag = dataset.route === 'document-selection';
  const outputTokens = useOutputTokens(selectedModel, { fallback: model ? 192 : null, fallbackMaximum: model ? 512 : undefined, grounded: rag });
  const [rerank, setRerank] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const keys = useActionKey();
  const role = rag ? 'RAG/User' : 'System';
  const baseline = left || prompts?.active_version_id || '';
  const candidate = right || prompts?.versions.find(version => version.version_id !== baseline && version.state === 'candidate')?.version_id || (rag ? baseline : '');
  const samePrompts = baseline === candidate && (!rag || leftSystem === rightSystem);

  function versionLabel(version: PromptDetail['versions'][number]) {
    return `v${version.version} / ${version.state} - ${version.change_note}`;
  }

  useEffect(() => {
    const abort = new AbortController();
    Promise.all([promptDetail(dataset.route, abort.signal), rag ? promptDetail('chat', abort.signal) : null]).then(([result, system]) => {
      if (!abort.signal.aborted) { setPrompts(result); setSystemPrompts(system); }
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [dataset.route, rag]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!baseline || !candidate || samePrompts || busy || !outputTokens.valid || !temperature.valid) return;
    setError(''); setBusy(true);
    try {
      const body: CreateEvaluation = { dataset_version_id: dataset.dataset_version_id, baseline_version_id: baseline,
        candidate_version_id: candidate, settings: { model: model || null, repetitions, temperature: temperature.override, max_tokens: outputTokens.override, rerank,
          ...(rag && document !== 'fixture' ? { document_scope: { document_id: document || null } } : {}),
          ...(rag && (leftSystem || rightSystem) ? { system_prompts: { baseline_version_id: leftSystem || null, candidate_version_id: rightSystem || null } } : {}) } };
      const result = await queueEvaluation(body, keys.get(body));
      keys.clear(); onQueued(result);
    } catch (issue) { setError(messageOf(issue)); }
    finally { setBusy(false); }
  }

  return <form className="evaluation-body" onSubmit={submit}>
    {rag && <IndexedDocumentSelect label="Evaluation document scope" allLabel="All indexed documents" value={document}
      onChange={setDocument} disabled={busy} fixture={Boolean(dataset.fixture_sha256)} />}
    <div className="prompt-pair">
      <label>Baseline {role} prompt<select value={baseline} onChange={event => { setLeft(event.target.value); if (!rag) setRight(''); }} required>
        <option value="">Select version</option>{prompts?.versions.map(item => <option value={item.version_id} key={item.version_id}>{versionLabel(item)}</option>)}
      </select></label>
      <label>Candidate {role} prompt<select value={candidate} required onChange={event => setRight(event.target.value)}>
        <option value="" disabled>Select version</option>{prompts?.versions.filter(item => rag || item.version_id !== baseline).map(item =>
          <option value={item.version_id} key={item.version_id}>{versionLabel(item)}</option>)}
      </select></label>
    </div>
    {rag && <div className="prompt-pair">
      <label>Baseline System prompt<select value={leftSystem} onChange={event => setLeftSystem(event.target.value)}>
        <option value="">Built-in RAG instructions only</option>{systemPrompts?.versions.map(item => <option value={item.version_id} key={item.version_id}>{versionLabel(item)}</option>)}
      </select></label>
      <label>Candidate System prompt<select value={rightSystem} onChange={event => setRightSystem(event.target.value)}>
        <option value="">Built-in RAG instructions only</option>{systemPrompts?.versions.map(item => <option value={item.version_id} key={item.version_id}>{versionLabel(item)}</option>)}
      </select></label>
    </div>}
    {samePrompts && prompts && <p className="quiet">Choose a different version for at least one prompt role.</p>}
    {(!candidate || samePrompts) && prompts && <a className="span-link" href={`/prompt-lab?name=${dataset.route}`} target="_blank" rel="noopener noreferrer">Open Prompt Lab</a>}
    <div className="prompt-pair">
      <label>Local model<select value={model} onChange={event => setModelChoice(event.target.value)}>
        <option value="">Worker default</option>{models.map(item => <option key={item.name} value={item.name}>{item.label ?? item.name}</option>)}
      </select></label>
      <label>Repeats per case<input type="number" min="1" max="3" required value={repetitions} onChange={event => setRepetitions(Number(event.target.value))} /></label>
      <label>Temperature<input type="number" min={temperature.minimum} max={temperature.maximum} step="any" value={temperature.value}
        placeholder={temperature.placeholder} title="Clear to use the lowest supported temperature" onChange={event => temperature.setValue(event.target.value)} /></label>
      <label>Max tokens<input type="number" min={outputTokens.minimum} max={outputTokens.maximum} step="1" value={outputTokens.value}
        placeholder={outputTokens.placeholder} title="Clear to use the model default" onChange={event => outputTokens.setValue(event.target.value)} /></label>
    </div>
    <div className="evaluation-actions">
      <button className="button prompt-primary" disabled={busy || !baseline || !candidate || samePrompts || !outputTokens.valid || !temperature.valid}>
        <Play size={15} /> {busy ? 'Queueing...' : 'Queue comparison'}</button>
      {dataset.route === 'document-selection' && <label className="document-filter"><input type="checkbox" checked={rerank} onChange={event => setRerank(event.target.checked)} /> Rerank</label>}
    </div>
    {error && <EvaluationIssue message={error} />}
  </form>;
}

function RunMonitor({ runId, recent, onQueued }: { runId: string; recent: EvaluationRun[]; onQueued: (run: EvaluationRun) => void }) {
  const [detail, setDetail] = useState<EvaluationDetail | null>(null);
  const [error, setError] = useState('');
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState('');
  const keys = useActionKey();

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    async function read() {
      let delay: number | undefined;
      try {
        const result = await evaluationDetail(runId, abort.signal);
        if (abort.signal.aborted) return;
        setDetail(result); setError('');
        if (result.run.status === 'running' || result.run.status === 'queued') delay = 1400;
      } catch (issue) {
        if (!abort.signal.aborted) setError(messageOf(issue));
        delay = 5000;
      } finally {
        if (delay !== undefined && !abort.signal.aborted) timer = window.setTimeout(read, delay);
      }
    }
    void read();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [runId]);

  async function retry() {
    if (retrying) return;
    setRetrying(true); setRetryError('');
    try {
      const result = await retryEvaluation(runId, keys.get({ runId }));
      keys.clear(); onQueued(result);
    } catch (issue) { setRetryError(messageOf(issue)); }
    finally { setRetrying(false); }
  }

  return <div className="evaluation-detail">
    {(error || retryError) && <EvaluationIssue message={error || retryError} />}
    {detail ? <EvaluationResults detail={detail} recent={recent} retrying={retrying} onRetry={retry} />
      : !error && <p className="quiet padded" role="status">Loading comparison...</p>}
  </div>;
}

export function EvaluationStudio({ models, preferredModel }: { models: Model[]; preferredModel?: string }) {
  const [initial] = useState(() => {
    const query = new URLSearchParams(window.location.search);
    return { run: query.get('run') ?? '', event: query.get('event') ?? '', datasets: query.get('view') === 'datasets' };
  });
  const [view, setView] = useState<'runs' | 'datasets'>(initial.datasets ? 'datasets' : 'runs');
  const [eventId, setEventId] = useState(initial.event);
  const [picked, setPicked] = useState(initial.run);
  const [chosenDataset, setChosenDataset] = useState('');
  const [datasets, setDatasets] = useState<EvaluationDataset[] | null>(null);
  const [defaults, setDefaults] = useState<EvaluationDefault[]>([]);
  const [savingDefault, setSavingDefault] = useState(false);
  const [defaultError, setDefaultError] = useState('');
  const [runs, setRuns] = useState<EvaluationRun[] | null>(null);
  const [revision, setRevision] = useState(0);
  const [datasetError, setDatasetError] = useState('');
  const [runError, setRunError] = useState('');
  const [notice, setNotice] = useState('');
  const [worker, setWorker] = useState<OperationsStatus | null>();
  const dataset = datasets?.find(item => item.dataset_version_id === chosenDataset) ?? datasets?.[0];
  const runId = picked || runs?.[0]?.run_id || '';
  const workerStatus = worker === undefined ? 'Checking evaluation worker...' : worker === null ? 'Evaluation worker status unavailable'
    : !worker.document_worker.ready ? worker.workflow_worker_on_demand ? 'Evaluation worker starts when work is queued' : 'Evaluation worker offline; run make worker'
    : !worker.document_worker.evaluations_configured ? 'Evaluation worker needs a local model' : 'Evaluation worker ready';

  useEffect(() => {
    const abort = new AbortController();
    evaluationDatasets(abort.signal).then(result => {
      if (!abort.signal.aborted) { setDatasets(result); setDatasetError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setDatasetError(messageOf(issue)); });
    return () => abort.abort();
  }, [revision]);

  useEffect(() => {
    const abort = new AbortController();
    evaluationDefaults(abort.signal).then(result => {
      if (!abort.signal.aborted) { setDefaults(result); setDefaultError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setDefaultError(messageOf(issue)); });
    return () => abort.abort();
  }, [revision]);

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    async function read() {
      let delay = 5000;
      try {
        const result = await evaluationRuns(abort.signal, eventId);
        if (abort.signal.aborted) return;
        setRuns(result); setRunError('');
        const pending = result.some(run => run.status === 'running' || run.status === 'queued') || Boolean(eventId && !result.length);
        if (pending) delay = 1400;
      } catch (issue) {
        if (!abort.signal.aborted) setRunError(messageOf(issue));
      } finally {
        if (!abort.signal.aborted) timer = window.setTimeout(read, delay);
      }
    }
    void read();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [eventId, revision]);

  useEffect(() => {
    if (view !== 'runs') return;
    const abort = new AbortController();
    let timer: number;
    async function readWorker() {
      try {
        const status = await operationsStatus(abort.signal);
        if (!abort.signal.aborted) setWorker(status);
      } catch {
        if (!abort.signal.aborted) setWorker(null);
      } finally {
        if (!abort.signal.aborted) timer = window.setTimeout(readWorker, 5000);
      }
    }
    void readWorker();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [revision, view]);

  function queued(run: EvaluationRun) {
    if (eventId) { setEventId(''); window.history.replaceState(null, '', '/evaluations'); }
    setPicked(run.run_id); setRevision(current => current + 1); setView('runs');
  }

  async function chooseDefault(item: EvaluationDataset) {
    if (savingDefault) return;
    setSavingDefault(true); setDefaultError('');
    try {
      const next = await setEvaluationDefault(item.route, item.dataset_version_id);
      setDefaults(current => [...current.filter(value => value.route !== item.route), next]);
      setNotice(`Set the ${item.route === 'chat' ? 'Chat' : 'RAG'} evaluation default to version ${next.version} of ${next.name}.`);
    } catch (issue) { setDefaultError(messageOf(issue)); }
    finally { setSavingDefault(false); }
  }

  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Evaluation Studio</h1></div>
      <div className="evaluation-actions">
        <div className="segments" aria-label="Evaluation views">
          <button className={view === 'runs' ? 'active' : ''} type="button" aria-pressed={view === 'runs'} onClick={() => setView('runs')}><ClipboardList size={14} /> Runs</button>
          <button className={view === 'datasets' ? 'active' : ''} type="button" aria-pressed={view === 'datasets'} onClick={() => setView('datasets')}><Database size={14} /> Datasets</button>
        </div>
        <button className="icon-button" type="button" aria-label="Refresh evaluations" title="Refresh evaluations" onClick={() => setRevision(current => current + 1)}><RefreshCw size={15} /></button>
      </div>
    </header>
    {datasetError && <EvaluationIssue message={datasetError} />}
    {defaultError && <EvaluationIssue message={defaultError} />}
    {notice && <p className="quiet prompt-notice" role="status">{notice}</p>}
    {view === 'datasets' ? <Datasets datasets={datasets} unavailable={Boolean(datasetError)} defaults={defaults} savingDefault={savingDefault} onDefault={item => void chooseDefault(item)} onSaved={item => {
      setChosenDataset(item.dataset_version_id); setRevision(current => current + 1); setNotice(`Registered version ${item.version} of ${item.name}.`);
    }} /> : <>
      {runError && <EvaluationIssue message={runError} />}
      <p className="quiet prompt-notice" role="status">{workerStatus}</p>
      {dataset && <details className="surface evaluation-new">
        <summary>New comparison</summary>
        <div className="evaluation-body evaluation-dataset-picker"><label>Dataset version<select value={dataset.dataset_version_id}
          onChange={event => setChosenDataset(event.target.value)}>
          {datasets?.map(item => <option value={item.dataset_version_id} key={item.dataset_version_id}>
            {item.name} v{item.version} / {routeLabels[item.route]}
          </option>)}
        </select></label></div>
        <RunForm dataset={dataset} models={models} preferredModel={preferredModel} onQueued={queued} key={dataset.dataset_version_id} />
      </details>}
      <div className="evaluation-workspace">
        <aside className="surface evaluation-runs" aria-label="Evaluation runs">
          <div className="panel-heading evaluation-wrap"><h2>Runs</h2><div className="evaluation-actions">
            {eventId && <a className="span-link" href="/evaluations">All runs</a>}
            <a className="span-link" href={runId ? `/operations?run=${encodeURIComponent(runId)}` : '/operations'}>Operations</a></div></div>
          {runs?.length ? <ul>{runs.map(run => <li key={run.run_id}>
            <button type="button" aria-pressed={run.run_id === runId} onClick={() => setPicked(run.run_id)}>
              <strong>{run.dataset_name}</strong>
              <span className="quiet">Dataset version {run.dataset_version} / v{run.baseline_version} to v{run.candidate_version} / {clock(run.created_at)}</span>
              <TraceState status={run.status} />
            </button></li>)}</ul> : <p className="quiet padded" role="status">
            {runError ? 'Runs unavailable' : runs === null ? 'Loading runs...' : eventId ? 'Waiting for the evaluation worker...' : 'No evaluations yet.'}</p>}
        </aside>
        {runId && <RunMonitor key={`${runId}:${revision}`} runId={runId} recent={runs ?? []} onQueued={queued} />}
      </div>
    </>}
  </>;
}