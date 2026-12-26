import { Activity, BookOpen, CircleAlert, ClipboardCheck, ClipboardList, Cpu, Download, FlaskConical, Play, Power, RefreshCw, RotateCcw, Save, SearchCheck, Square, Trash2, X } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf } from './api';
import { clock, duration, TraceStages, TraceState } from './trace';
import type { TraceView } from './trace';
import { artifactDownload, artifactName, artifactStatus, changeTrainingArtifact, checkHubModel, enableTraining, ollamaTrainingBases, renameTrainingArtifact, stopTraining, submitTraining, trainingArtifacts, trainingDetail, trainingEvents, trainingJobs, trainingModelCard, trainingNames, trainingStatus } from './training-api';
import type { Artifact, Comparison, Dataset, HubCompatibility, JobInput, Loss, ModelCard, OllamaTrainingBase, Setting, TrainingDetail, TrainingJob, TrainingKind, TrainingStage, TrainingStatus } from './training-api';

const stages: Record<TrainingStage, string> = {
  request: 'Request', validate: 'Validate', base: 'Base model', train: 'Fine-tune', compare: 'Compare', register: 'Register',
};
const series: Record<Loss['series'], string> = { pretrain: 'Base training', baseline: 'Frozen-encoder baseline', candidate: 'Fine-tuning' };
const colors: Record<Loss['series'], string> = { pretrain: '#357e6c', baseline: '#5a6ca8', candidate: '#a35b2c' };
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

function TrainingIssue({ text }: { text: string }) {
  return <p className="alert evaluation-issue" role="alert"><CircleAlert size={16} aria-hidden="true" />{text}</p>;
}

function DatasetFields({ dataset }: { dataset: Dataset }) {
  return <><dt>Dataset</dt><dd>{dataset.name} v{dataset.version}</dd><dt>License</dt><dd>{dataset.license}</dd>
    <dt>Modality</dt><dd>{dataset.modality === 'image' ? 'Images' : 'Text'}</dd>
    <dt>Split</dt><dd>{dataset.base_examples ? `${dataset.base_examples} base / ` : ''}{dataset.train_examples} train / {dataset.validation_examples} validation</dd>
    <dt>SHA-256</dt><dd>{dataset.digest}</dd></>;
}

function RecipeFields({ recipe, modality }: { recipe: Artifact['recipe']; modality: Dataset['modality'] }) {
  return <><dt>Base model</dt><dd>{recipe.base_model}</dd><dt>Recipe revision</dt><dd>{recipe.revision}</dd>
    {recipe.huggingface_revision && <><dt>Hub commit</dt><dd>{recipe.huggingface_revision}</dd></>}
    <dt>Fine-tuning</dt><dd>{recipe.epochs} epochs / rate {recipe.learning_rate} / batch {recipe.batch_size}</dd>
    <dt>Base training</dt><dd>{recipe.base_epochs} epochs / rate {recipe.base_learning_rate}</dd>
    <dt>Seed</dt><dd>{recipe.seed}</dd>
    {modality !== 'image' && <><dt>Token limit</dt><dd>{recipe.max_tokens}</dd></>}
    {recipe.lora_rank && <><dt>LoRA rank</dt><dd>{recipe.lora_rank}</dd></>}
  </>;
}

function ArtifactCard({ artifactId, onChanged, onClose }: { artifactId: string; onChanged: () => void; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useId();
  const [card, setCard] = useState<ModelCard>();
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const [pending, setPending] = useState(false);
  useEffect(() => {
    dialog.current?.showModal();
    const abort = new AbortController();
    trainingModelCard(artifactId, abort.signal).then(value => {
      if (!abort.signal.aborted) { setCard(value); setName(artifactName(value.artifact)); }
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [artifactId]);
  const artifact = card?.artifact;

  async function rename(event: FormEvent) {
    event.preventDefault();
    if (!card || card.artifact.deleted_at || pending || !name.trim() || name.trim() === artifactName(card.artifact)) return;
    setPending(true); setError('');
    try {
      const updated = await renameTrainingArtifact(artifactId, name.trim());
      setCard({ ...card, artifact: updated });
      setName(artifactName(updated));
      onChanged();
    } catch (issue) { setError(messageOf(issue)); }
    finally { setPending(false); }
  }

  async function change(action: 'approve' | 'delete') {
    if (!artifact || artifact.deleted_at || pending) return;
    const version = artifactName(artifact);
    const confirmed = window.confirm(action === 'approve' ? `Approve ${version} in the local registry?` :
      `Delete ${version}'s weights and remove it from Models? Its model card and training history will remain.`);
    if (!confirmed) return;
    setPending(true); setError('');
    try {
      await changeTrainingArtifact(artifactId, action);
      onChanged();
      setCard(await trainingModelCard(artifactId));
    } catch (issue) { setError(messageOf(issue)); }
    finally { setPending(false); }
  }

  return <dialog ref={dialog} className="surface artifact-card" aria-labelledby={title} onClose={onClose}>
    <div className="panel-heading"><h2 id={title}><Cpu size={17} /> {artifact ? artifactName(artifact) : 'Model card'}</h2>
      <button className="icon-button" type="button" aria-label="Close model card" title="Close model card"
        onClick={() => dialog.current?.close()}><X size={16} /></button></div>
    {error && <TrainingIssue text={error} />}
    {!card && !error && <p className="quiet padded" role="status">Loading model card...</p>}
    {card && artifact && <div className="evaluation-body">
      <div className="evaluation-actions">
        <span className="quiet" role="status">{pending ? 'Updating version...' : artifactStatus(artifact)}</span>
        {!artifact.deleted_at && !artifact.approved_at && <button className="button compact prompt-primary" type="button" disabled={pending}
          onClick={() => void change('approve')}><ClipboardCheck size={15} /> Approve version</button>}
        {!artifact.deleted_at && <button className="button compact" type="button" disabled={pending}
          onClick={() => void change('delete')}><Trash2 size={15} /> Delete version</button>}
        {artifact.approved_at && artifact.chat_compatible && !artifact.deleted_at && <a className="button compact" href="/models"><Cpu size={15} /> Models</a>}
      </div>
      {!artifact.deleted_at && <>
        <form onSubmit={rename}>
          <label>Model name<input value={name} required maxLength={80} disabled={pending} onChange={event => setName(event.target.value)} /></label>
          <button className="button compact" type="submit" disabled={pending || !name.trim() || name.trim() === artifactName(artifact)}><Save size={15} /> Save name</button>
        </form>
        <div className="evaluation-actions" role="group" aria-label="Download weights">
          <a className="button compact" href={artifactDownload(artifactId, 'base')} download><Download size={15} /> Download base</a>
          {artifact.kind === 'adapter' && <a className="button compact" href={artifactDownload(artifactId, 'adapter')} download><Download size={15} /> Download LoRA</a>}
          <a className="button compact" href={artifactDownload(artifactId, 'trained')} download><Download size={15} /> Download trained model</a>
        </div>
      </>}
      <dl className="trace-fields"><DatasetFields dataset={artifact.dataset} />
        <dt>Dataset provenance</dt><dd>{artifact.dataset.provenance}</dd>
        <RecipeFields recipe={artifact.recipe} modality={artifact.dataset.modality} />
        <dt>Trained at</dt><dd>{new Date(card.trained_at).toLocaleString()}</dd>
        {artifact.approved_at && <><dt>Approved at</dt><dd>{new Date(artifact.approved_at).toLocaleString()}</dd></>}
        {artifact.imported_at && <><dt>Imported at</dt><dd>{new Date(artifact.imported_at).toLocaleString()}</dd></>}
        {artifact.deleted_at && <><dt>Deleted at</dt><dd>{new Date(artifact.deleted_at).toLocaleString()}</dd></>}
        <dt>Training device</dt><dd>{card.device?.toUpperCase() ?? 'Not recorded'}</dd>
        <dt>Chat compatibility</dt><dd>{artifact.chat_compatible ? 'Single-turn text' : 'Classification only'}</dd>
        {Object.keys(card.libraries).length > 0 && <><dt>Libraries</dt><dd>{Object.entries(card.libraries).map(([name, version]) => `${name} ${version}`).join(', ')}</dd></>}
        {card.comparison && <><dt>Held-out matches</dt><dd>{card.comparison.baseline.correct}/{card.comparison.baseline.total} baseline / {card.comparison.candidate.correct}/{card.comparison.candidate.total} fine-tuned</dd></>}
        <dt>Trainable parameters</dt><dd>{artifact.trainable_parameters.toLocaleString()} / {artifact.total_parameters.toLocaleString()}</dd>
        <dt>Artifact ID</dt><dd>{artifact.artifact_id}</dd><dt>Artifact SHA-256</dt><dd>{artifact.digest}</dd>
        <dt>Base SHA-256</dt><dd>{artifact.base_digest}</dd>
      </dl>
      <a className="span-link" href={`/model-lab?run=${encodeURIComponent(artifact.training_run_id)}`}>Open training run</a>
    </div>}
  </dialog>;
}

function LossCurve({ points }: { points: Loss[] }) {
  const maxEpoch = Math.max(...points.map(point => point.epochs));
  const maxLoss = Math.max(0.001, ...points.map(point => point.loss));
  const lines = (Object.keys(series) as Loss['series'][]).map(name => ({ name, points: points.filter(point => point.series === name) }))
    .filter(line => line.points.length);
  return <details className="evaluation-disclosure" open>
    <summary>Training loss and checkpoints</summary>
    <figure className="training-figure">
      <svg viewBox="0 0 390 118" className="training-curve" role="img" aria-label="Training loss by epoch; numerical values follow in the table">
        <path className="training-axis" d="M30 8 V94 H380" fill="none" />
        <text x="26" y="15" textAnchor="end">{maxLoss.toFixed(1)}</text><text x="26" y="97" textAnchor="end">0</text>
        <text x="30" y="110">0</text><text x="380" y="110" textAnchor="end">Epoch {maxEpoch}</text>
        {lines.map(line => {
          const coords = line.points.map(point => `${30 + 350 * point.epoch / maxEpoch},${94 - 84 * point.loss / maxLoss}`);
          return <g key={line.name} fill={colors[line.name]}>
            <polyline points={coords.join(' ')} stroke={colors[line.name]} strokeWidth="2" fill="none" />
            {line.points.map((point, index) => <circle key={point.epoch} cx={coords[index].split(',')[0]} cy={coords[index].split(',')[1]}
              r={point.checkpoint ? 3.5 : 1.5} />)}
          </g>;
        })}
      </svg>
      <figcaption className="evaluation-actions">{lines.map(line => <span key={line.name} className="quiet training-legend">
        <span aria-hidden="true" style={{ backgroundColor: colors[line.name] }} />{series[line.name]}</span>)}</figcaption>
    </figure>
    <details className="training-numbers"><summary>Loss values</summary><div className="trace-table"><table>
      <thead><tr><th scope="col">Series</th><th scope="col">Epoch</th><th scope="col">Loss</th><th scope="col">Artifact</th></tr></thead>
      <tbody>{points.map(point => <tr key={`${point.series}:${point.epoch}`}><th scope="row">{series[point.series]}</th>
        <td>{point.epoch} / {point.epochs}</td><td>{point.loss.toFixed(4)}</td><td>{point.checkpoint ? 'Checkpoint' : '-'}</td></tr>)}</tbody>
    </table></div></details>
  </details>;
}

function JobTrace({ detail }: { detail: TrainingDetail }) {
  const [view, setView] = useState<TraceView>('graph');
  const [picked, setPicked] = useState<TrainingStage>('request');
  const detailsId = useId();
  const { run, events } = detail;
  const config = run.config_snapshot;
  const recipe = config.recipe;
  const steps = new Map(events.map(event => [event.stage, event]));
  const selected = steps.get(picked);
  const losses = events.flatMap(event => event.progress ? [event.progress] : []);
  const link = `/model-lab?run=${encodeURIComponent(run.run_id)}`;
  return <section className="surface" aria-label="Training workflow trace">
    <div className="panel-heading evaluation-row"><h2><Activity size={17} /> Job trace</h2>
      <a className="span-link" href={link} target="_blank" rel="noopener noreferrer">Open saved trace</a></div>
    <TraceStages steps={(Object.keys(stages) as TrainingStage[]).map(id => ({ id, label: stages[id],
      status: steps.get(id)?.status ?? (id === 'request' ? run.status : 'not_run'), durationMs: steps.get(id)?.duration_ms }))}
      selected={picked} detailsId={detailsId} onSelect={setPicked} indicator={<TraceState status={run.status} />} view={view} onViewChange={setView} />
    <div id={detailsId} className="trace-detail"><h3>{stages[picked]}</h3>
      {selected ? <dl className="trace-fields"><dt>Status</dt><dd><TraceState status={selected.status} /></dd>
        <dt>Observed</dt><dd>{clock(selected.timestamp)} / {duration(selected.duration_ms)}</dd>
        {selected.progress && <><dt>Progress</dt><dd>{series[selected.progress.series]} / epoch {selected.progress.epoch} of {selected.progress.epochs}</dd></>}
        {selected.problem && <><dt>Failure</dt><dd>{selected.problem.message}</dd></>}
      </dl> : <p className="quiet">No recorded events for this stage.</p>}
    </div>
    <div className="evaluation-body">
      {losses.length > 0 && <LossCurve points={losses} />}
      <details className="evaluation-disclosure"><summary>Pinned configuration</summary>
        <dl className="trace-fields"><DatasetFields dataset={config.dataset} />
          <RecipeFields recipe={recipe} modality={config.dataset.modality} />
          <dt>Backend</dt><dd>{config.device ?? 'Waiting for worker'}</dd>
          {Object.entries(config.libraries).map(([name, version]) => <div className="document-metadata-pair" key={name}><dt>{name}</dt><dd>{version}</dd></div>)}
          {config.source_artifact_id && <><dt>Source artifact</dt><dd>{config.source_artifact_id}</dd></>}
        </dl>
      </details>
    </div>
  </section>;
}

function HeldOut({ report, artifact, run }: { report: Comparison; artifact: Artifact | null; run: TrainingJob }) {
  return <section className="surface training-section" aria-label="Held-out comparison">
    <div className="panel-heading evaluation-row"><h2><ClipboardList size={17} /> Held-out comparison</h2>
      <div className="evaluation-actions"><a className="button compact" href={`/operations?run=${encodeURIComponent(run.run_id)}`}>Operations</a>
        <a className="button compact" href={`/api/training/jobs/${encodeURIComponent(run.run_id)}`} download={`training-${run.run_id}.json`}>JSON</a></div></div>
    <div className="evaluation-body">
      <p className="quiet">{report.metric === 'format_exact_match' ? 'Exact text match' : 'Classification accuracy'}</p>
      <dl className="evaluation-metrics">
        <div><dt>Baseline matches</dt><dd>{report.baseline.correct} / {report.baseline.total}</dd></div>
        <div><dt>Candidate matches</dt><dd>{report.candidate.correct} / {report.candidate.total}</dd></div>
        <div><dt>Baseline loss</dt><dd>{report.baseline.loss.toFixed(4)}</dd></div>
        <div><dt>Candidate loss</dt><dd>{report.candidate.loss.toFixed(4)}</dd></div>
      </dl>
      <div className="trace-table"><table><thead><tr><th scope="col">{run.config_snapshot.dataset.modality === 'image' ? 'Image file' : 'Prompt'}</th><th scope="col">Expected</th><th scope="col">Baseline</th><th scope="col">Candidate</th></tr></thead>
        <tbody>{report.cases.map(item => <tr key={item.prompt}><th scope="row">{item.prompt}</th><td>{item.expected}</td><td>{item.baseline || '-'}</td><td>{item.candidate || '-'}</td></tr>)}</tbody>
      </table></div>
      {artifact && <details className="evaluation-disclosure"><summary>{trainingNames[artifact.kind]} v{artifact.version} / artifact lineage</summary>
        <dl className="trace-fields"><dt>Artifact ID</dt><dd>{artifact.artifact_id}</dd><dt>Artifact SHA-256</dt><dd>{artifact.digest}</dd>
          <dt>Base SHA-256</dt><dd>{artifact.base_digest}</dd><dt>Trainable parameters</dt><dd>{artifact.trainable_parameters.toLocaleString()} / {artifact.total_parameters.toLocaleString()}</dd>
        </dl></details>}
      {artifact && <a className="span-link" href={`/model-lab?artifact=${encodeURIComponent(artifact.artifact_id)}`}><Cpu size={14} /> Open model card</a>}
    </div>
  </section>;
}

export function TrainingLab({ onArtifactsChanged }: { onArtifactsChanged: () => void }) {
  const [kind, setKind] = useState<TrainingKind>('classifier');
  const [baseId, setBaseId] = useState('');
  const [baseSource, setBaseSource] = useState<'bundled' | 'huggingface'>('bundled');
  const [hubModel, setHubModel] = useState('');
  const [hubCheck, setHubCheck] = useState<HubCompatibility>();
  const [hubError, setHubError] = useState('');
  const [checkingHub, setCheckingHub] = useState(false);
  const [inputs, setInputs] = useState<Partial<Record<Setting, string>>>({});
  const [source, setSource] = useState<'example' | 'upload'>('example');
  const [upload, setUpload] = useState<File>();
  const [fileError, setFileError] = useState('');
  const [backend, setBackend] = useState<TrainingStatus | null>(null);
  const [ollamaBases, setOllamaBases] = useState<OllamaTrainingBase[]>();
  const [ollamaError, setOllamaError] = useState('');
  const [jobs, setJobs] = useState<TrainingJob[]>([]);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [artifactId, setArtifactId] = useState(() => new URLSearchParams(window.location.search).get('artifact') ?? '');
  const [runId, setRunId] = useState(() => new URLSearchParams(window.location.search).get('run') ?? '');
  const [detail, setDetail] = useState<TrainingDetail | null>(null);
  const [refresh, setRefresh] = useState(0);
  const [history, setHistory] = useState(0);
  const [statusError, setStatusError] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [traceError, setTraceError] = useState('');
  const [actionError, setActionError] = useState('');
  const [busy, setBusy] = useState(false);
  const attempt = useRef<{ input: string; key: string; dataset?: File } | null>(null);
  const hubRequest = useRef<AbortController | null>(null);
  const models = backend?.models?.filter(model => model.kind === kind) ?? [];
  const model = models.find(choice => choice.model_id === baseId) ?? models[0];
  const fromHub = baseSource === 'huggingface';
  const modality = fromHub ? 'text' : model?.modality;
  const controls = fromHub ? backend?.huggingface_controls?.[kind] : model?.controls;
  const useUpload = modality === 'image' || source === 'upload';
  const hubId = hubModel.trim();
  const tokenControl = controls?.find(control => control.name === 'max_tokens');
  const hubTokens = Number(inputs.max_tokens ?? tokenControl?.default);
  const checkedHub = hubCheck?.huggingface_model === hubId && hubCheck.kind === kind && hubCheck.max_tokens === hubTokens ? hubCheck : undefined;
  const canChooseBase = fromHub ? Boolean(backend?.huggingface_downloads && checkedHub) : Boolean(model);
  const canCheckHub = Boolean(fromHub && hubId && tokenControl && Number.isInteger(hubTokens)
    && hubTokens >= tokenControl.minimum && hubTokens <= tokenControl.maximum && backend?.huggingface_downloads
    && backend.problem?.code !== 'training_environment' && !statusError && !busy && !checkingHub);
  const loaded = backend?.models?.find(choice => choice.model_id === backend.loaded_base_model);
  const dataset = backend?.datasets.find(item => item.kind === kind);
  const active = detail?.run.run_id === runId ? detail : null;

  useEffect(() => () => hubRequest.current?.abort(), []);

  useEffect(() => {
    const abort = new AbortController();
    let timer: number;
    async function readStatus() {
      try {
        const status = await trainingStatus(abort.signal);
        if (!abort.signal.aborted) { setBackend(status); setStatusError(''); }
      } catch (issue) {
        if (!abort.signal.aborted) setStatusError(messageOf(issue));
      } finally {
        if (!abort.signal.aborted) timer = window.setTimeout(readStatus, 2500);
      }
    }
    void readStatus();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [refresh]);

  useEffect(() => {
    const abort = new AbortController();
    ollamaTrainingBases(abort.signal).then(result => {
      if (!abort.signal.aborted) { setOllamaBases(result); setOllamaError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setOllamaError(messageOf(issue)); });
    return () => abort.abort();
  }, [refresh]);

  useEffect(() => {
    const abort = new AbortController();
    Promise.all([trainingJobs(abort.signal), trainingArtifacts(abort.signal)]).then(([runs, items]) => {
      if (abort.signal.aborted) return;
      setJobs(runs); setArtifacts(items); setCatalogError('');
      setRunId(value => value || runs[0]?.run_id || '');
    }).catch(error => { if (!abort.signal.aborted) setCatalogError(messageOf(error)); });
    return () => abort.abort();
  }, [refresh, history]);

  useEffect(() => {
    if (!runId) return;
    const abort = new AbortController();
    setTraceError('');
    async function observe() {
      const initial = await trainingDetail(runId, abort.signal);
      if (abort.signal.aborted) return;
      setDetail(initial);
      if (initial.run.status !== 'queued' && initial.run.status !== 'running') return;
      await trainingEvents(runId, initial.events.at(-1)?.sequence ?? 0, abort.signal, event => {
        setDetail(previous => previous?.run.run_id === runId ? { ...previous, events: [...previous.events, event],
          run: previous.run.status === 'queued' && event.stage === 'request' ? { ...previous.run, status: 'running' } : previous.run } : previous);
      });
      const saved = await trainingDetail(runId, abort.signal);
      if (!abort.signal.aborted) { setDetail(saved); setHistory(value => value + 1); }
    }
    observe().catch(error => { if (!abort.signal.aborted) setTraceError(messageOf(error)); });
    return () => abort.abort();
  }, [runId, refresh]);

  function resetHubCheck() { setHubCheck(undefined); setHubError(''); }

  async function checkModel() {
    if (!canCheckHub || hubRequest.current) return;
    const abort = new AbortController();
    hubRequest.current = abort;
    resetHubCheck(); setCheckingHub(true);
    try {
      const result = await checkHubModel({ kind, huggingface_model: hubId, max_tokens: hubTokens }, abort.signal);
      if (!abort.signal.aborted) setHubCheck(result);
    } catch (issue) {
      if (!abort.signal.aborted) setHubError(messageOf(issue));
    } finally {
      hubRequest.current = null;
      if (!abort.signal.aborted) setCheckingHub(false);
    }
  }

  async function setWorker(enable: boolean) {
    if (busy || (enable && !model)) return;
    setBusy(true); setActionError('');
    try {
      const state = enable && model ? await enableTraining({ kind, base_model_id: model.model_id }) : await stopTraining();
      setBackend(state);
      setRefresh(value => value + 1);
    } catch (issue) { setActionError(messageOf(issue)); }
    finally { setBusy(false); }
  }

  async function submit(path: string, body?: JobInput, file?: File) {
    if (busy || !backend || statusError || backend.problem?.code === 'training_environment') return;
    const input = JSON.stringify([path, body]);
    if (attempt.current?.input !== input || attempt.current?.dataset !== file) attempt.current = { input, key: crypto.randomUUID(), dataset: file };
    setBusy(true); setActionError('');
    try {
      const result = await submitTraining(path, attempt.current.key, body, file);
      attempt.current = null;
      setRunId(result.run_id);
      setHistory(value => value + 1);
      setRefresh(value => value + 1);
    } catch (error) { setActionError(messageOf(error)); }
    finally { setBusy(false); }
  }

  function queue(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const dataName = useUpload ? upload?.name : dataset && `${dataset.name} v${dataset.version}`;
    if (!canChooseBase || !controls || !dataName) return;
    const confirmation = fromHub ? `Download ${hubId} at commit ${checkedHub?.huggingface_revision.slice(0, 12)} and train on ${dataName}?` : `Train ${model?.name} on ${dataName}?`;
    if (!window.confirm(confirmation)) return;
    const values = Object.fromEntries(controls.map(control => [control.name, Number(inputs[control.name] ?? control.default)]));
    const base = fromHub ? { huggingface_model: hubId, huggingface_revision: checkedHub?.huggingface_revision } : { base_model_id: model?.model_id };
    void submit('/jobs', { kind, ...base, ...values }, useUpload ? upload : undefined);
  }

  const disabled = busy || !backend || Boolean(statusError) || backend.problem?.code === 'training_environment';
  const queued = jobs.some(job => job.status === 'queued' || job.status === 'running');
  const workerIssue = !backend?.starting && backend?.problem?.code !== 'training_worker_offline' ? backend?.problem?.message : undefined;
  const missingCatalog = backend && !model && !workerIssue;
  return <>
    <header className="page-heading"><div><p className="eyebrow">Workbench</p><h1>Model Lab</h1></div>
      <div className="evaluation-actions">
        <a className="button compact" href="/models"><Cpu size={15} /> Local models</a>
        <button className="icon-button" type="button" aria-label="Refresh training jobs" title="Refresh training jobs"
          onClick={() => setRefresh(value => value + 1)}><RefreshCw size={16} /></button></div></header>
    {(actionError || statusError || catalogError || traceError) && <TrainingIssue text={actionError || statusError || catalogError || traceError} />}
    <div className="workspace training-workspace">
      <div className="evaluation-detail">
        <section className="surface" aria-label="Queue fine-tuning">
          <div className="panel-heading evaluation-row"><h2><FlaskConical size={17} /> Fine-tuning</h2>
            <div className="evaluation-actions">
              <span className="quiet" role="status">{statusError || workerIssue || missingCatalog ? 'Worker unavailable' : backend?.ready ? `Worker ready / ${backend.device?.toUpperCase()}` : backend?.starting ? 'Loading base model...' : backend ? 'Worker stopped' : 'Checking backend...'}</span>
              {!backend?.ready && !fromHub && <button className="button compact" type="button"
                disabled={busy || !model || backend?.starting || Boolean(statusError) || backend?.problem?.code === 'training_environment'}
                onClick={() => void setWorker(true)}><Power size={16} /> {backend?.starting ? 'Starting worker...' : 'Enable Model Lab'}</button>}
              {backend?.managed && backend.ready && <button className="button compact" type="button" disabled={busy || queued || Boolean(statusError)}
                title={queued ? 'Wait for pending jobs to finish' : 'Stop the Model Lab worker'} onClick={() => void setWorker(false)}><Square size={15} /> Stop worker</button>}
            </div>
          </div>
          <form className="evaluation-body" onSubmit={queue}>
            {workerIssue && <TrainingIssue text={workerIssue} />}
            {missingCatalog && <TrainingIssue text="No compatible bases were returned. Restart make api from this checkout, then refresh Model Lab." />}
            <label>Recipe<select value={kind} disabled={busy || checkingHub || backend?.starting} onChange={event => {
              setKind(event.target.value as TrainingKind); setBaseId(''); setInputs({}); setUpload(undefined); setFileError(''); resetHubCheck();
            }}>
              {Object.entries(trainingNames).map(([value, title]) => <option key={value} value={value}>{title}</option>)}
            </select></label>
            <label>Base source<select value={baseSource} disabled={busy || checkingHub} onChange={event => {
              setBaseSource(event.target.value === 'huggingface' ? 'huggingface' : 'bundled');
              setInputs({}); setUpload(undefined); setFileError(''); setActionError(''); resetHubCheck();
            }}><option value="bundled">Bundled models</option><option value="huggingface">Hugging Face</option></select></label>
            {fromHub ? <div>
              <div className="training-hub-field">
                <label>Hugging Face model ID<input value={hubModel} placeholder="organization/model-name" maxLength={193} required disabled={busy || checkingHub}
                  spellCheck={false} onChange={event => { setHubModel(event.target.value); resetHubCheck(); }} /></label>
                <button className="button" type="button" disabled={!canCheckHub} onClick={() => void checkModel()}>
                  <SearchCheck size={15} /> {checkingHub ? 'Checking...' : 'Check model'}</button>
              </div>
              {backend && !backend.huggingface_downloads && <p className="quiet" role="status">Hub downloads are disabled in local configuration.</p>}
              {hubError && <TrainingIssue text={hubError} />}
              {checkedHub && <p className="quiet" role="status">Compatible checkpoint / {checkedHub.parameter_count.toLocaleString()} parameters / {' '}
                {(checkedHub.download_bytes / 1024 ** 2).toFixed(2)} MiB / commit {checkedHub.huggingface_revision.slice(0, 12)}</p>}
            </div> : <label>Base model<select value={model?.model_id ?? ''} disabled={!model || busy || backend?.starting} onChange={event => {
              const next = models.find(choice => choice.model_id === event.target.value);
              if (next?.modality !== model?.modality) { setUpload(undefined); setFileError(''); }
              setBaseId(event.target.value); setInputs({});
            }}>
              {!model && <option value="">No bases loaded</option>}
              {(['text', 'image'] as const).map(modality => <optgroup key={modality} label={modality === 'text' ? 'Text' : 'Images'}>
                {models.filter(choice => choice.modality === modality).map(choice => <option key={choice.model_id} value={choice.model_id}>
                  {choice.name}{choice.image_size ? ` / ${choice.image_size} px` : ''}</option>)}
              </optgroup>)}
            </select></label>}
            <details className="evaluation-disclosure">
              <summary>Installed Ollama models{ollamaBases ? ` (${ollamaBases.length})` : ''}</summary>
              {ollamaError ? <TrainingIssue text={ollamaError} /> : ollamaBases?.length ? <dl className="trace-fields">
                {ollamaBases.map(item => <div className="document-metadata-pair" key={item.name}>
                  <dt>{item.name}</dt><dd>{[item.family, item.format?.toUpperCase(), item.quantization].filter(Boolean).join(' / ')}
                    <span className="policy-match-keys">{item.reason}</span></dd>
                </div>)}
              </dl> : <p className="quiet">{ollamaBases ? 'No installed Ollama tags.' : 'Checking installed models...'}</p>}
            </details>
            {loaded && backend?.ready && !fromHub && <p className="quiet">Worker startup base: {loaded.name}</p>}
            {modality === 'text' && <label>Dataset source<select value={source} disabled={busy} onChange={event => {
              setSource(event.target.value as typeof source); setUpload(undefined); setFileError('');
            }}><option value="example">Bundled example</option><option value="upload">Upload dataset</option></select></label>}
            {modality && <div className="evaluation-actions">
              {modality === 'text' && <a className="button compact" href={`/api/training/datasets/${kind}/example`} target="_blank" rel="noopener noreferrer">
                <BookOpen size={15} /> View example dataset</a>}
              <a className="button compact" href={`/api/training/datasets/${kind}/example?modality=${modality}&download=true`} download>
                <Download size={15} /> Download example dataset</a>
            </div>}
            {useUpload && modality && <div>
              <label>{modality === 'image' ? 'Image dataset (ZIP)' : 'Text dataset (JSON)'}
                <input key={`${kind}-${modality}-${baseSource}`} type="file" accept={modality === 'image' ? '.zip,application/zip' : '.json,application/json'}
                  required disabled={busy} onChange={event => {
                    const file = event.target.files?.[0];
                    const invalid = file && (file.size === 0 || file.size > MAX_UPLOAD_BYTES);
                    setFileError(invalid ? 'Choose a nonempty dataset of at most 10 MiB.' : '');
                    setUpload(invalid ? undefined : file);
                  }} />
              </label>
              <a className="span-link" href="/api/guides/docs/workflows/model-and-training.md#dataset-formats" target="_blank" rel="noopener noreferrer"><BookOpen size={14} /> Dataset format</a>
              {fileError && <TrainingIssue text={fileError} />}
            </div>}
            {!useUpload && dataset && <dl className="trace-fields"><DatasetFields dataset={dataset} /></dl>}
            <div className="prompt-pair">
              {controls?.map(control => <label key={control.name}>{control.label}
                <input type="number" min={control.minimum} max={control.maximum} step={control.integer ? 1 : 'any'} required disabled={busy || checkingHub}
                  value={inputs[control.name] ?? String(control.default)} onChange={event => {
                    setInputs(current => ({ ...current, [control.name]: event.target.value }));
                    if (control.name === 'max_tokens') resetHubCheck();
                  }} />
              </label>)}
            </div>
            <div className="evaluation-actions"><button className="button prompt-primary" type="submit" disabled={disabled || !canChooseBase || !controls || !(useUpload ? upload : dataset)}>
              <Play size={15} /> {busy ? 'Queuing...' : 'Queue training'}</button></div>
          </form>
        </section>
        <section className="surface" aria-label="Training job history">
          <div className="panel-heading"><h2><ClipboardList size={17} /> Jobs</h2></div>
          <div className="evaluation-body"><label>Inspect run<select value={runId} onChange={event => setRunId(event.target.value)} disabled={!jobs.length}>
            {!runId && <option value="">No job selected</option>}
            {runId && !jobs.some(job => job.run_id === runId) && <option value={runId}>Saved run / {runId.slice(0, 8)}</option>}
            {jobs.map(job => <option key={job.run_id} value={job.run_id}>{trainingNames[job.config_snapshot.recipe.kind]} / {job.config_snapshot.operation} / {job.status} / {job.run_id.slice(0, 8)}</option>)}
          </select></label>
          {active?.run.problem && <TrainingIssue text={active.run.problem.message} />}
          {active?.run.status === 'failed' && <div className="evaluation-actions"><button type="button" className="button compact" disabled={disabled}
            onClick={() => { if (window.confirm('Retry with the original dataset and settings?')) void submit(`/jobs/${encodeURIComponent(runId)}/retry`); }}>
            <RotateCcw size={14} /> Retry with pinned inputs</button></div>}
          </div>
        </section>
      </div>
      {active ? <JobTrace key={runId} detail={active} /> : <section className="surface" aria-label="Training workflow trace">
        <div className="panel-heading"><h2><Activity size={17} /> Job trace</h2></div>
        <p className="quiet padded" role="status">{runId && !traceError ? 'Opening saved job...' : 'No job selected.'}</p></section>}
    </div>
    {active?.comparison && <HeldOut report={active.comparison} artifact={active.artifact} run={active.run} />}
    <section className="surface training-section" aria-label="Training artifact registry">
      <div className="panel-heading"><h2><Cpu size={17} /> Artifact registry</h2></div>
      {artifacts.length ? <div className="trace-table"><table><thead><tr><th scope="col">Artifact</th><th scope="col">Base model</th><th scope="col">Dataset</th><th scope="col">Status</th><th scope="col">Action</th></tr></thead>
        <tbody>{artifacts.map(item => <tr key={item.artifact_id}><th scope="row"><a href={`/model-lab?artifact=${encodeURIComponent(item.artifact_id)}`}
          onClick={event => { if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) { event.preventDefault(); setArtifactId(item.artifact_id); } }}>
          {artifactName(item)}</a></th><td>{item.recipe.base_model}</td><td>{item.dataset.name} v{item.dataset.version}</td><td>{artifactStatus(item)}</td>
          <td><button type="button" className="button compact" disabled={disabled} onClick={() => {
            if (window.confirm(`Reload ${trainingNames[item.kind]} v${item.version} for a held-out comparison?`)) void submit(`/artifacts/${encodeURIComponent(item.artifact_id)}/compare`);
          }}><Play size={13} /> Reload and compare</button></td></tr>)}</tbody>
      </table></div> : <p className="quiet padded">No registered training artifacts.</p>}
    </section>
    {artifactId && <ArtifactCard key={artifactId} artifactId={artifactId} onChanged={() => {
      setHistory(value => value + 1); onArtifactsChanged();
    }} onClose={() => setArtifactId('')} />}
  </>;
}