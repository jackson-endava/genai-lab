import { Activity, BookOpen, CircleAlert, ClipboardCheck, ClipboardList, Cpu, Download, FlaskConical, Play, Plus, Power, RefreshCw, RotateCcw, Save, SearchCheck, Square, Trash2, X } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf } from './api';
import { clock, duration, TraceStages, TraceState } from './trace';
import type { TraceView } from './trace';
import { artifactDownload, artifactName, artifactStatus, changeTrainingArtifact, checkHubModel, checkTrainingDataset, enableTraining, renameTrainingArtifact, stopTraining, submitTraining, trainingArtifacts, trainingDetail, trainingEvents, trainingJobs, trainingModelCard, trainingStatus } from './training-api';
import type { Artifact, Comparison, Dataset, DatasetCheck, DatasetFormat, DatasetImport, DatasetSplit, DatasetTextMode, HubCompatibility, JobInput, Loss, ModelCard, Setting, TrainingDetail, TrainingJob, TrainingStage, TrainingStatus } from './training-api';

const stages: Record<TrainingStage, string> = {
  request: 'Request', validate: 'Validate', base: 'Base model', train: 'Fine-tune', compare: 'Compare', register: 'Register',
};
const series: Record<Loss['series'], string> = { pretrain: 'Base training', baseline: 'Frozen-encoder baseline', candidate: 'Fine-tuning' };
const colors: Record<Loss['series'], string> = { pretrain: '#357e6c', baseline: '#5a6ca8', candidate: '#a35b2c' };
const datasetFormats: Record<DatasetFormat, string> = { auto: 'Auto-detect', json: 'JSON', jsonl: 'JSON Lines', csv: 'CSV', tsv: 'TSV', parquet: 'Parquet' };
const defaultMapping: DatasetImport = { format: 'auto' };
const defaultPercentages = { train: '80', validation: '10', test: '10' };
const splitLabels = { train: 'Training', validation: 'Validation', test: 'Test' };
const splitNames = Object.keys(splitLabels) as (keyof typeof splitLabels)[];

function fileSize(bytes: number) {
  const [divisor, unit] = bytes >= 1024 ** 3 ? [1024 ** 3, 'GiB'] as const : bytes >= 1024 ** 2 ? [1024 ** 2, 'MiB'] as const : [1024, 'KiB'] as const;
  return `${(bytes / divisor).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${unit}`;
}

function TrainingIssue({ text }: { text: string }) {
  return <p className="alert evaluation-issue" role="alert"><CircleAlert size={16} aria-hidden="true" />{text}</p>;
}

function DatasetFields({ dataset }: { dataset: Dataset }) {
  return <><dt>Dataset</dt><dd>{dataset.name} v{dataset.version}</dd><dt>License</dt><dd>{dataset.license}</dd>
    <dt>Modality</dt><dd>{dataset.modality === 'image' ? 'Images' : 'Text'}</dd>
    {dataset.upload_bytes && <><dt>Dataset size</dt><dd>{fileSize(dataset.upload_bytes)}</dd></>}
    <dt>Split</dt><dd>{dataset.train_examples ? [dataset.base_examples ? `${dataset.base_examples} base` : '',
      `${dataset.train_examples} train`, `${dataset.validation_examples} validation`, dataset.test_examples ? `${dataset.test_examples} test` : ''].filter(Boolean).join(' / ') : 'Not validated'}</dd>
    <dt>SHA-256</dt><dd>{dataset.digest}</dd></>;
}

function datasetFormat(file: File, format: DatasetFormat) {
  if (format !== 'auto') return format;
  const extension = file.name.split('.').at(-1)?.toLowerCase();
  if (extension === 'ndjson') return 'jsonl';
  return extension && ['json', 'jsonl', 'csv', 'tsv', 'parquet'].includes(extension) ? extension as DatasetFormat : 'auto';
}

function pairedFields(mapping: DatasetImport) {
  return !mapping.text_mode || mapping.text_mode === 'paired';
}

function fieldPathParts(path: string) {
  return path.startsWith('/') ? path.slice(1).split('/').map(part => part.replaceAll('~1', '/').replaceAll('~0', '~')) : [path];
}

function fieldPathsOverlap(first: string, second: string) {
  if (!first || !second) return false;
  const left = fieldPathParts(first);
  const right = fieldPathParts(second);
  return left.slice(0, right.length).every((part, index) => part === right[index]);
}

function fieldMappingProblem(mapping: DatasetImport) {
  if (!pairedFields(mapping)) return '';
  const inputs = mapping.input_fields ?? [mapping.input_field ?? ''];
  const contexts = mapping.context_fields ?? [mapping.context_field ?? ''];
  if (mapping.input_fields?.some(path => !path) || mapping.context_fields?.some(path => !path)) {
    return 'Fill or remove the empty field selections.';
  }
  const paths = [...inputs, ...contexts, mapping.target_field ?? ''];
  return paths.some((path, index) => paths.slice(0, index).some(other => fieldPathsOverlap(path, other))) ?
    'Input, context, and target fields must be distinct. Do not select a field and one of its parent paths.' : '';
}

function DatasetFieldList({ group, values, fields, reserved, disabled, onChange }: { group: 'input' | 'context'; values: string[];
  fields: string[]; reserved: string[]; disabled: boolean; onChange: (values: string[]) => void }) {
  const choiceId = useId();
  const label = group === 'input' ? 'Input' : 'Context';
  return <fieldset className="training-field-list">
    <legend>{label} fields{group === 'context' ? ' (optional)' : ''}</legend>
    {values.map((value, index) => {
      const listId = `${choiceId}-${index}`;
      const otherPaths = [...reserved, ...values.filter((_, position) => position !== index)];
      return <div className="training-field-row" key={index}>
        <input aria-label={`${label} field ${index + 1}`} list={listId} spellCheck={false} value={value} maxLength={256}
          placeholder={values.length > 1 ? '/field' : group === 'input' ? 'Auto-detect' : '/context'} disabled={disabled}
          onChange={event => onChange(values.map((path, position) => position === index ? event.target.value : path))} />
        <datalist id={listId}>{fields.filter(path => !otherPaths.some(other => fieldPathsOverlap(path, other)))
          .map(path => <option key={path} value={path} />)}</datalist>
        {values.length > 1 && <button type="button" className="icon-button" disabled={disabled}
          aria-label={`Remove ${group} field ${index + 1}`} title={`Remove ${group} field ${index + 1}`}
          onClick={() => onChange(values.filter((_, position) => position !== index))}><X size={15} /></button>}
      </div>;
    })}
    <button className="button compact" type="button" disabled={disabled || values.length >= 8 || values.some(path => !path)}
      onClick={() => onChange([...values, ''])}><Plus size={14} /> Add {group} field</button>
  </fieldset>;
}

function DatasetMappingFields({ file, mapping, provided, disabled, checking, checked, error, onCheck, onChange }: {
  file: File; mapping: DatasetImport; provided: boolean; disabled: boolean; checking: boolean; checked?: DatasetCheck; error: string;
  onCheck: () => void; onChange: (value: DatasetImport) => void;
}) {
  const fieldChoices = useId();
  const collectionChoices = useId();
  const targetChoices = useId();
  const format = datasetFormat(file, mapping.format);
  const json = format === 'auto' || format === 'json' || format === 'jsonl';
  const paired = pairedFields(mapping);
  const inputs = mapping.input_fields ?? [mapping.input_field ?? ''];
  const contexts = mapping.context_fields ?? [mapping.context_field ?? ''];
  const target = mapping.target_field ?? '';
  const foundFields = checked?.fields ?? [];
  const fieldProblem = fieldMappingProblem(mapping);
  type Field = 'input_field' | 'target_field' | 'split_field' | 'train_rows' | 'validation_rows' | 'test_rows' | 'license';
  const fields: [Field, string, string][] = paired ? [['target_field', 'Target field', '/answer']]
    : [mapping.text_mode === 'messages' ? ['input_field', 'Messages field', '/messages'] : ['input_field', 'Text field (optional)', 'Whole record']];
  if (provided) fields.push(['split_field', 'Split field', 'split']);
  if (format === 'auto' || format === 'json') fields.push(
    ['train_rows', 'Training records path', '/data/records'], ['validation_rows', 'Validation records path', '/data/validation'],
    ['test_rows', 'Test records path', '/data/test'],
  );
  fields.push(['license', 'Dataset license', 'Optional']);
  const current = checked?.mapping === mapping ? checked : undefined;
  return <details className="evaluation-disclosure training-dataset-fields" open>
    <summary>Dataset format and fields</summary>
    <div className="prompt-pair">
      <label>File format<select value={mapping.format} disabled={disabled || checking} onChange={event => {
        onChange({ ...defaultMapping, format: event.target.value as DatasetFormat, license: mapping.license });
      }}>{Object.entries(datasetFormats).map(([format, label]) => <option key={format} value={format}>{label}</option>)}</select></label>
      {json && <label>Dataset mode<select value={mapping.text_mode ?? ''} disabled={disabled || checking} onChange={event => {
        onChange({ ...mapping, text_mode: (event.target.value as DatasetTextMode) || undefined,
          input_field: undefined, target_field: undefined, context_field: undefined, input_fields: undefined, context_fields: undefined });
      }}><option value="">Detect from sample</option><option value="paired">Input and target</option>
        <option value="messages">Chat messages</option><option value="continuation">Text continuation</option></select></label>}
      <datalist id={fieldChoices}>{foundFields.map(path => <option key={path} value={path} />)}</datalist>
      <datalist id={targetChoices}>{foundFields.filter(path => ![...inputs, ...contexts].some(other => fieldPathsOverlap(path, other)))
        .map(path => <option key={path} value={path} />)}</datalist>
      <datalist id={collectionChoices}><option value="$">Root collection</option>
        {checked?.record_paths.filter(Boolean).map(path => <option key={path} value={path} />)}</datalist>
      {fields.map(([name, label, placeholder]) => <label key={name}>{label}
        <input value={name.endsWith('_rows') && mapping[name] === '' ? '$' : mapping[name] ?? ''} maxLength={name === 'license' ? 80 : 256}
          list={name === 'target_field' ? targetChoices : name.endsWith('_rows') ? collectionChoices : name.endsWith('_field') ? fieldChoices : undefined}
          placeholder={placeholder} disabled={disabled || checking} spellCheck={false}
          onChange={event => onChange({ ...mapping, [name]: name.endsWith('_rows') && event.target.value === '$' ? '' : event.target.value || undefined })} />
      </label>)}
    </div>
    {paired && <div className="prompt-pair">
      <DatasetFieldList group="input" values={inputs} fields={foundFields} reserved={[...contexts, target]} disabled={disabled || checking}
        onChange={values => onChange({ ...mapping, input_field: values.length === 1 ? values[0] || undefined : undefined,
          input_fields: values.length > 1 ? values : undefined })} />
      <DatasetFieldList group="context" values={contexts} fields={foundFields} reserved={[...inputs, target]} disabled={disabled || checking}
        onChange={values => onChange({ ...mapping, context_field: values.length === 1 ? values[0] || undefined : undefined,
          context_fields: values.length > 1 ? values : undefined })} />
    </div>}
    {fieldProblem && <TrainingIssue text={fieldProblem} />}
    {json && <div className="evaluation-actions">
      <button className="button compact" type="button" disabled={disabled || checking || Boolean(fieldProblem)} onClick={onCheck}>
        <SearchCheck size={15} /> {checking ? 'Checking dataset...' : 'Check dataset'}</button>
      {current && current.sampled_rows > 0 && <span className="quiet" role="status">{current.sampled_rows} sampled {current.sampled_rows === 1 ? 'record' : 'records'}</span>}
    </div>}
    {json && !fieldProblem && (error || current?.problem) && <TrainingIssue text={error || current?.problem || ''} />}
    {json && Boolean(current?.examples.length) && <details className="evaluation-disclosure">
      <summary>Mapped examples</summary>
      {current?.examples.map((example, index) => <dl className="training-dataset-preview" key={index}>
        <dt>Input</dt><dd>{example.input}</dd><dt>Target</dt><dd>{example.target}</dd>
      </dl>)}
    </details>}
  </details>;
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
        {card.comparison && <><dt>{card.comparison.test ? 'Validation matches' : 'Held-out matches'}</dt><dd>{card.comparison.baseline.correct}/{card.comparison.baseline.total} baseline / {card.comparison.candidate.correct}/{card.comparison.candidate.total} trained</dd></>}
        {card.comparison?.test && <><dt>Test matches</dt><dd>{card.comparison.test.baseline.correct}/{card.comparison.test.baseline.total} baseline / {card.comparison.test.candidate.correct}/{card.comparison.test.candidate.total} trained</dd></>}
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
          {config.dataset_split && <><dt>Split plan</dt><dd>{config.dataset_split.mode === 'provided' ? 'From dataset' :
            `${config.dataset_split.train}% train / ${config.dataset_split.validation}% validation / ${config.dataset_split.test}% test`}</dd></>}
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
  const [picked, setPicked] = useState<'validation' | 'test'>('validation');
  const testing = picked === 'test' && report.test;
  const scores = testing || report;
  const cases = testing ? report.test_cases : report.cases;
  return <section className="surface training-section" aria-label="Held-out comparison">
    <div className="panel-heading evaluation-row"><h2><ClipboardList size={17} /> Held-out comparison</h2>
      <div className="evaluation-actions"><a className="button compact" href={`/operations?run=${encodeURIComponent(run.run_id)}`}>Operations</a>
        <a className="button compact" href={`/api/training/jobs/${encodeURIComponent(run.run_id)}`} download={`training-${run.run_id}.json`}>JSON</a></div></div>
    <div className="evaluation-body">
      {report.test && <div className="evaluation-actions" role="group" aria-label="Held-out split">
        {(['validation', 'test'] as const).map(split => <button key={split} type="button"
          className={`button compact${picked === split ? ' prompt-primary' : ''}`} aria-pressed={picked === split}
          onClick={() => setPicked(split)}>{splitLabels[split]}</button>)}
      </div>}
      <p className="quiet">{report.metric === 'format_exact_match' ? 'Exact text match' : 'Classification accuracy'}</p>
      <dl className="evaluation-metrics">
        <div><dt>Baseline matches</dt><dd>{scores.baseline.correct} / {scores.baseline.total}</dd></div>
        <div><dt>Trained matches</dt><dd>{scores.candidate.correct} / {scores.candidate.total}</dd></div>
        <div><dt>Baseline loss</dt><dd>{scores.baseline.loss.toFixed(4)}</dd></div>
        <div><dt>Trained loss</dt><dd>{scores.candidate.loss.toFixed(4)}</dd></div>
      </dl>
      {cases.length < scores.candidate.total && <p className="quiet">Showing {cases.length} of {scores.candidate.total.toLocaleString()} held-out cases.</p>}
      <div className="trace-table"><table><thead><tr><th scope="col">{run.config_snapshot.dataset.modality === 'image' ? 'Image file' : 'Prompt'}</th><th scope="col">Expected</th><th scope="col">Baseline</th><th scope="col">Trained</th></tr></thead>
        <tbody>{cases.map((item, index) => <tr key={index}><th scope="row">{item.prompt}</th><td>{item.expected}</td><td>{item.baseline || '-'}</td><td>{item.candidate || '-'}</td></tr>)}</tbody>
      </table></div>
      {artifact && <details className="evaluation-disclosure"><summary>{artifactName(artifact)} / artifact lineage</summary>
        <dl className="trace-fields"><dt>Artifact ID</dt><dd>{artifact.artifact_id}</dd><dt>Artifact SHA-256</dt><dd>{artifact.digest}</dd>
          <dt>Base SHA-256</dt><dd>{artifact.base_digest}</dd><dt>Trainable parameters</dt><dd>{artifact.trainable_parameters.toLocaleString()} / {artifact.total_parameters.toLocaleString()}</dd>
        </dl></details>}
      {artifact && <a className="span-link" href={`/model-lab?artifact=${encodeURIComponent(artifact.artifact_id)}`}><Cpu size={14} /> Open model card</a>}
    </div>
  </section>;
}

export function TrainingLab({ onArtifactsChanged }: { onArtifactsChanged: () => void }) {
  const [baseId, setBaseId] = useState('');
  const [baseSource, setBaseSource] = useState<'bundled' | 'huggingface'>('bundled');
  const [hubModel, setHubModel] = useState('');
  const [hubCheck, setHubCheck] = useState<HubCompatibility>();
  const [hubError, setHubError] = useState('');
  const [checkingHub, setCheckingHub] = useState(false);
  const [inputs, setInputs] = useState<Partial<Record<Setting, string>>>({});
  const [source, setSource] = useState<'example' | 'upload'>('example');
  const [splitMode, setSplitMode] = useState<DatasetSplit['mode']>('percentages');
  const [percentages, setPercentages] = useState(defaultPercentages);
  const [upload, setUpload] = useState<File>();
  const [mapping, setMapping] = useState(defaultMapping);
  const [datasetCheck, setDatasetCheck] = useState<DatasetCheck>();
  const [checkingDataset, setCheckingDataset] = useState(false);
  const [datasetCheckError, setDatasetCheckError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [fileError, setFileError] = useState('');
  const [backend, setBackend] = useState<TrainingStatus | null>(null);
  const [jobs, setJobs] = useState<TrainingJob[] | null>(null);
  const [artifacts, setArtifacts] = useState<Artifact[] | null>(null);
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
  const datasetRequest = useRef<AbortController | null>(null);
  const uploadRequest = useRef<AbortController | null>(null);
  const models = backend?.models.filter(model => model.modality === 'text' && model.kind === 'adapter') ?? [];
  const model = models.find(choice => choice.model_id === baseId) ?? models[0];
  const fromHub = baseSource === 'huggingface';
  const useUpload = source === 'upload';
  const datasetLimit = backend?.dataset_max_bytes;
  const hubId = hubModel.trim();
  const checkedHub = hubCheck?.huggingface_model === hubId ? hubCheck : undefined;
  const controls = (fromHub ? checkedHub?.controls : model?.controls)?.filter(control => control.name !== 'lora_rank');
  const canChooseBase = fromHub ? Boolean(backend?.huggingface_downloads && checkedHub) : Boolean(model);
  const canCheckHub = Boolean(fromHub && hubId && backend?.huggingface_downloads
    && backend.problem?.code !== 'training_environment' && !statusError && !busy && !checkingHub);
  const dataset = backend?.datasets[0];
  const active = detail?.run.run_id === runId ? detail : null;
  const queued = backend?.busy ?? jobs?.some(job => job.status === 'queued' || job.status === 'running') ?? false;
  const jobPlaceholder = catalogError ? 'Job history unavailable' : jobs ? 'No training jobs yet' : 'Loading jobs...';
  const provided = useUpload && splitMode === 'provided';
  const weights = splitNames.map(name => Number(percentages[name]));
  const total = weights.reduce((sum, item) => sum + item, 0);
  const validSplit = provided || (total === 100 && weights.every(value => Number.isInteger(value) && value >= 1 && value <= 98));
  const uploadNeedsMapping = useUpload && (Boolean(fieldMappingProblem(mapping)) ||
    (datasetCheck?.mapping === mapping && Boolean(datasetCheck.problem && datasetCheck.sampled_rows)));

  useEffect(() => () => {
    hubRequest.current?.abort();
    datasetRequest.current?.abort();
    uploadRequest.current?.abort();
  }, []);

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

  function resetHubCheck() { setHubCheck(undefined); setHubError(''); setInputs({}); }

  async function checkDataset(file: File, options: DatasetImport) {
    datasetRequest.current?.abort();
    const abort = new AbortController();
    datasetRequest.current = abort;
    setCheckingDataset(true); setDatasetCheckError('');
    try {
      const result = await checkTrainingDataset(file, options, abort.signal);
      if (!abort.signal.aborted) { setMapping(result.mapping); setDatasetCheck(result); }
    } catch (issue) {
      if (!abort.signal.aborted) setDatasetCheckError(messageOf(issue));
    } finally {
      if (datasetRequest.current === abort) { datasetRequest.current = null; setCheckingDataset(false); }
    }
  }

  function chooseDataset(file?: File) {
    datasetRequest.current?.abort();
    datasetRequest.current = null;
    setCheckingDataset(false); setDatasetCheck(undefined); setDatasetCheckError(''); setMapping(defaultMapping);
    const issue = file?.size === 0 ? 'Choose a nonempty dataset.' :
      file && datasetLimit && file.size > datasetLimit ? `The dataset exceeds the ${fileSize(datasetLimit)} upload limit.` : '';
    setFileError(issue); setUpload(issue ? undefined : file);
    if (!issue && file && ['auto', 'json', 'jsonl'].includes(datasetFormat(file, 'auto'))) void checkDataset(file, defaultMapping);
    return !issue;
  }

  async function checkModel() {
    if (!canCheckHub || hubRequest.current) return;
    const abort = new AbortController();
    hubRequest.current = abort;
    setHubError(''); setCheckingHub(true);
    try {
      const result = await checkHubModel({ huggingface_model: hubId }, abort.signal);
      if (!abort.signal.aborted) { setHubCheck(result); setInputs({}); }
    } catch (issue) {
      if (!abort.signal.aborted) { resetHubCheck(); chooseDataset(); setHubError(messageOf(issue)); }
    } finally {
      hubRequest.current = null;
      if (!abort.signal.aborted) setCheckingHub(false);
    }
  }

  async function setWorker(enable: boolean) {
    if (busy || (enable && !backend)) return;
    setBusy(true); setActionError('');
    try {
      const state = enable ? await enableTraining({ base_model_id: fromHub ? undefined : model?.model_id }) : await stopTraining();
      setBackend(state);
      setRefresh(value => value + 1);
    } catch (issue) { setActionError(messageOf(issue)); }
    finally { setBusy(false); }
  }

  async function submit(path: string, body?: JobInput, file?: File) {
    if (busy || queued || !backend || statusError || backend.problem?.code === 'training_environment') return;
    const options = file ? { ...mapping, split_field: provided ? mapping.split_field : undefined } : undefined;
    const input = JSON.stringify([path, body, options]);
    if (attempt.current?.input !== input || attempt.current?.dataset !== file) attempt.current = { input, key: crypto.randomUUID(), dataset: file };
    const controller = file ? new AbortController() : null;
    uploadRequest.current = controller;
    setUploading(Boolean(controller));
    setBusy(true); setActionError('');
    try {
      const result = await submitTraining(path, attempt.current.key, body, file, options, controller?.signal);
      attempt.current = null;
      if (result.status === 'queued' || result.status === 'running') setBackend(current => current && { ...current, busy: true });
      setRunId(result.run_id);
      setHistory(value => value + 1);
      setRefresh(value => value + 1);
    } catch (error) { if (!controller?.signal.aborted) setActionError(messageOf(error)); }
    finally { uploadRequest.current = null; setBusy(false); setUploading(false); }
  }

  function queue(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const dataName = useUpload ? upload?.name : dataset && `${dataset.name} v${dataset.version}`;
    if (checkingHub || checkingDataset || uploadNeedsMapping || queued || !canChooseBase || !controls || !dataName || !validSplit) return;
    const confirmation = fromHub ? `Download ${hubId} (${fileSize(checkedHub!.download_bytes)}) and train on ${dataName}?` : `Train ${model?.name} on ${dataName}?`;
    if (!window.confirm(confirmation)) return;
    const values = Object.fromEntries(controls.map(control => [control.name, Number(inputs[control.name] ?? control.default)]));
    const base = fromHub ? { huggingface_model: hubId, huggingface_revision: checkedHub?.huggingface_revision } : { base_model_id: model?.model_id };
    const split: DatasetSplit = provided ? { mode: 'provided' } :
      { mode: 'percentages', train: Number(percentages.train), validation: Number(percentages.validation), test: Number(percentages.test) };
    void submit('/jobs', { ...base, ...values, split }, useUpload ? upload : undefined);
  }

  const disabled = busy || queued || !backend || Boolean(statusError) || backend.problem?.code === 'training_environment';
  const workerIssue = !backend?.starting && backend?.problem?.code !== 'training_worker_offline' ? backend?.problem?.message : undefined;
  const missingCatalog = backend && !model && !workerIssue;
  return <>
    <header className="page-heading"><div><p className="eyebrow">Workbench</p><h1>Model Lab</h1></div>
      <div className="evaluation-actions">
        <a className="button compact" href="/models"><Cpu size={15} /> Models</a>
        <button className="icon-button" type="button" aria-label="Refresh training jobs" title="Refresh training jobs"
          onClick={() => setRefresh(value => value + 1)}><RefreshCw size={16} /></button></div></header>
    {(actionError || statusError || catalogError || traceError) && <TrainingIssue text={actionError || statusError || catalogError || traceError} />}
    <div className="workspace training-workspace">
      <div className="evaluation-detail">
        <section className="surface" aria-label="Train a text model">
          <div className="panel-heading evaluation-row"><h2><FlaskConical size={17} /> Train a text model</h2>
            <div className="evaluation-actions">
              <span className="quiet" role="status">{statusError || workerIssue || missingCatalog ? 'Worker unavailable' :
                backend?.ready ? `Worker ready${backend.device ? ` / ${backend.device.toUpperCase()}` : ''}` :
                backend?.starting ? 'Starting worker...' : backend ? 'Worker stopped' : 'Checking worker status...'}</span>
              {!backend?.ready && <button className="button compact" type="button"
                disabled={busy || !backend || backend.starting || Boolean(statusError) || backend.problem?.code === 'training_environment'}
                onClick={() => void setWorker(true)}><Power size={16} /> Enable Model Lab</button>}
              {backend?.managed && backend.ready && <button className="button compact" type="button" disabled={busy || queued || Boolean(statusError)}
                title={queued ? 'Wait for pending jobs to finish' : 'Stop the Model Lab worker'} onClick={() => void setWorker(false)}><Square size={15} /> Stop worker</button>}
            </div>
          </div>
          <form className="evaluation-body" onSubmit={queue}>
            {workerIssue && <TrainingIssue text={workerIssue} />}
            {missingCatalog && <TrainingIssue text="No compatible bases were returned. Restart make api from this checkout, then refresh Model Lab." />}
            <label>Base source<select value={baseSource} disabled={busy || checkingHub} onChange={event => {
              setBaseSource(event.target.value === 'huggingface' ? 'huggingface' : 'bundled');
              chooseDataset(); setActionError(''); resetHubCheck();
            }}><option value="bundled">Bundled text models</option><option value="huggingface">Hugging Face</option></select></label>
            {fromHub ? <div>
              <div className="training-hub-field">
                <label>Hugging Face model ID<input value={hubModel} placeholder="organization/model-name" maxLength={193} required disabled={busy || checkingHub}
                  spellCheck={false} onChange={event => { setHubModel(event.target.value); chooseDataset(); resetHubCheck(); }} /></label>
                <button className="button" type="button" disabled={!canCheckHub} onClick={() => void checkModel()}>
                  <SearchCheck size={15} /> {checkingHub ? 'Checking...' : 'Check model'}</button>
              </div>
              {backend && !backend.huggingface_downloads && <p className="quiet" role="status">Hub downloads are disabled in local configuration.</p>}
              {backend?.huggingface_downloads && <p className="quiet">Checkpoint limit: {fileSize(backend.huggingface_max_mib * 1024 ** 2)}</p>}
              {hubError && <TrainingIssue text={hubError} />}
              {checkedHub && <p className="quiet" role="status">Compatible checkpoint / {checkedHub.parameter_count.toLocaleString()} parameters / {' '}
                {fileSize(checkedHub.download_bytes)} / commit {checkedHub.huggingface_revision.slice(0, 12)}</p>}
            </div> : <label>Base model<select value={model?.model_id ?? ''} disabled={!model || busy || backend?.starting} onChange={event => {
              setBaseId(event.target.value); setInputs({});
            }}>
              {!model && <option value="">No bases loaded</option>}
              {models.map(choice => <option key={choice.model_id} value={choice.model_id}>{choice.name}</option>)}
            </select></label>}
            {canChooseBase && <>
              <label>Dataset source<select value={source} disabled={busy} onChange={event => {
                setSource(event.target.value as typeof source); chooseDataset();
              }}><option value="example">PII detection (synthetic)</option><option value="upload">Upload dataset</option></select></label>
              <div className="evaluation-actions">
                <a className="button compact" href="/api/training/datasets/example" target="_blank" rel="noopener noreferrer"><BookOpen size={15} /> View PII example</a>
                <a className="button compact" href="/api/training/datasets/example?download=true" download><Download size={15} /> Download example</a>
              </div>
              {useUpload && <div>
                <label>Text dataset file<input type="file" accept=".json,.jsonl,.ndjson,.csv,.tsv,.parquet,application/json"
                  required disabled={busy} onChange={event => {
                    if (!chooseDataset(event.target.files?.[0])) event.target.value = '';
                  }} />
                </label>
                {datasetLimit && <p className="quiet">{upload ? `${fileSize(upload.size)} / ` : ''}{fileSize(datasetLimit)} upload limit</p>}
                {upload && <DatasetMappingFields file={upload} mapping={mapping} provided={provided} disabled={busy} checking={checkingDataset}
                  checked={datasetCheck} error={datasetCheckError} onCheck={() => void checkDataset(upload, mapping)} onChange={value => {
                    setMapping(value); setDatasetCheckError('');
                  }} />}
                <a className="span-link" href="/api/guides/docs/workflows/model-and-training.md#dataset-formats" target="_blank" rel="noopener noreferrer"><BookOpen size={14} /> Dataset formats</a>
                {fileError && <TrainingIssue text={fileError} />}
              </div>}
              {useUpload && <label>Dataset split<select value={splitMode} disabled={busy} onChange={event => setSplitMode(event.target.value as DatasetSplit['mode'])}>
                <option value="percentages">Split by percentage</option><option value="provided">Use dataset splits</option>
              </select></label>}
              {!provided && <><div className="prompt-pair" role="group" aria-label="Dataset split percentages">
                {splitNames.map(name => <label key={name}>{splitLabels[name]} %
                  <input type="number" min={1} max={98} step={1} required disabled={busy} value={percentages[name]}
                    onChange={event => setPercentages(current => ({ ...current, [name]: event.target.value }))} />
                </label>)}
              </div>{!validSplit && <TrainingIssue text={`Use whole percentages from 1 to 98 that total 100. Current total: ${total}%.`} />}</>}
              <div className="prompt-pair" role="group" aria-label="Model settings">
                {controls?.map(control => <label key={control.name}>{control.label}
                  <input type="number" min={control.minimum} max={control.maximum} step={control.integer ? 1 : 'any'} required disabled={busy || checkingHub}
                    value={inputs[control.name] ?? String(control.default)} onChange={event => setInputs(current => ({ ...current, [control.name]: event.target.value }))} />
                </label>)}
              </div>
              <div className="evaluation-actions"><button className="button prompt-primary" type="submit"
                disabled={disabled || checkingHub || checkingDataset || uploadNeedsMapping || !controls || !validSplit || !(useUpload ? upload : dataset)}>
                <Play size={15} /> {uploading ? 'Uploading...' : busy ? 'Queuing...' : 'Queue training'}</button>
                {uploading && <button className="button compact" type="button" onClick={() => uploadRequest.current?.abort()}><X size={15} /> Cancel upload</button>}
                {queued && <span className="quiet" role="status">A Model Lab job is already active.</span>}
              </div>
            </>}
          </form>
        </section>
        <section className="surface" aria-label="Training job history">
          <div className="panel-heading"><h2><ClipboardList size={17} /> Training jobs</h2></div>
          <div className="evaluation-body"><label>Inspect run<select value={runId} onChange={event => setRunId(event.target.value)} disabled={!jobs?.length}>
            {!runId && <option value="">{jobPlaceholder}</option>}
            {runId && !jobs?.some(job => job.run_id === runId) && <option value={runId}>Saved run / {runId.slice(0, 8)}</option>}
            {jobs?.map(job => <option key={job.run_id} value={job.run_id}>{job.config_snapshot.recipe.base_model} / {job.config_snapshot.operation} / {job.status} / {job.run_id.slice(0, 8)}</option>)}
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
        <p className="quiet padded" role="status">{runId ? traceError ? 'Job trace unavailable' : 'Opening saved job...' : jobPlaceholder}</p></section>}
    </div>
    {active?.comparison && <HeldOut key={runId} report={active.comparison} artifact={active.artifact} run={active.run} />}
    <section className="surface training-section" aria-label="Training artifact registry">
      <div className="panel-heading"><h2><Cpu size={17} /> Artifact registry</h2></div>
      {artifacts?.length ? <div className="trace-table training-registry-table" tabIndex={0} role="region" aria-label="Registered model versions">
        <table><thead><tr><th scope="col">Artifact</th><th scope="col">Base model</th><th scope="col">Dataset</th><th scope="col">Status</th><th scope="col">Action</th></tr></thead>
        <tbody>{artifacts.map(item => <tr key={item.artifact_id}><th scope="row"><a href={`/model-lab?artifact=${encodeURIComponent(item.artifact_id)}`}
          onClick={event => { if (event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) { event.preventDefault(); setArtifactId(item.artifact_id); } }}>
          {artifactName(item)}</a></th><td>{item.recipe.base_model}</td><td>{item.dataset.name} v{item.dataset.version}</td><td>{artifactStatus(item)}</td>
          <td><button type="button" className="button compact" disabled={disabled} onClick={() => {
            if (window.confirm(`Reload ${artifactName(item)} for a held-out comparison?`)) void submit(`/artifacts/${encodeURIComponent(item.artifact_id)}/compare`);
          }}><Play size={13} /> Reload and compare</button></td></tr>)}</tbody>
      </table></div> : <p className="quiet padded" role="status">{catalogError ? 'Artifact registry unavailable' :
        artifacts ? 'No registered training artifacts.' : 'Loading artifacts...'}</p>}
    </section>
    {artifactId && <ArtifactCard key={artifactId} artifactId={artifactId} onChanged={() => {
      setHistory(value => value + 1); onArtifactsChanged();
    }} onClose={() => setArtifactId('')} />}
  </>;
}