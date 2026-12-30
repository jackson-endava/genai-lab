import { ArrowRight, BookOpen, Check, ChevronDown, CircleAlert, FileCode, GitCompare, History, Play, RefreshCw, RotateCcw, Save, Square, X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf, stream } from './api';
import { sourceUrl } from './documents-api';
import { evaluationDefaults, evaluationEventUrl } from './evaluations-api';
import { comparePrompts, decidePrompt, promptDetail, promptNames, savePrompt } from './prompts-api';
import type { PromptComparison, PromptContent, PromptDecision, PromptDetail, PromptName, PromptVersion, RenderedPrompt, Values } from './prompts-api';
import { indexes } from './retrieval-api';
import type { GroundedResult } from './retrieval-api';
import { clock, emptyTrace, TracePane, withSpan } from './trace';
import type { RunTrace } from './trace';

const actionLabels: Record<PromptDetail['events'][number]['action'], string> = {
  save_draft: 'Saved draft', save_candidate: 'Saved candidate', submit: 'Submitted candidate', approve: 'Approved',
  reject: 'Rejected', promote: 'Promoted', rollback: 'Rolled back',
};
const awsExamples: Record<PromptName, Pick<PromptContent, 'template' | 'variables' | 'change_note'>> = {
  chat: {
    template: "You are an AWS expert. Answer the user's AWS question for a ${audience} audience. Use exact AWS service names, state any assumptions, and be concise.",
    variables: { audience: { type: 'text', default: 'cloud beginner' } },
    change_note: 'AWS expert system prompt',
  },
  'document-selection': {
    template: 'Use the uploaded AWS documents. Focus on ${focus}. For an affected-services question, list the service names exactly as written. Do not invent missing details.',
    variables: { focus: { type: 'text', default: 'AWS service names and their roles' } },
    change_note: 'AWS document answer guidance',
  },
};

function parseObject(text: string, label: string): Record<string, unknown> {
  let value: unknown;
  try { value = JSON.parse(text); }
  catch { value = null; }
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) return value as Record<string, unknown>;
  throw new Error(`${label} must be a JSON object.`);
}

type VariableType = PromptContent['variables'][string]['type'];
type ValueField = { name: string; type: VariableType | 'mixed'; hint: string };

function valueFields(active: PromptVersion, selected: PromptVersion): ValueField[] {
  return [...new Set([...Object.keys(active.variables), ...Object.keys(selected.variables)])].map(name => {
    const baseline = Object.hasOwn(active.variables, name) ? active.variables[name] : undefined;
    const candidate = Object.hasOwn(selected.variables, name) ? selected.variables[name] : undefined;
    const declarations = [baseline, candidate].filter(variable => variable !== undefined);
    const types = [...new Set(declarations.map(variable => variable.type))];
    const compatible = types.every(type => type === 'integer' || type === 'number');
    const type = types.length === 1 ? types[0] : compatible ? 'integer' : 'mixed';
    const defaults = [...new Set(declarations.map(variable => variable.default))];
    const hint = declarations.some(variable => variable.default == null) ? 'Value required' :
      defaults.length === 1 ? `Default: ${defaults[0]}` : 'Use saved defaults';
    return { name, type, hint };
  });
}

function readValues(fields: ValueField[], inputs: Record<string, string>): Values {
  const entries = fields.flatMap(({ name, type }) => {
    const raw = Object.hasOwn(inputs, name) ? inputs[name] : '';
    if (raw === '') return [];
    let value: unknown = raw;
    if (type !== 'text') {
      try { value = JSON.parse(raw); }
      catch { throw new Error(`Enter a valid ${type === 'mixed' ? 'JSON value' : type} for ${name}.`); }
    }
    if ((type === 'integer' && !Number.isSafeInteger(value)) || (type === 'number' && typeof value !== 'number') ||
      (type === 'boolean' && typeof value !== 'boolean') || !['boolean', 'string', 'number'].includes(typeof value) ||
      (typeof value === 'number' && !Number.isFinite(value))) throw new Error(`Invalid value for ${name}.`);
    return [[name, value as Values[string]] as const];
  });
  return Object.fromEntries(entries);
}

function Issue({ message }: { message: string }) {
  return <p className="alert prompt-alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

type EditorProps = {
  name: PromptName; version: PromptVersion; disabled: boolean; evaluate: boolean; onEvaluate: (value: boolean) => void;
  evaluationLabel: string;
  onSave: (content: PromptContent, state: 'draft' | 'candidate') => void;
};

function PromptEditor({ name, version, disabled, evaluate, evaluationLabel, onEvaluate, onSave }: EditorProps) {
  const [template, setTemplate] = useState(version.template);
  const [variables, setVariables] = useState(JSON.stringify(version.variables, null, 2));
  const [owner, setOwner] = useState(version.owner);
  const [note, setNote] = useState('');
  const [models, setModels] = useState(version.model_constraints.join(', '));
  const [error, setError] = useState('');

  function loadExample() {
    const example = awsExamples[name];
    setTemplate(example.template);
    setVariables(JSON.stringify(example.variables, null, 2));
    setNote(example.change_note);
    setError('');
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError('');
    try {
      const state = (event.nativeEvent as SubmitEvent).submitter?.getAttribute('value') === 'draft' ? 'draft' : 'candidate';
      const schema = parseObject(variables, 'Variable schema') as PromptContent['variables'];
      onSave({ template, variables: schema, owner: owner.trim(), change_note: note.trim(),
        model_constraints: models.split(',').map(model => model.trim()).filter(Boolean) }, state);
    } catch (issue) { setError(messageOf(issue)); }
  }

  return <section className="surface" aria-label="New prompt version">
    <div className="panel-heading prompt-editor-heading">
      <h2><FileCode size={17} /> New version from v{version.version}</h2>
      <button className="button compact" type="button" onClick={loadExample}><BookOpen size={14} /> Load AWS example</button>
    </div>
    <form className="prompt-form" onSubmit={submit}>
      <label>Template<textarea className="prompt-code" value={template} rows={5} maxLength={4000}
        onChange={event => setTemplate(event.target.value)} placeholder="Use a ${tone} tone." spellCheck={false} /></label>
      <div className="prompt-pair">
        <label>Variable schema (JSON)<textarea className="prompt-code" value={variables} rows={4} maxLength={22000}
          onChange={event => setVariables(event.target.value)} placeholder={JSON.stringify(awsExamples[name].variables)} spellCheck={false} /></label>
        <div className="prompt-form">
          <label>Owner<input value={owner} onChange={event => setOwner(event.target.value)} placeholder="lab-team" maxLength={80} required /></label>
          <label>Allowed model tags<input value={models} onChange={event => setModels(event.target.value)} placeholder="e.g. qwen2.5:0.5b (blank allows any)" maxLength={4000} /></label>
        </div>
      </div>
      <label>Change note<input value={note} onChange={event => setNote(event.target.value)} placeholder={awsExamples[name].change_note} maxLength={500} required /></label>
      {error && <Issue message={error} />}
      <div className="prompt-actions">
        <button className="button" value="draft" disabled={disabled || !note.trim() || !owner.trim()}><Save size={15} /> Save draft</button>
        <button className="button prompt-primary" value="candidate" disabled={disabled || !note.trim() || !owner.trim()}><Save size={15} /> Save candidate</button>
        <label className="document-filter" title="Queue a comparison in the local worker when the candidate is saved or submitted.">
          <input type="checkbox" checked={evaluate} onChange={event => onEvaluate(event.target.checked)} /> Request evaluation</label>
        <span className="quiet prompt-version-note">Default dataset: <a className="span-link" href="/evaluations?view=datasets" title="Manage evaluation defaults">{evaluationLabel}</a></span>
      </div>
    </form>
  </section>;
}

function Rendered({ title, result }: { title: string; result: RenderedPrompt }) {
  return <div className="prompt-output">
    <h3>{title}</h3>
    {result.error ? <p className="trace-error">{result.error}</p> : <pre>{result.text || '(empty template)'}</pre>}
  </div>;
}

type TrialResult = { version: PromptVersion; trace: RunTrace; answer: string; grounded?: GroundedResult; error?: string; done?: boolean };
type TrialDocument = { id: string; name: string };

function Trial({ name, versions, values, model, available, disabled }: {
  name: PromptName; versions: PromptVersion[]; values: Values | null; model?: string; available: boolean; disabled: boolean;
}) {
  const [question, setQuestion] = useState('');
  const [results, setResults] = useState<TrialResult[]>([]);
  const [display, setDisplay] = useState('');
  const [running, setRunning] = useState(false);
  const [documents, setDocuments] = useState<TrialDocument[] | null>(null);
  const [documentId, setDocumentId] = useState('');
  const [documentError, setDocumentError] = useState('');
  const controller = useRef<AbortController | null>(null);
  const documented = name === 'document-selection';
  const displayed = results.find(item => item.version.version_id === display);
  const documentsReady = !documented || Boolean(documents?.length);
  const canRun = !disabled && available && documentsReady && Boolean(values && model && question.trim());

  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    if (!documented || !available) return;
    const abort = new AbortController();
    indexes(abort.signal).then(result => {
      if (abort.signal.aborted) return;
      const unique = new Map(result.map(item => [item.document_id, { id: item.document_id, name: item.name }]));
      setDocuments([...unique.values()].sort((left, right) => left.name.localeCompare(right.name)));
      setDocumentError('');
    }).catch(issue => { if (!abort.signal.aborted) { setDocuments([]); setDocumentError(messageOf(issue)); } });
    return () => abort.abort();
  }, [documented, available]);

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canRun || !values || controller.current) return;
    const abort = new AbortController();
    controller.current = abort;
    setResults([]); setDisplay(''); setRunning(true);
    try {
      for (const version of versions) {
        if (abort.signal.aborted) break;
        setResults(current => [...current, { version, trace: emptyTrace, answer: '' }]);
        const updateResult = (apply: (current: TrialResult) => TrialResult) => {
          setResults(current => current.map(item => item.version.version_id === version.version_id ? apply(item) : item));
        };
        const inputs = Object.fromEntries(Object.entries(values).filter(([key]) => Object.hasOwn(version.variables, key)));
        let completed = false;
        try {
          await stream('/api/chat', update => {
            if (abort.signal.aborted) return;
            if (update.kind === 'run') updateResult(item => ({ ...item, trace: { run: update.value, spans: [] } }));
            else if (update.kind === 'span') updateResult(item => ({ ...item, trace: withSpan(item.trace, update.value) }));
            else if (update.kind === 'delta') updateResult(item => ({ ...item, answer: item.answer + update.value.text }));
            else if (update.kind === 'grounded') updateResult(item => ({ ...item, grounded: update.value }));
            else if (update.kind === 'done') {
              completed = true;
              updateResult(item => ({ ...item, done: true, trace: { ...item.trace, run: update.value } }));
            } else if (update.kind === 'problem') throw new Error(update.value.message);
          }, { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: abort.signal,
            body: JSON.stringify({ model, messages: [{ role: 'user', content: question.trim() }],
              prompt_trial: { version_id: version.version_id, values: inputs },
              ...(documented ? { retrieval: documentId ? { document_id: documentId } : {} } : {}) }) });
          if (!completed) throw new Error('The model stream ended before completion.');
        } catch (issue) {
          updateResult(item => ({ ...item, error: abort.signal.aborted ? 'Trial stopped.' : messageOf(issue) }));
        }
      }
    } finally { controller.current = null; setRunning(false); }
  }

  return <>
    <section className="surface" aria-label="Local prompt trial">
      <div className="panel-heading"><h2><Play size={16} /> Local trial</h2><span className="quiet prompt-model">{model ?? 'No model'}</span></div>
      <form className="prompt-form" onSubmit={send}>
        {documented && <label>Trial document<select value={documentId} disabled={running || !available || !documentsReady}
          onChange={event => setDocumentId(event.target.value)}>
          <option value="">{!available ? 'Retrieval unavailable' : !documents ? 'Loading indexed documents...' : !documents.length ? 'No indexed documents' : 'All indexed documents'}</option>
          {documents?.map(document => <option value={document.id} key={document.id}>{document.name}</option>)}
        </select></label>}
        {documentError && <Issue message={documentError} />}
        <label>Trial message<textarea value={question} onChange={event => setQuestion(event.target.value)} rows={2}
          placeholder={documented ? 'How do Amazon Bedrock Knowledge Bases use a vector store?' : 'When should I choose Amazon S3 instead of Amazon EFS?'}
          maxLength={documented ? 1200 : 4000} disabled={running} /></label>
        <div className="prompt-actions">
          {running ? <button className="button" type="button" onClick={() => controller.current?.abort()}><Square size={14} /> Stop trial</button>
            : <button className="button" disabled={!canRun} title={values === null ? 'Compare the versions before running a trial' : undefined}><Play size={15} />
              {versions.length === 2 ? 'Run both versions' : 'Run version'}</button>}
          {!available && <span className="quiet">{documented ? 'Local chat and indexed retrieval required' : 'Local chat model required'}</span>}
        </div>
      </form>
      {results.length > 0 && <div className="prompt-pair prompt-results">
        {results.map(item => <article className="prompt-output" key={item.version.version_id}>
          <h3>v{item.version.version} / {item.version.state}</h3>
          {item.error ? <p className="trace-error">{item.error}</p> : <pre>{item.answer || (running ? 'Waiting for model...' : 'No response')}</pre>}
          {item.done && item.grounded?.citations.map(citation => <a className="span-link" key={citation.number}
            href={sourceUrl(citation.document_id, citation.version_id, citation)} target="_blank" rel="noopener noreferrer">
            [{citation.number}] {citation.name}</a>)}
          {item.trace.run && <button className="button compact" type="button" aria-pressed={display === item.version.version_id}
            onClick={() => setDisplay(display === item.version.version_id ? '' : item.version.version_id)}><History size={14} /> Trace v{item.version.version}</button>}
        </article>)}
      </div>}
    </section>
    {displayed && <TracePane trace={displayed.trace} busy={running && displayed.trace.run?.status === 'running'}
      retrieving={documented} loading={false} error={displayed.error ?? ''} />}
  </>;
}

function Review({ detail, active, selected, disabled, trialModel, trialAvailable, onDecision }: {
  detail: PromptDetail; active: PromptVersion; selected: PromptVersion; disabled: boolean;
  trialModel?: string; trialAvailable: boolean; onDecision: (action: PromptDecision) => void;
}) {
  const [rawValues, setRawValues] = useState<Record<string, string>>({});
  const [compared, setCompared] = useState<{ comparison: PromptComparison; raw: Record<string, string>; values: Values } | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const reader = useRef<AbortController | null>(null);
  const comparison = compared?.comparison;
  const current = comparison?.active_revision === detail.active_revision && compared?.raw === rawValues;
  const approved = selected.approved_revision === detail.active_revision;
  const readyValues = current && !comparison?.active.error && !comparison?.selected.error ? compared?.values ?? null : null;
  const fields = valueFields(active, selected);

  useEffect(() => () => reader.current?.abort(), []);

  async function preview() {
    if (reader.current) return;
    setError('');
    const abort = new AbortController();
    reader.current = abort;
    setBusy(true);
    try {
      const values = readValues(fields, rawValues);
      const next = await comparePrompts(detail.name, selected.version_id, values, abort.signal);
      if (!abort.signal.aborted) setCompared({ comparison: next, raw: rawValues, values });
    } catch (issue) { if (!abort.signal.aborted) setError(messageOf(issue)); }
    finally { reader.current = null; if (!abort.signal.aborted) setBusy(false); }
  }

  return <>
    <section className="surface" aria-label="Compare prompt versions">
      <div className="panel-heading"><h2><GitCompare size={17} /> Compare v{selected.version} to active v{active.version}</h2></div>
      <div className="prompt-form">
        <p className="quiet prompt-version-note">{selected.owner} / {selected.change_note}</p>
        <fieldset className="prompt-overrides">
          <legend>Trial values</legend>
          {fields.length ? <div className="prompt-pair">{fields.map(({ name, type, hint }) => {
            const value = Object.hasOwn(rawValues, name) ? rawValues[name] : '';
            const update = (next: string) => setRawValues(current => ({ ...current, [name]: next }));
            return <label key={name}>{name}{type === 'mixed' ? ' (JSON value)' : ''}
              {type === 'boolean' ? <select value={value} onChange={event => update(event.target.value)}>
                <option value="">{hint}</option><option value="true">True</option><option value="false">False</option>
              </select> : <input value={value} onChange={event => update(event.target.value)} placeholder={hint}
                type={type === 'integer' || type === 'number' ? 'number' : 'text'}
                step={type === 'integer' ? 1 : 'any'} maxLength={type === 'mixed' ? 6000 : 1000} />}
            </label>;
          })}</div> : <p className="quiet">No variables declared in either version.</p>}
        </fieldset>
        <div className="prompt-actions">
          <button className="button" disabled={busy || disabled} onClick={preview}><GitCompare size={15} /> {busy ? 'Comparing...' : 'Compare'}</button>
          {selected.state === 'draft' && <button className="button" disabled={disabled} onClick={() => onDecision('submit')}><ArrowRight size={15} /> Submit candidate</button>}
          {selected.state === 'candidate' && <>
            <button className="button" disabled={disabled || readyValues === null || approved} onClick={() => onDecision('approve')}><Check size={15} />
              {approved ? 'Approved' : 'Approve'}</button>
            <button className="button knowledge-danger" disabled={disabled} onClick={() => onDecision('reject')}><X size={15} /> Reject</button>
            <button className="button prompt-primary" disabled={disabled || !approved} onClick={() => onDecision('promote')}><ArrowRight size={15} /> Promote</button>
          </>}
          {selected.state === 'retired' && selected.has_served &&
            <button className="button" disabled={disabled} onClick={() => onDecision('rollback')}><RotateCcw size={15} /> Roll back to v{selected.version}</button>}
        </div>
        {error && <Issue message={error} />}
        {comparison && <>
          {!current && <p className="quiet" role="status">Comparison out of date</p>}
          {comparison.diff.length ? <pre className="prompt-diff" aria-label="Unified version diff">{comparison.diff.map((line, index) =>
            <span className={line.startsWith('+') ? 'addition' : line.startsWith('-') ? 'deletion' : undefined} key={index}>{line || ' '}</span>)}</pre>
            : <p className="quiet">No template or variable changes</p>}
          <p className="quiet">Rendered preview (read-only)</p>
          <div className="prompt-pair">
            <Rendered title={`Active v${comparison.active_version}`} result={comparison.active} />
            <Rendered title={`Selected v${comparison.selected_version}`} result={comparison.selected} />
          </div>
        </>}
      </div>
    </section>
    <Trial name={detail.name} versions={active.version_id === selected.version_id ? [active] : [active, selected]}
      values={readyValues} model={trialModel} available={trialAvailable} disabled={disabled} />
  </>;
}

function HistoryList({ detail, onSelect }: { detail: PromptDetail; onSelect: (id: string) => void }) {
  const versions = new Map(detail.versions.map(version => [version.version_id, version.version]));
  return <section className="surface" aria-label="Prompt lifecycle history">
    <div className="panel-heading"><h2><History size={17} /> Lifecycle history</h2></div>
    {detail.events.length ? <ul className="service-list prompt-history">
      {detail.events.map(event => <li key={event.event_id}>
        <div><button className="span-link" onClick={() => onSelect(event.version_id)}>{actionLabels[event.action]} v{event.version}</button>
          <p className="quiet">{clock(event.timestamp)} / {event.event_id}</p>
          {event.evaluation && <a className="span-link" href={evaluationEventUrl(event.evaluation.event_id)} target="_blank" rel="noopener noreferrer">
            Evaluation: v{versions.get(event.evaluation.baseline_version_id)} vs v{event.version}</a>}</div>
        <span className="quiet prompt-transition">Active v{versions.get(event.before_active_version_id)}
          <ArrowRight size={13} aria-label="to" /> v{versions.get(event.after_active_version_id)}</span>
      </li>)}
    </ul> : <p className="quiet padded">No recorded changes</p>}
  </section>;
}

type LabProps = { model?: string; local: boolean; retrieval: boolean };

function PromptTrack({ name, startVersion, model, local, retrieval }: LabProps & { name: PromptName; startVersion: string }) {
  const [detail, setDetail] = useState<PromptDetail | null>(null);
  const [picked, setPicked] = useState(startVersion);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [evaluate, setEvaluate] = useState(true);
  const [evaluationLabel, setEvaluationLabel] = useState('Loading...');
  const [busy, setBusy] = useState(false);
  const [loadError, setLoadError] = useState('');
  const [actionError, setActionError] = useState('');
  const [notice, setNotice] = useState('');
  const attempt = useRef<{ fingerprint: string; key: string } | null>(null);
  const active = detail?.versions.find(version => version.version_id === detail.active_version_id);
  const selected = detail?.versions.find(version => version.version_id === picked) ?? active;

  useEffect(() => {
    const abort = new AbortController();
    promptDetail(name, abort.signal).then(result => {
      if (!abort.signal.aborted) { setDetail(result); setLoadError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setLoadError(messageOf(issue)); })
      .finally(() => { if (!abort.signal.aborted) setLoading(false); });
    evaluationDefaults(abort.signal).then(defaults => {
      const dataset = defaults.find(item => item.route === name);
      if (!abort.signal.aborted) setEvaluationLabel(dataset?.name ?? 'Not set');
    }).catch(() => { if (!abort.signal.aborted) setEvaluationLabel('Unavailable'); });
    return () => abort.abort();
  }, [name, revision]);

  function refresh() { setLoading(true); setRevision(value => value + 1); }

  async function mutate(fingerprint: string, action: (key: string) => ReturnType<typeof savePrompt>) {
    if (busy || loading || loadError) return;
    setBusy(true); setActionError(''); setNotice('');
    if (attempt.current?.fingerprint !== fingerprint) attempt.current = { fingerprint, key: crypto.randomUUID() };
    try {
      const result = await action(attempt.current.key);
      attempt.current = null;
      setPicked(result.version_id);
      setNotice(`${actionLabels[result.action]} v${result.version}.`);
    } catch (issue) { setActionError(messageOf(issue)); }
    finally { setBusy(false); refresh(); }
  }

  function decision(action: PromptDecision) {
    if (!detail || !active || !selected) return;
    if ((action === 'promote' || action === 'rollback') &&
      !window.confirm(`Switch live ${promptNames[name].toLowerCase()} from v${active.version} to v${selected.version}?`)) return;
    if (action === 'reject' && !window.confirm(`Reject candidate v${selected.version}? It will not be eligible for promotion.`)) return;
    void mutate(JSON.stringify([action, selected.version_id, detail.active_revision, evaluate]),
      key => decidePrompt(name, selected.version_id, action, detail.active_revision, evaluate, key));
  }

  const disabled = busy || loading || Boolean(loadError);
  return <>
    <div className="prompt-toolbar">
      <span className="quiet" role="status">{loading ? 'Loading versions...' : loadError || !active || !detail ? 'Registry unavailable' :
        `Active v${active.version} / ${detail.role === 'system' ? 'System' : 'User'} role`}</span>
      <button className="icon-button" type="button" title="Refresh versions" aria-label="Refresh versions" disabled={busy || loading} onClick={refresh}>
        <RefreshCw size={15} /></button>
    </div>
    {loadError && <Issue message={loadError} />}
    {actionError && <Issue message={actionError} />}
    {!disabled && picked && active && selected?.version_id !== picked &&
      <Issue message={`The requested version is not available in this prompt route. Showing active v${active.version}.`} />}
    {notice && <p className="quiet prompt-notice" role="status">{notice}</p>}
    {detail && active && selected && <div className="prompt-workspace">
      <aside className="surface prompt-versions" aria-label="Prompt versions">
        <div className="panel-heading"><h2>Prompt versions</h2></div>
        <ul>{detail.versions.map(version => <li key={version.version_id}>
          <button type="button" aria-pressed={version.version_id === selected.version_id} disabled={busy}
            onClick={() => setPicked(version.version_id)}>
            <strong>v{version.version}</strong><span className={`prompt-status ${version.state}`}>{version.state}</span>
            <small>{version.change_note}</small>
          </button>
        </li>)}</ul>
      </aside>
      <div className="prompt-main">
        <PromptEditor key={selected.version_id} name={name} version={selected} disabled={disabled} evaluate={evaluate} onEvaluate={setEvaluate}
          evaluationLabel={evaluationLabel}
          onSave={(content, state) => void mutate(JSON.stringify([state, content, evaluate]), key => savePrompt(name, content, state, evaluate, key))} />
        <Review key={`${selected.version_id}:${detail.active_revision}`} detail={detail} active={active} selected={selected}
          disabled={disabled} onDecision={decision} trialModel={model} trialAvailable={Boolean(local && model && (name === 'chat' || retrieval))} />
        <HistoryList detail={detail} onSelect={setPicked} />
      </div>
    </div>}
  </>;
}

export function PromptLab(props: LabProps) {
  const [entry] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    return { name: params.get('name') === 'document-selection' ? 'document-selection' as const : 'chat' as const, version: params.get('version') ?? '' };
  });
  const [name, setName] = useState<PromptName>(entry.name);
  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Prompt Lab</h1></div>
      <div className="select-wrap prompt-route"><label className="sr-only" htmlFor="prompt-route">Prompt route</label>
        <select id="prompt-route" value={name} onChange={event => setName(event.target.value as PromptName)}>
          {Object.entries(promptNames).map(([key, title]) => <option key={key} value={key}>{title}</option>)}
        </select><ChevronDown size={14} aria-hidden="true" />
      </div>
    </header>
    <PromptTrack key={name} name={name} startVersion={name === entry.name ? entry.version : ''} {...props} />
  </>;
}