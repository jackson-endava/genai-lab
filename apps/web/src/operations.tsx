import { Activity, CircleAlert, Download, GitCompare, Play, RefreshCw, Search, Server, Square, TriangleAlert } from 'lucide-react';
import { Fragment, useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf, operationsStatus, request, stream } from './api';
import type { OperationsStatus } from './api';
import { clock, duration, TraceState } from './trace';
import type { TraceStatus } from './trace';

const kinds = { chat: 'Chat', document_sync: 'Document sync', evaluation: 'Evaluation', training: 'Training' };
type Kind = keyof typeof kinds;
type WorkflowRun = { run_id: string; trace_id: string | null; kind: Kind; status: TraceStatus; recorded_at: string; ended_at: string | null };
type Fields = Record<string, string | number | string[]>;
type TraceEvent = { sequence: number; stage: string; status: TraceStatus; timestamp: string; duration_ms: number | null;
  span_id: string | null; parent_span_id: string | null; problem_code: string | null; fields: Fields };
type Invalidation = { sequence: number; namespace: string; revision: number; reason: string; occurred_at: string };
type Detail = { schema_version: 1; run: WorkflowRun; fields: Fields; events: TraceEvent[]; document_ids: string[];
  older_events: boolean; invalidations: Invalidation[]; retry_of: string | null; replay_of: string | null; replay_available: boolean };

const endpoint = '/api/operations/runs';
const label = (name: string) => name.replaceAll('_', ' ');
const recorded = (time: string) => new Date(time).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'medium' });
const live = (run: WorkflowRun) => run.status === 'running' || run.status === 'queued';
const uuid = '[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}';
const isUuid = (id: string) => new RegExp(`^${uuid}$`).test(id);

function detailFor(id: string, signal?: AbortSignal): Promise<Detail> {
  return request(`${endpoint}/${encodeURIComponent(id)}`, { signal, cache: 'no-store' }).then(response => response.json());
}

function ownerUrl(detail: Detail) {
  const { kind, run_id } = detail.run;
  if (kind === 'document_sync') return detail.document_ids.length ? `/knowledge-base?document=${encodeURIComponent(detail.document_ids[0])}` : '/knowledge-base';
  const pages = { chat: '/chat', evaluation: '/evaluations', training: '/model-lab' };
  return `${pages[kind]}?run=${encodeURIComponent(run_id)}`;
}

function OpsIssue({ text }: { text: string }) {
  return <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{text}</p>;
}

function ResetLab() {
  const dialog = useRef<HTMLDialogElement>(null);
  const [confirmation, setConfirmation] = useState('');
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');

  async function reset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (pending || confirmation !== 'DELETE ALL') return;
    setPending(true); setError('');
    try {
      await request('/api/operations/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ confirmation }) });
      window.location.replace('/operations?reset=complete');
    } catch (issue) { setError(messageOf(issue)); setPending(false); }
  }

  return <section className="surface evaluation-section" aria-labelledby="reset-heading">
    <div className="panel-heading evaluation-wrap"><h2 id="reset-heading"><TriangleAlert size={17} /> Danger zone</h2>
      <button className="button knowledge-danger" type="button" onClick={() => {
        setConfirmation(''); setError(''); dialog.current?.showModal();
      }}><TriangleAlert size={16} /> Reset lab data</button></div>
    <dialog ref={dialog} className="reset-dialog" aria-labelledby="reset-title" aria-describedby="reset-warning"
      onCancel={event => { if (pending) event.preventDefault(); }}>
      <div className="panel-heading"><h2 id="reset-title"><TriangleAlert size={18} /> Permanently delete all lab data?</h2></div>
      <form className="evaluation-body" onSubmit={reset}>
        <p id="reset-warning">This deletes all saved runs, imported documents and indexes, cached answers, trained weights, datasets, and custom prompts and policies. It cannot be undone.</p>
        <p className="quiet">Bundled defaults are restored. Inbox originals, installed models, and configuration are kept.</p>
        <p className="quiet">Stop the document and training workers and close other lab tabs before continuing.</p>
        <label>Type DELETE ALL to confirm<input value={confirmation} maxLength={10} autoComplete="off" spellCheck={false} required disabled={pending}
          onChange={event => setConfirmation(event.target.value)} /></label>
        {error && <OpsIssue text={error} />}
        <div className="evaluation-actions">
          <button className="button" type="button" disabled={pending} onClick={() => dialog.current?.close()}>Cancel</button>
          <button className="button knowledge-danger" type="submit" disabled={pending || confirmation !== 'DELETE ALL'}>
            <TriangleAlert size={16} /> {pending ? 'Resetting...' : 'Delete all lab data'}</button>
        </div>
      </form>
    </dialog>
  </section>;
}

function Values({ values }: { values: Fields }) {
  return <dl className="trace-fields operations-fields">{Object.entries(values).map(([name, value]) => <Fragment key={name}>
    <dt>{label(name)}</dt><dd>{Array.isArray(value) ? value.map(item => <div key={item}>{item}</div>) : value}</dd>
  </Fragment>)}</dl>;
}

function exportTrace(trace: Detail, compared: Detail | undefined, format: 'json' | 'csv') {
  const quote = (value: string | number | null) => `"${String(value ?? '').replaceAll('"', '""')}"`;
  const rows = [trace, ...(compared ? [compared] : [])].flatMap(item => item.events.map(event =>
    [item.run.run_id, event.sequence, event.timestamp, event.stage, event.status, event.duration_ms, event.problem_code]));
  const text = format === 'json' ? JSON.stringify({ schema_version: 1, trace, compared }, null, 2)
    : ['run_id,sequence,timestamp,stage,status,duration_ms,problem_code', ...rows.map(row => row.map(quote).join(','))].join('\r\n');
  const href = URL.createObjectURL(new Blob([text], { type: format === 'json' ? 'application/json' : 'text/csv' }));
  const link = document.createElement('a');
  link.href = href; link.download = `lab-trace-${trace.run.run_id}.${format}`; link.click();
  window.setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function ReplayForm({ runId, onOpen }: { runId: string; onOpen: (id: string) => void }) {
  const [mode, setMode] = useState('message');
  const [text, setText] = useState('');
  const [fault, setFault] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState('');
  const active = useRef<AbortController | null>(null);
  const attempt = useRef<{ body: string; key: string } | null>(null);
  useEffect(() => () => active.current?.abort(), []);

  async function replay(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (active.current || !confirmed || !text.trim()) return;
    let messages: unknown;
    try { messages = mode === 'message' ? [{ role: 'user', content: text }] : JSON.parse(text); }
    catch { setError('Enter the original messages as a valid JSON array.'); return; }
    const body = JSON.stringify({ messages, confirm: true, fault: fault || null });
    if (attempt.current?.body !== body) attempt.current = { body, key: crypto.randomUUID() };
    const abort = new AbortController();
    active.current = abort; setPending(true); setError('');
    let replayId = '';
    try {
      await stream(`/api/runs/${encodeURIComponent(runId)}/replay`, update => {
        if (update.kind === 'run') replayId = update.value.run_id;
        if (update.kind === 'problem' && !replayId) throw new Error(update.value.message);
      }, { method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': attempt.current.key }, body, signal: abort.signal });
      if (!replayId) throw new Error('Replay did not return a run ID.');
    } catch (issue) {
      if (!abort.signal.aborted) setError(messageOf(issue));
    } finally {
      active.current = null;
      if (!abort.signal.aborted) setPending(false);
      if (replayId) onOpen(replayId);
    }
  }

  return <details className="snapshot operations-replay"><summary>Replay this Chat run</summary>
    <form className="evaluation-body" onSubmit={replay}>
      <label>Original input<select value={mode} disabled={pending} onChange={event => { setMode(event.target.value); setText(''); }}>
        <option value="message">Single message</option><option value="conversation">Conversation JSON</option>
      </select></label>
      <label>{mode === 'message' ? 'Original message' : 'Original messages (JSON)'}
        <textarea rows={3} value={text} required maxLength={mode === 'message' ? 4000 : 100000} disabled={pending} onChange={event => setText(event.target.value)} />
      </label>
      <label>Execution<select value={fault} disabled={pending} onChange={event => setFault(event.target.value)}>
        <option value="">Pinned local replay</option><option value="provider_unavailable">Simulate provider unavailable</option>
      </select></label>
      <label className="document-filter"><input type="checkbox" checked={confirmed} disabled={pending}
        onChange={event => setConfirmed(event.target.checked)} /> Confirm local replay</label>
      <div className="evaluation-actions"><button className="button prompt-primary" type="submit" disabled={pending || !confirmed || !text.trim()}>
        <Play size={15} /> {pending ? 'Replaying...' : 'Run replay'}</button>
        {pending && <button className="button compact" type="button" onClick={() => {
          active.current?.abort(); setPending(false);
        }}><Square size={15} /> Cancel</button>}
      </div>
      {error && <OpsIssue text={error} />}
    </form>
  </details>;
}

function Compare({ before, after }: { before: Detail; after: Detail }) {
  const latest = (events: TraceEvent[]) => new Map(events.map(event => [event.stage, event]));
  const baseline = latest(before.events);
  const candidate = latest(after.events);
  const changed = [...new Set([...Object.keys(before.fields), ...Object.keys(after.fields)])].filter(key =>
    JSON.stringify(before.fields[key]) !== JSON.stringify(after.fields[key]));
  const cell = (event: TraceEvent | undefined) => event ? <>
    <TraceState status={event.status} /><div className="quiet">{duration(event.duration_ms)}{event.problem_code ? ` / ${event.problem_code}` : ''}</div>
    {event.fields.policy_action && <div className="quiet">{event.fields.policy_action}</div>}
    {event.fields.output_tokens !== undefined && <div className="quiet">{event.fields.output_tokens} output tokens</div>}
  </> : 'Not recorded';
  return <section className="operations-block" aria-label="Run comparison">
    <h3><GitCompare size={16} /> Run comparison</h3>
    <div className="trace-table"><table><thead><tr><th scope="col">Stage</th><th scope="col">Before / {before.run.run_id.slice(0, 8)}</th>
      <th scope="col">After / {after.run.run_id.slice(0, 8)}</th></tr></thead><tbody>
      {[...new Set([...baseline.keys(), ...candidate.keys()])].map(stage => <tr key={stage}><th scope="row">{label(stage)}</th>
        <td>{cell(baseline.get(stage))}</td><td>{cell(candidate.get(stage))}</td></tr>)}
    </tbody></table></div>
    {changed.length > 0 && <details className="snapshot"><summary>{changed.length} recorded setting changes</summary><Values values={Object.fromEntries(changed.map(key =>
      [key, `${before.fields[key] ?? 'Not recorded'} -> ${after.fields[key] ?? 'Not recorded'}`]))} /></details>}
  </section>;
}

export function Operations({ onRefresh }: { onRefresh: () => void }) {
  const [params] = useState(() => new URLSearchParams(window.location.search));
  const [kind, setKind] = useState<Kind | ''>('');
  const [documentId, setDocumentId] = useState(() => isUuid(params.get('document') ?? '') ? params.get('document')! : '');
  const [runs, setRuns] = useState<WorkflowRun[]>();
  const [selected, setSelected] = useState(params.get('run') ?? '');
  const [lookup, setLookup] = useState(selected);
  const [detail, setDetail] = useState<Detail>();
  const [compareId, setCompareId] = useState<string>();
  const [compared, setCompared] = useState<Detail>();
  const [eventId, setEventId] = useState<number>();
  const [revision, setRevision] = useState(0);
  const [listError, setListError] = useState('');
  const [traceError, setTraceError] = useState('');
  const [compareError, setCompareError] = useState('');
  const [status, setStatus] = useState<OperationsStatus | null>();

  useEffect(() => {
    const abort = new AbortController();
    operationsStatus(abort.signal).then(value => {
      if (!abort.signal.aborted) setStatus(value);
    }).catch(() => { if (!abort.signal.aborted) setStatus(null); });
    return () => abort.abort();
  }, [revision]);

  function open(id: string) {
    setSelected(id); setLookup(id); setEventId(undefined); setCompareId(undefined);
    const query = new URLSearchParams({ run: id });
    if (documentId) query.set('document', documentId);
    window.history.replaceState(null, '', `/operations?${query}`);
  }

  function filterDocument(id: string) {
    setDocumentId(id);
    const url = new URL(window.location.href);
    if (id) url.searchParams.set('document', id);
    else url.searchParams.delete('document');
    window.history.replaceState(window.history.state, '', url);
  }

  useEffect(() => {
    const abort = new AbortController();
    const query = new URLSearchParams();
    if (kind) query.set('kind', kind);
    if (documentId) query.set('document_id', documentId);
    setListError('');
    request(`${endpoint}?${query}`, { signal: abort.signal, cache: 'no-store' }).then(response => response.json()).then((values: WorkflowRun[]) => {
      if (!abort.signal.aborted) setRuns(values);
    }).catch(issue => { if (!abort.signal.aborted) setListError(messageOf(issue)); });
    return () => abort.abort();
  }, [kind, documentId, revision]);

  useEffect(() => {
    if (!selected) return;
    const abort = new AbortController();
    let timer: number;
    setTraceError('');
    async function read() {
      try {
        const trace = await detailFor(selected, abort.signal);
        if (abort.signal.aborted) return;
        setDetail(trace); setTraceError('');
        setRuns(current => current?.map(run => run.run_id === trace.run.run_id ? trace.run : run));
        if (live(trace.run)) timer = window.setTimeout(read, 2000);
      } catch (issue) { if (!abort.signal.aborted) setTraceError(messageOf(issue)); }
    }
    void read();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [selected, revision]);

  const trace = detail?.run.run_id === selected ? detail : undefined;
  const comparison = compareId ?? trace?.replay_of ?? '';
  useEffect(() => {
    if (!comparison) return;
    const abort = new AbortController();
    setCompareError('');
    detailFor(comparison, abort.signal).then(result => { if (!abort.signal.aborted) setCompared(result); })
      .catch(issue => { if (!abort.signal.aborted) setCompareError(messageOf(issue)); });
    return () => abort.abort();
  }, [comparison, revision]);

  const other = compared?.run.run_id === comparison ? compared : undefined;
  const selectedEvent = trace?.events.find(event => event.sequence === eventId);
  const statusPlaceholder = status === undefined ? 'Checking...' : 'Unavailable';
  return <>
    <header className="page-heading"><div><p className="eyebrow">Workbench</p><h1>Operations</h1></div>
      <div className="evaluation-actions"><a className="button compact" href="/operations/infrastructure"><Server size={15} /> Service health</a>
        <button className="icon-button" type="button" aria-label="Refresh operations" title="Refresh operations"
          onClick={() => { setRevision(value => value + 1); onRefresh(); }}><RefreshCw size={16} /></button></div></header>
    {params.get('reset') === 'complete' && <p className="quiet prompt-notice" role="status">Lab data deleted. Bundled defaults restored.</p>}
    <dl className="evaluation-metrics operations-metrics" aria-label="Worker and API status">
      <div><dt>Document worker</dt><dd>{status ? status.document_worker.ready ? 'Ready' : status.workflow_worker_on_demand ? 'On demand' : 'Not ready' : statusPlaceholder}</dd></div>
      <div><dt>Evaluation worker</dt><dd>{status ? status.document_worker.ready ? status.document_worker.evaluations_configured ? 'Ready' : 'Needs local model'
        : status.workflow_worker_on_demand ? 'On demand' : 'Not ready' : statusPlaceholder}</dd></div>
      <div><dt>Training worker</dt><dd>{status ? status.training_ready ? 'Ready' : 'Not ready' : statusPlaceholder}</dd></div>
      <div><dt>API CPU time</dt><dd>{status ? `${status.api_cpu_seconds.toFixed(2)} s` : statusPlaceholder}</dd></div>
      <div><dt>API peak memory (RSS)</dt><dd>{status?.api_peak_rss_bytes == null ? statusPlaceholder : `${(status.api_peak_rss_bytes / 1048576).toFixed(1)} MiB`}</dd></div>
    </dl>
    <ResetLab />
    <div className="workspace operations-workspace">
      <section className="surface" aria-label="Workflow history">
        <div className="panel-heading"><h2><Activity size={17} /> Workflow runs</h2></div>
        <div className="evaluation-body">
          <label>Workflow<select value={kind} onChange={event => setKind(event.target.value as Kind | '')}>
            <option value="">All workflows</option>{Object.entries(kinds).map(([id, name]) => <option value={id} key={id}>{name}</option>)}
          </select></label>
          {documentId && <div className="evaluation-actions"><span className="quiet" title={documentId}>Document filter: {documentId.slice(0, 8)}</span>
            <button type="button" className="button compact" onClick={() => filterDocument('')}>Clear document filter</button></div>}
          <form className="trace-lookup" onSubmit={event => { event.preventDefault(); if (isUuid(lookup.trim())) open(lookup.trim()); }}>
            <label htmlFor="operations-run" className="sr-only">Run ID</label>
            <input id="operations-run" placeholder="Run ID" value={lookup} maxLength={36} onChange={event => setLookup(event.target.value)} />
            <button className="button compact" type="submit" disabled={!isUuid(lookup.trim())}><Search size={15} /> Open run</button>
          </form>
          {listError && <OpsIssue text={listError} />}
          {!listError && !runs?.length && <p className="quiet" role="status">{runs ? 'No matching runs.' : 'Loading runs...'}</p>}
          {Boolean(runs?.length) && <ul className="operations-list">{runs?.map(run => <li key={run.run_id}>
            <button type="button" className="operations-run" aria-pressed={run.run_id === selected} onClick={() => open(run.run_id)}>
              <span><strong>{kinds[run.kind]}</strong><small>{recorded(run.recorded_at)} / {run.run_id.slice(0, 8)}</small></span><TraceState status={run.status} />
            </button></li>)}</ul>}
        </div>
      </section>
      <section className="surface" aria-label="Selected workflow trace">
        <div className="panel-heading evaluation-wrap"><h2><Activity size={17} /> {trace ? `${kinds[trace.run.kind]} trace` : 'Run trace'}</h2>
          {trace && <div className="evaluation-actions"><a className="button compact" href={ownerUrl(trace)}>Open workflow</a>
            <button className="button compact" title="Export trace JSON" onClick={() => exportTrace(trace, other, 'json')}><Download size={14} /> JSON</button>
            <button className="button compact" title="Export stage CSV" onClick={() => exportTrace(trace, other, 'csv')}>CSV</button>
            {trace.events.some(event => event.span_id && event.duration_ms != null && !['running', 'skipped'].includes(event.status) &&
              trace.events.some(start => start.span_id === event.span_id && start.status === 'running')) &&
              <a className="button compact" href={`${endpoint}/${encodeURIComponent(trace.run.run_id)}/otlp`} title="Export OpenTelemetry spans">OTLP</a>}</div>}
        </div>
        {traceError && <OpsIssue text={traceError} />}
        {!trace && !traceError && <p className="quiet padded" role="status">{selected ? 'Loading run...' : 'No run selected.'}</p>}
        {trace && <div className="evaluation-body">
          <div className="evaluation-actions"><TraceState status={trace.run.status} /><span className="quiet operations-id">{trace.run.run_id}</span></div>
          {(trace.replay_of || trace.retry_of) && <div className="evaluation-actions"><button type="button" className="button compact"
            onClick={() => open((trace.replay_of || trace.retry_of)!)}>{trace.replay_of ? 'Open replay source' : 'Open previous attempt'}</button></div>}
          {trace.document_ids.length > 0 && <div className="evaluation-actions" aria-label="Filter runs by document">
            {trace.document_ids.map(id => <button key={id} type="button" className="button compact" title={id}
              aria-pressed={documentId === id} onClick={() => filterDocument(id)}>Document / {id.slice(0, 8)}</button>)}</div>}
          <details className="snapshot" open><summary>Recorded settings</summary><Values values={trace.fields} /></details>
          {trace.replay_available && <ReplayForm key={trace.run.run_id} runId={trace.run.run_id} onOpen={id => {
            open(id); setRevision(value => value + 1);
          }} />}
          {!trace.replay_available && !trace.replay_of && trace.run.kind === 'chat' && !live(trace.run) && <p className="quiet">Replay unavailable for this snapshot.</p>}
          {trace.invalidations.length > 0 && <section className="operations-block" aria-label="Cache invalidations"><h3>Cache invalidations</h3>
            <div className="trace-table"><table><thead><tr><th scope="col">Namespace</th><th scope="col">Revision</th><th scope="col">Reason</th></tr></thead><tbody>
              {trace.invalidations.map(item => <tr key={item.sequence}><td>{item.namespace}</td><td>{item.revision}</td><td>{label(item.reason)}</td></tr>)}
            </tbody></table></div></section>}
          {trace.events.length > 0 && <section className="operations-block" aria-label="Workflow stages"><h3>Workflow stages</h3>
            {trace.older_events && <p className="quiet">Showing the latest 200 events.</p>}
            <div className="trace-table operations-events"><table><thead><tr><th scope="col">Stage</th><th scope="col">Status</th><th scope="col">Event time</th>
              <th scope="col">Duration</th></tr></thead><tbody>{trace.events.map(event => <tr key={event.sequence}>
                <th scope="row"><button type="button" className="button compact" aria-pressed={event.sequence === eventId}
                  onClick={() => setEventId(event.sequence)}>{label(event.stage)}</button></th>
                <td><TraceState status={event.status} /></td><td>{clock(event.timestamp)}</td><td>{duration(event.duration_ms)}</td>
              </tr>)}</tbody></table></div>
            {selectedEvent && <div className="operations-span"><h4>{label(selectedEvent.stage)} / event {selectedEvent.sequence}</h4>
              <Values values={{ ...selectedEvent.fields, ...(selectedEvent.span_id ? { span_id: selectedEvent.span_id } : {}),
                ...(selectedEvent.parent_span_id ? { parent_span_id: selectedEvent.parent_span_id } : {}),
                ...(selectedEvent.problem_code ? { problem_code: selectedEvent.problem_code } : {}) }} /></div>}
          </section>}
          <label>Compare with<select value={comparison} onChange={event => setCompareId(event.target.value)}>
            <option value="">No comparison</option>
            {trace.replay_of && !runs?.some(run => run.run_id === trace.replay_of) && <option value={trace.replay_of}>Replay source</option>}
            {runs?.filter(run => run.kind === trace.run.kind && run.run_id !== selected).map(run => <option value={run.run_id} key={run.run_id}>
              {recorded(run.recorded_at)} / {run.run_id.slice(0, 8)}
            </option>)}
          </select></label>
          {comparison && compareError && <OpsIssue text={compareError} />}
          {comparison && !compareError && !other && <p className="quiet" role="status">Loading comparison run...</p>}
          {other && <Compare before={other} after={trace} />}
        </div>}
      </section>
    </div>
  </>;
}