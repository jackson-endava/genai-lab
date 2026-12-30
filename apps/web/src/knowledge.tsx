import { Activity, CircleAlert, Download, FileText, FileUp, FolderSync, Layers, Play, RefreshCw, RotateCcw, Trash2, X } from 'lucide-react';
import { useEffect, useId, useRef, useState } from 'react';
import { messageOf, request } from './api';
import { artifactUrl, flush, follow, history, job, jobs, rechunk, reindex, remove, retry, scan, sources, upload } from './documents-api';
import type { DocumentEvent, History, Job, Source, Version } from './documents-api';
import { KnowledgeStorage } from './knowledge-storage';
import { chunkModes, indexes, indexUrl } from './retrieval-api';
import type { ChunkMode, IndexInfo, RetrievalSettings } from './retrieval-api';
import { duration, TraceStages, TraceState } from './trace';
import type { TraceStatus, TraceStep, TraceView } from './trace';

type DocumentStage = DocumentEvent['stage'];
const stages: Record<DocumentStage, string> = {
  queue: 'Queue', workflow: 'Workflow', scan: 'Read inbox', detect: 'Detect change',
  parse: 'Parse', chunk: 'Chunk', embed: 'Embed', stage_index: 'Stage index', verify_index: 'Verify index',
  activate: 'Activate', reconcile: 'Reconcile', tombstone: 'Tombstone', index_cleanup: 'Index cleanup',
};
const indexStages: DocumentStage[] = ['chunk', 'embed', 'stage_index', 'verify_index'];
const operations: Record<Job['operation'], string> = {
  upload: 'Upload', scan: 'Inbox scan', delete: 'Delete', reindex: 'Reindex', rechunk: 'Rechunk', flush: 'Flush Knowledge Base',
};
function workflowStages(operation: Job['operation'], indexing: boolean): DocumentStage[] {
  const optional = indexing ? indexStages : [];
  const cleanup: DocumentStage[] = indexing ? ['index_cleanup'] : [];
  if (operation === 'flush') return ['queue', 'workflow', 'tombstone', 'index_cleanup'];
  if (operation === 'reindex' || operation === 'rechunk') return ['queue', 'workflow', 'parse', ...indexStages, 'activate', ...cleanup];
  if (operation === 'delete') return ['queue', 'workflow', 'tombstone', ...cleanup];
  const sourceStages: DocumentStage[] = ['detect', 'parse', ...optional, 'activate'];
  return operation === 'upload' ? ['queue', 'workflow', ...sourceStages, ...cleanup]
    : ['queue', 'workflow', 'scan', ...sourceStages, 'reconcile', 'tombstone', ...cleanup];
}
type CitationOffsets = { start: number; end: number };
const citationLocation = () => {
  const params = new URLSearchParams(window.location.search);
  const start = params.has('start') ? Number(params.get('start')) : NaN;
  const end = params.has('end') ? Number(params.get('end')) : NaN;
  return { documentId: params.get('document') ?? '', versionId: params.get('version') ?? '',
    offsets: Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end > start ? { start, end } : undefined };
};
const states: Record<string, string> = {
  ready: 'Ready', deleted: 'Deleted', parsed: 'Parsed', queued: 'Queued', running: 'Running',
  succeeded: 'Succeeded', failed: 'Failed', cancelled: 'Interrupted', skipped: 'Skipped',
};
const formatTime = (value: string) => new Date(value).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const eventClock = new Intl.DateTimeFormat(undefined, {
  hour: '2-digit', minute: '2-digit', second: '2-digit', fractionalSecondDigits: 3,
});

function State({ value }: { value: string }) {
  const tone = value === 'ready' || value === 'parsed' ? 'succeeded' : value;
  return <span className={`trace-state ${tone}`}><span aria-hidden="true" />{states[value]}</span>;
}

function Alert({ message }: { message: string }) {
  return <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

function TextArtifact({ source, version, offsets }: { source: Source; version: Version; offsets?: CitationOffsets }) {
  const url = artifactUrl(source.document_id, version.version_id, 'text');
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const abort = new AbortController();
    request(url, { signal: abort.signal }).then(response => response.text()).then(value => {
      if (!abort.signal.aborted) setText(value);
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [url]);

  const characters = text !== null && offsets ? Array.from(text) : null;
  const cited = characters && offsets && offsets.end <= characters.length ? {
    before: characters.slice(Math.max(0, offsets.start - 300), offsets.start).join(''),
    match: characters.slice(offsets.start, offsets.end).join(''),
    after: characters.slice(offsets.end, offsets.end + 300).join(''),
  } : null;
  return <>
    <div className="span-heading"><h3>{cited ? 'Cited excerpt' : 'Extracted text'}</h3>
      <a className="button compact document-download" href={url} download="extracted.txt"><Download size={14} /> Text</a></div>
    {error ? <Alert message={error} /> : text === null ? <p className="quiet" role="status">Loading text...</p> :
      <pre className="document-text" tabIndex={0} aria-label={cited ? 'Cited text in context' : 'Extracted text preview'}>
        {cited ? <>{cited.before}<mark>{cited.match}</mark>{cited.after}</> : text.slice(0, 30000)}</pre>}
    {cited && offsets ? <p className="quiet">Source offsets {offsets.start} to {offsets.end}</p>
      : text !== null && text.length > 30000 && <p className="quiet">Preview shows the first 30,000 characters.</p>}
  </>;
}

function SourceIndexes({ documentId, versionId, revision }: { documentId: string; versionId: string; revision: number }) {
  const [catalog, setCatalog] = useState<IndexInfo[] | null>(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const abort = new AbortController();
    setError('');
    indexes(abort.signal, documentId).then(active => {
      if (!abort.signal.aborted) setCatalog(active.filter(index => index.version_id === versionId));
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [documentId, versionId, revision]);
  return <section className="document-indexes" aria-label="Retrieval indexes">
    <div className="span-heading"><h3><Layers size={14} aria-hidden="true" /> Retrieval indexes</h3></div>
    {error ? <Alert message={error} /> : catalog === null ? <p className="quiet">Loading indexes...</p> : !catalog.length ?
      <p className="quiet">Parsed only. No searchable index for the current model.</p> : <ul>{catalog.map(index => <li key={index.index_id}>
        <a className="span-link" href={indexUrl(index.index_id)} target="_blank" rel="noopener noreferrer">{chunkModes[index.mode]}</a>
        <span>{index.chunk_count} chunks{index.parent_count ? ` / ${index.parent_count} parents` : ''}</span>
      </li>)}</ul>}
  </section>;
}

function SourceDetails({ details, versionId, busy, retrievalEnabled, revision, offsets, onVersion, onDelete, onReindex }: {
  details: History; versionId: string; busy: boolean; retrievalEnabled: boolean; revision: number; offsets?: CitationOffsets;
  onVersion: (versionId: string) => void; onDelete: () => void; onReindex: () => void;
}) {
  const source = details.document;
  const version = details.versions.find(item => item.version_id === versionId)
    ?? details.versions.find(item => item.version_id === source.active_version_id) ?? details.versions[0];
  return <div className="document-details">
    <div className="span-heading document-source-heading"><div><p className="eyebrow">Version history</p><h3>{source.name}</h3></div>
      <div className="document-actions"><State value={source.state} />
        {retrievalEnabled && source.active_version_id && <button className="icon-button" title="Reindex active version" aria-label="Reindex active version"
          disabled={busy} onClick={onReindex}><Layers size={15} /></button>}
        {source.state !== 'deleted' && <button className="icon-button document-remove" title="Delete source" aria-label="Delete source"
          disabled={busy} onClick={onDelete}><Trash2 size={15} /></button>}</div></div>
    <dl className="trace-fields document-metadata">
      <dt>Source</dt><dd>{source.source === 'folder' ? 'Inbox' : 'Upload'} / {source.scope}</dd>
      <dt>Document ID</dt><dd>{source.document_id}</dd>
      <dt>Updated</dt><dd>{formatTime(source.updated_at)}</dd>
      {source.deletion_reason && <><dt>Deleted by</dt><dd>{source.deletion_reason === 'missing' ? 'Inbox reconciliation' : 'Delete request'}</dd></>}
    </dl>
    {version && <>
      <div className="document-version-row">
        <label>Version<select value={version.version_id} onChange={event => onVersion(event.target.value)}>
          {details.versions.map(item => <option key={item.version_id} value={item.version_id}>
            v{item.version} / {item.version_id === source.active_version_id ? 'Active' : states[item.state]}
          </option>)}
        </select></label>
        <a className="button compact document-download" href={artifactUrl(source.document_id, version.version_id, 'raw')}>
          <Download size={14} /> Original</a>
      </div>
      <dl className="trace-fields document-metadata">
        <dt>Version ID</dt><dd>{version.version_id}</dd>
        <dt>Original SHA-256</dt><dd>{version.sha256}</dd>
        {version.text_sha256 && <><dt>Extracted text SHA-256</dt><dd>{version.text_sha256}</dd></>}
        <dt>Parsed with</dt><dd>{version.parser_version}</dd>
        <dt>Original size</dt><dd>{version.size_bytes.toLocaleString()} bytes</dd>
        <dt>Recorded</dt><dd>{formatTime(version.created_at)}</dd>
        {version.page_count !== null && <><dt>Pages</dt><dd>{version.page_count}</dd></>}
        {version.text_characters !== null && <><dt>Extracted</dt><dd>{version.text_characters.toLocaleString()} characters</dd></>}
      </dl>
      {retrievalEnabled && version.version_id === source.active_version_id &&
        <SourceIndexes key={version.version_id} documentId={source.document_id} versionId={version.version_id} revision={revision} />}
      {version.problem && <Alert message={version.problem.message} />}
      {version.state === 'parsed' && <TextArtifact key={version.version_id} source={source} version={version}
        offsets={version.version_id === versionId ? offsets : undefined} />}
    </>}
  </div>;
}

type Feed = { run: Job; spans: DocumentEvent[] };
type PendingAction = { label: string; target?: string; execute: (key: string) => Promise<Job>; key: string };

function representative(spans: DocumentEvent[]) {
  const recent = [...spans].reverse();
  return recent.find(span => span.status === 'running') ?? recent.find(span => span.status === 'failed')
    ?? recent.find(span => span.status === 'succeeded') ?? recent[0];
}

function JobDetails({ feed, busy, retrievalEnabled, view, onViewChange, onRetry, onOpen, onInspect }: {
  feed: Feed; busy: boolean; retrievalEnabled: boolean; view: TraceView; onViewChange: (view: TraceView) => void;
  onRetry: () => void; onOpen: (id: string) => void;
  onInspect: (id: string, versionId?: string) => void;
}) {
  const [picked, setPicked] = useState<{ stage: DocumentStage; spanId?: string } | null>(null);
  const detailsId = useId();
  const run = feed.run;
  const latest = [...new Map(feed.spans.map(span => [span.span_id, span])).values()];
  const stage = picked?.stage ?? representative(latest)?.stage ?? 'queue';
  const occurrences = latest.filter(span => span.stage === stage);
  const span = occurrences.find(entry => entry.span_id === picked?.spanId) ?? representative(occurrences);
  const fallback: TraceStatus = run.status === 'queued' || run.status === 'running' ? 'pending' : 'not_run';
  const indexing = (fallback === 'pending' && retrievalEnabled) || latest.some(entry => indexStages.includes(entry.stage) || entry.stage === 'index_cleanup');
  const steps: TraceStep<DocumentStage>[] = workflowStages(run.operation, indexing).map(name => {
    const recorded = representative(latest.filter(entry => entry.stage === name));
    return { id: name, label: stages[name], status: recorded?.status ?? fallback, durationMs: recorded?.duration_ms };
  });
  const started = span && feed.spans.find(entry => entry.span_id === span.span_id && entry.status === 'running'
    && entry.sequence < span.sequence);
  const documentId = span?.document_id;
  const metadata = span?.metadata;
  const summary = Object.entries(latest.filter(entry => entry.stage === 'workflow' && entry.counts !== null).at(-1)?.counts ?? {});
  function versionLink(versionId: string | null) {
    return versionId && documentId ? <button className="span-link" onClick={() => onInspect(documentId, versionId)}>
      {versionId}</button> : 'No active version';
  }
  return <>
    <TraceStages view={view} onViewChange={onViewChange} steps={steps} selected={stage} detailsId={detailsId}
      onSelect={name => setPicked({ stage: name })} indicator={<span role="status"><TraceState status={run.status} /></span>} />
    {summary.length > 0 && <dl className="document-counts" aria-label="Job results">
      {summary.map(([outcome, count]) => <div key={outcome}><dt>{outcome}</dt><dd>{count}</dd></div>)}
    </dl>}
    <div id={detailsId} className="span-details document-stage-details" role="region" aria-label="Selected step details">
      <div className="span-heading"><h3>{stages[stage]}</h3><TraceState status={span?.status ?? fallback} /></div>
      {occurrences.length > 1 && <label className="document-occurrence">Stage occurrence
        <select value={span?.span_id} onChange={event => setPicked({ stage, spanId: event.target.value })}>
          {occurrences.map((entry, index) => <option key={entry.span_id} value={entry.span_id}>
            {index + 1} / {states[entry.status]}{entry.document_id ? ` / ${entry.document_id.slice(0, 8)}` : ''}
          </option>)}
        </select></label>}
      {span ? <>
        {span.reason && <p className="quiet">{span.reason}</p>}
        {span.problem && <Alert message={span.problem.message} />}
        <dl className="trace-fields">
          <dt>Span ID</dt><dd>{span.span_id}</dd>
          {span.parent_span_id && <><dt>Parent span</dt><dd>{span.parent_span_id}</dd></>}
          {started && <><dt>Started</dt><dd><time dateTime={started.timestamp}>{eventClock.format(new Date(started.timestamp))}</time></dd></>}
          <dt>Recorded</dt><dd><time dateTime={span.timestamp}>{eventClock.format(new Date(span.timestamp))}</time></dd>
          {span.duration_ms !== null && <><dt>Duration</dt><dd>{duration(span.duration_ms)}</dd></>}
          {span.outcome && <><dt>Outcome</dt><dd>{span.outcome}</dd></>}
          {span.problem && <><dt>Error code</dt><dd>{span.problem.code}</dd></>}
          {metadata && <>
            <dt>Source</dt><dd>{metadata.source === 'folder' ? 'Inbox' : 'Upload'}</dd>
            {metadata.inbox_entries !== null && <><dt>Inbox entries</dt><dd>{metadata.inbox_entries}</dd></>}
            {metadata.sha256 && <><dt>File SHA-256</dt><dd>{metadata.sha256}</dd></>}
            {metadata.previous_sha256 && <><dt>Prior SHA-256</dt><dd>{metadata.previous_sha256}</dd></>}
            {metadata.size_bytes !== null && <><dt>File size</dt><dd>{metadata.size_bytes.toLocaleString()} bytes</dd></>}
            {metadata.parser_version && <><dt>Parser</dt><dd>{metadata.parser_version}</dd></>}
            {metadata.page_count !== null && <><dt>Pages</dt><dd>{metadata.page_count}</dd></>}
            {metadata.text_characters !== null && <><dt>Extracted</dt><dd>{metadata.text_characters.toLocaleString()} characters</dd></>}
            {metadata.embedding_model && <><dt>Embedding model</dt><dd>{metadata.embedding_model}</dd></>}
            {metadata.embedding_digest && <><dt>Embedding digest</dt><dd>{metadata.embedding_digest}</dd></>}
            {metadata.vector_dimension != null && <><dt>Dimensions</dt><dd>{metadata.vector_dimension}</dd></>}
            {metadata.indexed_chunks != null && <><dt>Indexed chunks</dt><dd>{metadata.indexed_chunks}</dd></>}
            {metadata.index_ids?.length ? <><dt>Index IDs</dt><dd>{metadata.index_ids.join(', ')}</dd></> : null}
          </>}
          {documentId && <>
            <dt>Document ID</dt><dd>{documentId}</dd>
            <dt>Before</dt><dd>{versionLink(span.before_version_id)}</dd>
            <dt>After</dt><dd>{versionLink(span.after_version_id)}</dd>
            {span.attempted_version_id && <><dt>Attempted</dt><dd>{versionLink(span.attempted_version_id)}</dd></>}
          </>}
        </dl>
        {documentId && <button className="button compact document-inspect" onClick={() =>
          onInspect(documentId, span.attempted_version_id ?? span.after_version_id ?? span.before_version_id ?? undefined)}>
          <FileText size={14} /> Inspect source</button>}
      </> : <p className="quiet">{fallback === 'pending' ? 'Waiting for this stage.' : 'This stage did not run.'}</p>}
    </div>
    {run.status === 'failed' && <div className="document-retry"><button className="button compact" onClick={onRetry} disabled={busy}>
      <RotateCcw size={14} /> {run.operation === 'flush' ? 'Retry purge cleanup' : 'Retry job'}</button></div>}
    <details className="snapshot">
      <summary>Job details</summary>
      <dl className="trace-fields">
        <dt>Run ID</dt><dd><a className="span-link" href={`/operations?run=${encodeURIComponent(run.run_id)}`}>{run.run_id}</a></dd>
        <dt>Trace ID</dt><dd>{run.trace_id}</dd>
        <dt>Request ID</dt><dd>{run.request_id}</dd>
        <dt>Trigger</dt><dd>{run.config_snapshot.trigger}</dd>
        <dt>Queued</dt><dd>{formatTime(run.started_at)}</dd>
        {run.processing_at && <><dt>Started</dt><dd>{formatTime(run.processing_at)}</dd></>}
        {run.ended_at && <><dt>Finished</dt><dd>{formatTime(run.ended_at)}</dd></>}
        {Object.entries(run.config_snapshot.parsers).map(([kind, parser]) => <div className="document-metadata-pair" key={kind}>
          <dt>{kind === 'pdf' ? 'PDF parser' : 'Text parser'}</dt><dd>{parser}</dd>
        </div>)}
        {run.retry_of && <><dt>Retry of</dt><dd><button className="span-link" onClick={() => onOpen(run.retry_of!)}>{run.retry_of}</button></dd></>}
      </dl>
    </details>
  </>;
}

export function KnowledgeBase({ retrieval, retrievalError, onRefresh }: {
  retrieval: RetrievalSettings | null; retrievalError: string; onRefresh: () => void;
}) {
  const [citation] = useState(citationLocation);
  const [includeDeleted, setIncludeDeleted] = useState(false);
  const [inventory, setInventory] = useState<{ sources: Source[]; jobs: Job[] } | null>(null);
  const [revision, setRevision] = useState(0);
  const [traceRevision, setTraceRevision] = useState(0);
  const [selected, setSelected] = useState({ documentId: citation.documentId, versionId: citation.versionId });
  const [details, setDetails] = useState<History | null>(null);
  const [pickedJob, setPickedJob] = useState('');
  const [jobView, setJobView] = useState<TraceView>('graph');
  const [feed, setFeed] = useState<Feed | null>(null);
  const [loadError, setLoadError] = useState('');
  const [sourceError, setSourceError] = useState('');
  const [jobError, setJobError] = useState('');
  const [actionError, setActionError] = useState('');
  const [pending, setPending] = useState<PendingAction | null>(null);
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const sourceHeading = useRef<HTMLElement>(null);
  const preparation = useRef<HTMLDivElement>(null);
  const retrievalEnabled = retrieval?.enabled === true;
  const actionsLocked = busy || pending !== null;
  const chosenJob = pickedJob || inventory?.jobs[0]?.run_id || '';
  const updatedAt = inventory?.sources.find(source => source.document_id === selected.documentId)?.updated_at;
  const documentId = selected.documentId;
  const currentDetails = details?.document.document_id === documentId ? details : null;
  const currentFeed = feed?.run.run_id === chosenJob ? feed : null;
  const maintenanceLocked = actionsLocked || [currentFeed?.run, ...(inventory?.jobs ?? [])].some(run => run &&
    (run.operation === 'flush' || run.operation === 'rechunk') && (run.status === 'queued' || run.status === 'running'));

  useEffect(() => {
    const abort = new AbortController();
    let timer: number | undefined;
    async function refresh() {
      try {
        const [registry, recent] = await Promise.all([sources(includeDeleted, abort.signal), jobs(abort.signal)]);
        if (!abort.signal.aborted) { setInventory({ sources: registry, jobs: recent }); setLoadError(''); }
      } catch (issue) { if (!abort.signal.aborted) setLoadError(messageOf(issue)); }
      finally { if (!abort.signal.aborted) timer = window.setTimeout(refresh, 3000); }
    }
    void refresh();
    return () => { abort.abort(); window.clearTimeout(timer); };
  }, [includeDeleted, revision]);

  useEffect(() => {
    if (!documentId) return;
    const abort = new AbortController();
    setSourceError('');
    history(documentId, abort.signal).then(result => {
      if (!abort.signal.aborted) setDetails(result);
    }).catch(issue => { if (!abort.signal.aborted) setSourceError(messageOf(issue)); });
    return () => abort.abort();
  }, [documentId, updatedAt, revision]);

  useEffect(() => {
    if (!chosenJob) return;
    const abort = new AbortController();
    setJobError('');
    async function inspect() {
      try {
        const run = await job(chosenJob, abort.signal);
        if (abort.signal.aborted) return;
        setFeed({ run, spans: [] });
        await follow(chosenJob, span => {
          if (abort.signal.aborted || span.run_id !== chosenJob) return;
          setFeed(current => current?.run.run_id === chosenJob ? {
            run: span.stage === 'workflow' && span.status === 'running' && current.run.status === 'queued'
              ? { ...current.run, status: 'running', processing_at: span.timestamp } : current.run,
            spans: [...current.spans, span],
          } : current);
        }, abort.signal);
        if (abort.signal.aborted) return;
        if (run.status === 'queued' || run.status === 'running') {
          const ended = await job(chosenJob, abort.signal);
          if (abort.signal.aborted) return;
          setFeed(current => current?.run.run_id === chosenJob ? { ...current, run: ended } : current);
        }
        setRevision(current => current + 1);
        if (run.operation === 'rechunk') onRefresh();
      } catch (issue) { if (!abort.signal.aborted) setJobError(messageOf(issue)); }
    }
    void inspect();
    return () => abort.abort();
  }, [chosenJob, traceRevision]);

  function inspectSource(nextId: string, versionId = '') {
    setSelected({ documentId: nextId, versionId });
  }

  function prepare(action: Omit<PendingAction, 'key'>) {
    setPending({ ...action, key: crypto.randomUUID() });
    setActionError('');
    preparation.current?.focus();
  }

  function prepareRechunk(mode: ChunkMode) {
    if (mode === retrieval?.chunk_mode || !window.confirm(
      `Change the default to ${chunkModes[mode]}? Every active source will be rechunked and re-embedded. The default changes only after verification.`,
    )) return;
    prepare({ label: 'Rechunk Knowledge Base', target: chunkModes[mode], execute: key => rechunk(mode, key) });
  }

  function prepareFlush() {
    const confirmation = window.prompt('Permanently delete all Knowledge Base documents, including uploaded copies, versions, extracted text, and embeddings? This cannot be undone. Original inbox files and chat runs will remain. Type DELETE ALL to prepare.');
    if (confirmation === null) return;
    if (confirmation !== 'DELETE ALL') { setActionError('Type DELETE ALL exactly to prepare this action.'); return; }
    prepare({ label: 'Flush Knowledge Base', target: 'All documents and versions', execute: key => flush(confirmation, key) });
  }

  async function runPending() {
    if (!pending || busy) return;
    setBusy(true);
    setActionError('');
    try {
      const submitted = await pending.execute(pending.key);
      setPending(null);
      setFeed({ run: submitted, spans: [] });
      setPickedJob(submitted.run_id);
      setRevision(current => current + 1);
    } catch (issue) { setActionError(messageOf(issue)); }
    finally { setBusy(false); }
  }

  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Knowledge Base</h1></div>
      <div className="document-actions">
        <button className="button" onClick={() => prepare({ label: 'Scan inbox', execute: scan })} disabled={actionsLocked}>
          <FolderSync size={16} /> Scan inbox</button>
        <button className="button" onClick={() => input.current?.click()} disabled={actionsLocked}><FileUp size={16} /> Upload</button>
        <input ref={input} hidden type="file" aria-label="Choose a document" accept=".pdf,.txt,.md,.markdown" onChange={event => {
          const file = event.target.files?.[0];
          event.target.value = '';
          if (!file || actionsLocked) return;
          if (file.size === 0 || file.size > 10 * 1024 * 1024) {
            setPending(null);
            setActionError('Choose a nonempty document of at most 10 MiB.');
            return;
          }
          prepare({ label: 'Upload', target: file.name, execute: key => upload(file, key) });
        }} />
      </div>
    </header>
    <div ref={preparation} tabIndex={-1} className="document-preparation" role="group" aria-label="Pending document action">
      <div role="status">
        <p className="eyebrow">Pending action</p>
        <p><strong>{pending?.label ?? 'None'}</strong>{pending?.target && <> / <span>{pending.target}</span></>}</p>
      </div>
      <div className="document-actions">
        <button className="icon-button" title="Clear pending action" aria-label="Clear pending action" disabled={!pending || busy}
          onClick={() => { setPending(null); setActionError(''); }}><X size={15} /></button>
        <button className="button document-primary document-run" disabled={!pending || busy} onClick={() => void runPending()}>
          <Play size={16} /> {busy ? 'Queuing...' : 'Run'}</button>
      </div>
    </div>
    {(actionError || loadError) && <Alert message={actionError || loadError} />}
    <div className="workspace">
      <section ref={sourceHeading} tabIndex={-1} className="surface document-panel" aria-label="Document sources">
        <div className="panel-heading"><h2><FileText size={17} /> Sources</h2><div className="document-actions">
          <label className="document-filter"><input type="checkbox" checked={includeDeleted}
            onChange={event => setIncludeDeleted(event.target.checked)} /> Include deleted</label>
          <button className="icon-button" title="Refresh knowledge base" aria-label="Refresh knowledge base" onClick={() => {
            setRevision(current => current + 1); setTraceRevision(current => current + 1);
          }}><RefreshCw size={15} /></button></div></div>
        {inventory && inventory.sources.length > 0 ? <ul className="document-sources" aria-label="Registered sources">
          {inventory.sources.map(source => <li key={source.document_id}><button className="document-row"
            aria-pressed={documentId === source.document_id} onClick={() => inspectSource(source.document_id)}>
            <span><strong>{source.name}</strong><small>{source.source === 'folder' ? 'Inbox' : 'Upload'}</small></span>
            <State value={source.state} />
          </button></li>)}
        </ul> : <p className="quiet padded" role="status">{inventory ? 'No sources' : loadError ? 'Sources unavailable' : 'Loading sources...'}</p>}
        {sourceError && <Alert message={sourceError} />}
        {documentId && !currentDetails && !sourceError && <p className="quiet padded" role="status">Loading versions...</p>}
        {currentDetails && <SourceDetails details={currentDetails} versionId={selected.versionId} busy={actionsLocked}
          retrievalEnabled={retrievalEnabled} revision={revision}
          offsets={citation.documentId === documentId && citation.versionId === selected.versionId ? citation.offsets : undefined}
          onReindex={() => prepare({ label: 'Reindex', target: currentDetails.document.name, execute: key => reindex(documentId, key) })}
          onVersion={versionId => inspectSource(documentId, versionId)} onDelete={() => {
            if (window.confirm('Prepare to delete this source from the active registry? Its history and any inbox file will be kept.')) {
              prepare({ label: 'Delete source', target: currentDetails.document.name, execute: key => remove(documentId, key) });
            }
          }} />}
      </section>
      <section className="surface document-panel" aria-label="Document run trace">
        <div className="panel-heading"><h2><Activity size={17} /> Run trace</h2></div>
        {chosenJob && <label className="document-job-select">Recent jobs<select value={chosenJob} onChange={event => setPickedJob(event.target.value)}>
          {!inventory?.jobs.some(item => item.run_id === chosenJob) && <option value={chosenJob}>Selected job</option>}
          {inventory?.jobs.map(item => <option key={item.run_id} value={item.run_id}>
            {operations[item.operation]} / {formatTime(item.started_at)} / {states[item.status]}
          </option>)}
        </select></label>}
        {jobError && <Alert message={jobError} />}
        {currentFeed ? <JobDetails key={currentFeed.run.run_id} feed={currentFeed} busy={actionsLocked} retrievalEnabled={retrievalEnabled}
          view={jobView} onViewChange={setJobView}
          onRetry={() => prepare({ label: currentFeed.run.operation === 'flush' ? 'Retry purge cleanup' : 'Retry job',
            target: chosenJob, execute: key => retry(chosenJob, key) })}
          onOpen={setPickedJob} onInspect={(nextId, versionId) => {
            inspectSource(nextId, versionId); sourceHeading.current?.focus();
          }} /> : <p className="quiet padded" role="status">{chosenJob ? jobError ? 'Job unavailable' : 'Loading job...' :
            inventory ? 'No document jobs yet' : loadError ? 'Jobs unavailable' : 'Loading jobs...'}</p>}
      </section>
    </div>
    <KnowledgeStorage settings={retrieval} settingsError={retrievalError} revision={revision} locked={maintenanceLocked}
      onRefresh={() => { setRevision(current => current + 1); onRefresh(); }} onRechunk={prepareRechunk} onFlush={prepareFlush} />
  </>;
}