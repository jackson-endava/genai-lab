import { Activity, CircleAlert, ClipboardList, Database, ListChecks, Play, RefreshCw, Search, Square, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf, stream } from './api';
import type { Model } from './api';
import { auditCache, cacheLookup, cacheStats, deleteCacheEntry, hideCacheInvalidation, invalidateCache } from './cache-api';
import type { CacheAudit, CacheDecision, CacheProbe, CacheStats } from './cache-api';
import { CacheBadge, CacheDecisionDetails, CacheEntryDetails, cacheLabel } from './cache-details';
import { sourceUrl } from './documents-api';
import { IndexedDocumentSelect } from './indexed-document-select';
import type { GroundedResult, SearchOptions } from './retrieval-api';
import { useOutputTokens } from './sampling';
import { clock, duration } from './trace';

const defaultQuestion = 'What does AWS Bedrock mean?';
const modelFixture = [
  { query: defaultQuestion, expected_reuse: true, label: 'Exact repeat' },
  { query: 'What is AWS Bedrock?', expected_reuse: true, label: 'Paraphrase' },
  { query: 'What does AWS Bedrock mean today?', expected_reuse: false, label: 'Time-qualified query' },
];
const ragFixture = [
  { query: 'What does the document say about Affected services?', expected_reuse: true, label: 'Exact repeat' },
  { query: 'What do the documents say about Affected services?', expected_reuse: true, label: 'Paraphrase' },
  { query: 'What does the document say about Affected services today?', expected_reuse: false, label: 'Time-qualified query' },
];
type Removal = { kind: 'entry'; id: string } | { kind: 'invalidation'; sequence: number };
type RequestAction = 'ask' | 'lookup' | 'audit' | 'invalidate';

function CacheIssue({ text }: { text: string }) {
  return <p className="alert evaluation-issue" role="alert"><CircleAlert size={16} aria-hidden="true" />{text}</p>;
}

function Metrics({ stats }: { stats: CacheStats }) {
  const hits = stats.exact_hits + stats.semantic_hits;
  const lookups = hits + stats.misses;
  return <dl className="evaluation-metrics cache-metrics" aria-label="Recent chat cache measurements">
    <div><dt>Hit rate</dt><dd>{lookups ? `${(100 * hits / lookups).toFixed(1)}%` : '-'}</dd><small>{hits} / {lookups} lookups</small></div>
    <div><dt>Exact hits</dt><dd>{stats.exact_hits}</dd></div><div><dt>Semantic hits</dt><dd>{stats.semantic_hits}</dd></div>
    <div><dt>Misses / bypasses</dt><dd>{stats.misses} / {stats.bypasses}</dd></div>
    <div><dt>Generations skipped</dt><dd>{hits}</dd><small>{duration(stats.saved_generation_ms)} original generation time</small></div>
  </dl>;
}

function ActivityPanel({ stats, busy, onDecision, onRemove }: {
  stats: CacheStats; busy: boolean; onDecision: (decision: CacheDecision) => void; onRemove: (item: Removal) => void;
}) {
  const [view, setView] = useState<'decisions' | 'entries' | 'invalidations'>('decisions');
  return <section className="surface cache-activity" aria-label="Cache activity">
    <div className="panel-heading cache-panel-heading">
      <h2><Activity size={17} /> Cache activity</h2>
      <div className="segments cache-segments" aria-label="Activity view">
        {(['decisions', 'entries', 'invalidations'] as const).map(item => <button key={item} type="button"
          className={view === item ? 'active' : ''} aria-pressed={view === item} onClick={() => setView(item)}>
          {item[0].toUpperCase() + item.slice(1)}</button>)}
      </div>
    </div>
    {view === 'decisions' && (stats.recent.length ? <div className="trace-table cache-activity-table"><table>
      <thead><tr><th>Time</th><th>Decision</th><th>Namespace</th><th>Lookup time</th><th>Run</th></tr></thead>
      <tbody>{stats.recent.map(item => <tr key={item.run_id}><td>{clock(item.timestamp)}</td>
        <td><button className="span-link" onClick={() => onDecision(item.decision)}><CacheBadge verdict={item.decision.verdict} /></button></td>
        <td>{item.decision.namespace ?? '-'}</td><td>{duration(item.duration_ms)}</td>
        <td><a href={`/chat?run=${item.run_id}`} target="_blank" rel="noopener noreferrer" title={item.run_id}>{item.run_id.slice(0, 8)}</a></td>
      </tr>)}</tbody></table></div> : <p className="quiet padded">No recorded chat decisions</p>)}
    {view === 'entries' && (stats.entries.length ? <div className="evaluation-body">
      <p className="quiet">Unexpired Redis entries / {stats.entries.length} of {stats.capacity}</p>
      {stats.entries.map(item => <div className="cache-entry-row" key={item.entry_id}>
        <details className="evaluation-disclosure">
          <summary>{item.namespace} / {item.entry_id.slice(0, 8)}</summary><CacheEntryDetails entry={item} />
        </details>
        <button className="icon-button" type="button" disabled={busy} title="Delete cache entry"
          aria-label={`Delete cache entry ${item.entry_id.slice(0, 8)}`} onClick={() => onRemove({ kind: 'entry', id: item.entry_id })}><Trash2 size={14} /></button>
      </div>)}
    </div> : <p className="quiet padded">No unexpired entries</p>)}
    {view === 'invalidations' && (stats.invalidations.length ? <div className="trace-table cache-activity-table"><table>
      <thead><tr><th>Time</th><th>Namespace</th><th>Revision</th><th>Reason</th><th className="cache-action-cell" scope="col">Action</th></tr></thead>
      <tbody>{stats.invalidations.map(item => <tr key={item.sequence}><td>{new Date(item.occurred_at).toLocaleString()}</td>
        <td>{item.namespace}</td><td>{item.revision}</td><td>{cacheLabel(item.reason)}{item.origin_run_id && <div>
          <a className="span-link" href={`/operations?run=${encodeURIComponent(item.origin_run_id)}`}>Origin run</a></div>}</td>
        <td className="cache-action-cell"><button className="icon-button" type="button" disabled={busy} title="Remove from invalidation history"
          aria-label={`Remove invalidation ${item.sequence} from history`} onClick={() => onRemove({ kind: 'invalidation', sequence: item.sequence })}><Trash2 size={14} /></button></td>
      </tr>)}</tbody>
    </table></div> : <p className="quiet padded">No recorded invalidations</p>)}
  </section>;
}

export function CacheLab({ model, documentsAvailable, reranker }: { model?: Model; documentsAvailable: boolean; reranker: boolean }) {
  const [stats, setStats] = useState<CacheStats | null>(null);
  const [query, setQuery] = useState(defaultQuestion);
  const [source, setSource] = useState<'model' | 'document' | ''>('');
  const [documentId, setDocumentId] = useState('');
  const [top, setTop] = useState(1);
  const outputTokens = useOutputTokens(model, { grounded: source === 'document' });
  const [rerank, setRerank] = useState(false);
  const [result, setResult] = useState<CacheDecision | null>(null);
  const [audit, setAudit] = useState<CacheAudit | null>(null);
  const [answer, setAnswer] = useState('');
  const [grounded, setGrounded] = useState<GroundedResult | null>(null);
  const [runId, setRunId] = useState('');
  const [revision, setRevision] = useState(0);
  const [loadError, setLoadError] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState<RequestAction | 'remove' | null>(null);
  const action = useRef<AbortController | null>(null);
  const invalidateKey = useRef<{ namespace: string; key: string } | null>(null);
  const namespace = documentId ? `rag:document:${documentId}` : 'chat:local';
  const fixture = documentId ? ragFixture : modelFixture;
  const selectedSource = source === 'model' || (source === 'document' && documentsAvailable && documentId !== '');
  const ready = Boolean(stats?.enabled && model && selectedSource);
  const validSettings = outputTokens.valid && (!documentId || (Number.isInteger(top) && top >= 1 && top <= 8));
  const cacheStatus = loadError ? 'Cache status unavailable'
    : !stats ? 'Checking cache status...'
    : !stats.enabled ? 'Cache disabled (CACHE_ENABLED is off)'
    : stats.error ? 'Cache enabled, statistics incomplete'
    : `Cache enabled / TTL ${stats.ttl_seconds} s / Minimum similarity ${stats.minimum_similarity.toFixed(2)}`;
  const decisionStatus = busy === 'ask' ? 'Waiting for cache decision...' : busy === 'lookup' ? 'Looking up cached answers...' : 'No lookup result yet';

  useEffect(() => {
    const abort = new AbortController();
    cacheStats(abort.signal).then(data => {
      if (!abort.signal.aborted) { setStats(data); setLoadError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setLoadError(messageOf(issue)); });
    return () => abort.abort();
  }, [revision]);

  useEffect(() => () => action.current?.abort(), []);

  function show(decision: CacheDecision | null) { setResult(decision); setAnswer(''); setGrounded(null); setRunId(''); }

  function clearDecision() { show(null); setNotice(''); setError(''); }

  function changeQuestion(value: string) { setQuery(value); clearDecision(); }

  async function perform(operation: RequestAction | Removal) {
    const kind = typeof operation === 'string' ? operation : 'remove';
    if (action.current || (!ready && kind !== 'invalidate' && kind !== 'remove')) return;
    if (kind === 'invalidate' && !selectedSource) return;
    if (kind === 'invalidate' && !window.confirm(documentId
      ? 'Invalidate cached answers for this document? The document and other caches will remain.'
      : 'Invalidate model-only answers? Document caches will remain.')) return;
    if (typeof operation !== 'string' && !window.confirm(operation.kind === 'entry'
      ? 'Delete this cached answer? Other entries and source documents will remain.'
      : 'Remove this invalidation from history? Its revision will remain in effect.')) return;
    if ((kind === 'ask' || kind === 'lookup') && !query.trim()) return;
    if (kind !== 'invalidate' && kind !== 'remove' && !validSettings) return;
    const abort = new AbortController();
    action.current = abort;
    setBusy(kind); setError(''); setNotice('');
    if (kind === 'ask' || kind === 'lookup') show(null);
    const retrieval: Partial<SearchOptions> | undefined = documentId ? { document_id: documentId, top_k: top, rerank: rerank && reranker } : undefined;
    const probe: CacheProbe = { query: query.trim(), model: model?.name, max_tokens: outputTokens.override, retrieval };
    try {
      if (typeof operation !== 'string') {
        if (operation.kind === 'entry') {
          const removed = await deleteCacheEntry(operation.id, abort.signal);
          setNotice(removed.semantic_cleanup_complete ? 'Cache entry deleted.' : 'Cached answer deleted. Qdrant cleanup could not be confirmed; any remaining candidate cannot be reused.');
        } else {
          await hideCacheInvalidation(operation.sequence, abort.signal);
          setNotice('Invalidation removed from history. Its revision is still in effect.');
        }
        show(null); setAudit(null);
      } else if (kind === 'lookup') {
        const { answer: cachedAnswer, citations, ...decision } = await cacheLookup(probe, abort.signal);
        setResult(decision);
        if (cachedAnswer !== null) {
          setAnswer(citations.length ? `${cachedAnswer} [${citations.map(item => item.number).join(', ')}]` : cachedAnswer);
          if (citations.length) setGrounded({ status: 'cited', citations });
        } else if (decision.verdict === 'miss') {
          setNotice('No cached answer. Use Ask with cache to generate one.');
        }
      } else if (kind === 'audit') {
        setAudit(null);
        setAudit(await auditCache(fixture.map(item => ({ ...probe, query: item.query, expected_reuse: item.expected_reuse })), abort.signal));
      } else if (kind === 'invalidate') {
        if (invalidateKey.current?.namespace !== namespace) invalidateKey.current = { namespace, key: crypto.randomUUID() };
        const event = await invalidateCache(namespace, invalidateKey.current.key, abort.signal);
        invalidateKey.current = null;
        show(null); setAudit(null); setNotice(`Invalidated ${event.namespace} at revision ${event.revision}.`);
      } else {
        let completed = false;
        await stream('/api/chat', update => {
          if (update.kind === 'span') {
            if (update.value.cache) setResult(update.value.cache);
            if (update.value.stage === 'generation' && update.value.status === 'succeeded' && update.value.reason) setNotice(update.value.reason);
          } else if (update.kind === 'delta') setAnswer(value => value + update.value.text);
          else if (update.kind === 'grounded') setGrounded(update.value);
          else if (update.kind === 'done') { completed = true; setRunId(update.value.run_id); }
          else if (update.kind === 'problem') throw new Error(update.value.message);
        }, { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: abort.signal,
          body: JSON.stringify({ model: probe.model, messages: [{ role: 'user', content: probe.query }], cache: true,
            temperature: 0, max_tokens: probe.max_tokens, retrieval }) });
        if (!completed) throw new Error('The run did not finish.');
      }
    } catch (issue) { if (!abort.signal.aborted) setError(messageOf(issue)); }
    finally { action.current = null; setBusy(null); setRevision(value => value + 1); }
  }

  function ask(event: FormEvent<HTMLFormElement>) { event.preventDefault(); void perform('ask'); }

  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Cache Lab</h1></div>
      <div className="evaluation-actions"><span className="quiet" role="status">{cacheStatus}</span>
        <button className="icon-button" type="button" title="Refresh cache data" aria-label="Refresh cache data" disabled={busy !== null}
          onClick={() => setRevision(value => value + 1)}><RefreshCw size={15} /></button></div>
    </header>
    {(loadError || stats?.error) && <CacheIssue text={loadError || stats?.error || ''} />}
    {notice && <p className="quiet prompt-notice" role="status">{notice}</p>}
    {stats && <Metrics stats={stats} />}
    <div className="workspace cache-workspace">
      <section className="surface" aria-label="Cache request">
        <div className="panel-heading"><h2><Database size={16} /> {source === 'document' ? 'Document RAG' : source === 'model' ? 'Model only' : 'Cache request'}</h2><span className="quiet cache-model">{model?.name ?? 'Local model required'}</span></div>
        <form className="evaluation-body" onSubmit={ask}>
          <label>Answer source<select value={source} disabled={busy !== null} required onChange={event => {
            const value = event.target.value;
            setSource(value === 'model' || value === 'document' ? value : '');
            setDocumentId(''); setAudit(null); clearDecision();
          }}>
            <option value="">Select a source</option>
            <option value="model">Model only</option>
            <option value="document" disabled={!documentsAvailable}>Document</option>
          </select></label>
          <label>Question<textarea value={query} onChange={event => changeQuestion(event.target.value)} placeholder={defaultQuestion}
            maxLength={480} rows={3} disabled={busy !== null} required /></label>
          {source === 'document' && <IndexedDocumentSelect label="Document" allLabel="Select an indexed document" value={documentId}
            onChange={value => { setDocumentId(value); setAudit(null); clearDecision(); }} disabled={busy !== null} required />}
          <div className="prompt-pair">
            <label>Max output tokens<input type="number" min={outputTokens.minimum} max={outputTokens.maximum} step="1" value={outputTokens.value}
              placeholder={outputTokens.placeholder} title="Clear to use the model default" disabled={busy !== null}
              onChange={event => { outputTokens.setValue(event.target.value); setAudit(null); clearDecision(); }} /></label>
            {documentId && <label>Top passages<input type="number" min="1" max="8" value={top} disabled={busy !== null}
              onChange={event => { setTop(event.target.valueAsNumber || 1); setAudit(null); clearDecision(); }} /></label>}
          </div>
          {error && <CacheIssue text={error} />}
          <div className="evaluation-actions">
            <button type="submit" className="button prompt-primary" disabled={!ready || busy !== null || !query.trim() || !validSettings}>
              <Play size={15} /> {busy === 'ask' ? 'Asking...' : 'Ask with cache'}</button>
            <button type="button" className="button" onClick={() => void perform('lookup')} disabled={!ready || busy !== null || !query.trim() || !validSettings}>
              <Search size={15} /> Lookup only</button>
            {busy && busy !== 'remove' && busy !== 'invalidate' && <button className="icon-button" type="button" title="Stop request" aria-label="Stop request" onClick={() => action.current?.abort()}><Square size={14} /></button>}
            {documentId && reranker && <label className="document-filter"><input type="checkbox" checked={rerank} disabled={busy !== null}
              onChange={event => { setRerank(event.target.checked); setAudit(null); clearDecision(); }} /> Rerank</label>}
          </div>
          <div className="evaluation-actions cache-secondary-actions">
            <button className="button compact" type="button" disabled={busy !== null} onClick={() => changeQuestion(fixture[0].query)}>
              <ClipboardList size={14} /> Load fixture question</button>
            <button className="button compact" type="button" disabled={!ready || busy !== null || !validSettings} onClick={() => void perform('audit')}>
              <ListChecks size={14} /> Fixture audit</button>
            <button className="button compact knowledge-danger" type="button" disabled={!stats || !selectedSource || busy !== null} onClick={() => void perform('invalidate')}>
              <Trash2 size={14} /> {documentId ? 'Invalidate document cache' : 'Invalidate model cache'}</button>
          </div>
        </form>
      </section>
      <section className="surface" aria-label="Cache decision">
        <div className="panel-heading"><h2><Search size={16} /> Lookup decision</h2>
          {runId && <a className="span-link" href={`/chat?run=${runId}`} target="_blank" rel="noopener noreferrer">Open trace</a>}</div>
        <div className="evaluation-body">
          {result ? <CacheDecisionDetails decision={result} /> : <p className="quiet" role="status">{decisionStatus}</p>}
          {answer && <div className="cache-answer"><p>{answer}</p>{grounded && <ul className="citation-list" aria-label="Answer sources">
            {grounded.citations.map(item => <li key={item.number}>
              <a href={sourceUrl(item.document_id, item.version_id, item)} target="_blank" rel="noopener noreferrer">[{item.number}] {item.name}</a>
            </li>)}
          </ul>}</div>}
        </div>
      </section>
    </div>
    {audit && <section className="surface cache-activity" aria-label="Fixture cache evaluation">
      <div className="panel-heading"><h2><ListChecks size={16} /> Fixture audit</h2><span className="quiet">{audit.false_hits} false hits / {audit.hits} hits
        {audit.false_hit_rate !== null && ` (${(100 * audit.false_hit_rate).toFixed(0)}%)`}</span></div>
      <div className="trace-table cache-activity-table"><table><thead><tr><th>Case</th><th>Expected</th><th>Observed</th><th>Check</th></tr></thead>
        <tbody>{audit.cases.map((item, index) => <tr key={fixture[index].label}><th scope="row">{fixture[index].label}</th>
          <td>{item.expected_reuse ? 'Hit' : 'No reuse'}</td><td><button className="span-link" onClick={() => show(item.decision)}><CacheBadge verdict={item.decision.verdict} /></button></td>
          <td>{item.correct ? 'Pass' : 'Fail'}</td></tr>)}</tbody></table></div>
    </section>}
    {stats && <ActivityPanel stats={stats} busy={busy !== null} onDecision={show} onRemove={item => void perform(item)} />}
  </>;
}