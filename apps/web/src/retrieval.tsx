import { ChevronLeft, ChevronRight, CircleAlert, Database, FileText, Layers, ListOrdered, RefreshCw, Search } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import type { FormEvent } from 'react';
import { messageOf } from './api';
import { sources, sourceUrl } from './documents-api';
import type { Source } from './documents-api';
import { chunkModes, chunks, compare, indexes, search, searchDefaults } from './retrieval-api';
import type { ChunkMode, ChunkPreview, IndexInfo, Passage, RetrievalSettings, SearchOptions, SearchResult } from './retrieval-api';
import { duration } from './trace';

type LayoutOptions = Pick<SearchOptions, 'mode' | 'rerank' | 'expand_parents'>;
const orders = { final_rank: 'Final rank', dense_rank: 'Dense rank', sparse_rank: 'BM25 rank', fusion_rank: 'RRF rank' };
const stageLabels: Record<string, string> = { embed_query: 'Query embedding', dense: 'Dense search', bm25: 'BM25',
  rrf: 'RRF', rerank: 'Rerank', expand_parents: 'Parent expansion' };
const pageSize = 40;

function Alert({ message }: { message: string }) {
  return <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

function Configuration({ label, value, canRerank, onChange }: {
  label: string; value: LayoutOptions; canRerank: boolean; onChange: (value: LayoutOptions) => void;
}) {
  return <fieldset className="retrieval-config">
    <legend>{label}</legend>
    <label>Chunk layout<select value={value.mode} onChange={event => onChange({ ...value, mode: event.target.value as ChunkMode })}>
      {Object.entries(chunkModes).map(([mode, name]) => <option value={mode} key={mode}>{name}</option>)}
    </select></label>
    <label className="document-filter" title={!canRerank ? 'No local reranker configured' : undefined}>
      <input type="checkbox" checked={canRerank && value.rerank} disabled={!canRerank}
        onChange={event => onChange({ ...value, rerank: event.target.checked })} /> Rerank</label>
    <label className="document-filter"><input type="checkbox" checked={value.mode === 'hierarchical' && value.expand_parents}
      disabled={value.mode !== 'hierarchical'} onChange={event => onChange({ ...value, expand_parents: event.target.checked })} /> Expand parents</label>
  </fieldset>;
}

function locationOf(passage: Passage) {
  return [passage.page !== null ? `Page ${passage.page}` : '', passage.section ?? ''].filter(Boolean).join(' / ');
}

function PassageDetails({ passage }: { passage: Passage }) {
  return <>
    <dl className="trace-fields retrieval-passage-meta">
      {locationOf(passage) && <><dt>Location</dt><dd>{locationOf(passage)}</dd></>}
      <dt>Offsets</dt><dd>{passage.start_offset} to {passage.end_offset}</dd>
      <dt>Est. tokens</dt><dd>{passage.token_estimate}</dd>
      <dt>Chunk ID</dt><dd>{passage.chunk_id}</dd>
      {passage.parent_id && <><dt>Parent ID</dt><dd>{passage.parent_id}</dd></>}
    </dl>
    <pre className="document-text" tabIndex={0}>{passage.text}</pre>
  </>;
}

function rankScore(rank: number | null, score: number | null, digits = 3) {
  return rank === null || score === null ? '-' : `${rank} / ${score.toFixed(digits)}`;
}

function Results({ title, result, onIndex }: { title: string; result: SearchResult; onIndex: (id: string) => void }) {
  const [picked, setPicked] = useState('');
  const [order, setOrder] = useState<keyof typeof orders>('final_rank');
  const sorted = [...result.candidates].sort((first, second) =>
    (first[order] ?? Number.MAX_SAFE_INTEGER) - (second[order] ?? Number.MAX_SAFE_INTEGER) || first.fusion_rank - second.fusion_rank);
  const selected = result.candidates.find(item => item.chunk_id === picked) ?? sorted[0];
  return <section className="surface retrieval-result" aria-label={`${title} results`}>
    <div className="panel-heading"><h2><ListOrdered size={17} /> {title}</h2>
      <span className="quiet">{chunkModes[result.config.mode]} / {result.reranker_model ? 'Reranked' : 'RRF'}</span></div>
    {!selected ? <p className="padded quiet">No active indexed chunks match these filters.</p> : <div className="retrieval-body">
      <label className="retrieval-order">Order by <select value={order} onChange={event => setOrder(event.target.value as keyof typeof orders)}>
        {Object.entries(orders).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
      </select></label>
      <div className="retrieval-table" tabIndex={0} role="region" aria-label={`${title} candidate ranks`}>
        <table><caption className="sr-only">Candidate ranks and scores</caption>
          <thead><tr><th scope="col">Candidate</th><th scope="col">Dense rank</th><th scope="col">BM25 rank</th>
            <th scope="col">RRF rank</th><th scope="col">Rerank score</th><th scope="col">Final rank</th></tr></thead>
          <tbody>{sorted.map(item => <tr key={item.chunk_id} data-picked={selected.chunk_id === item.chunk_id}>
            <th scope="row"><button className="span-link" type="button" aria-pressed={selected.chunk_id === item.chunk_id}
              onClick={() => setPicked(item.chunk_id)}>
              {item.name}<small>{locationOf(item) || item.chunk_id.slice(0, 8)}</small></button></th>
            <td>{rankScore(item.dense_rank, item.dense_score)}</td><td>{rankScore(item.sparse_rank, item.sparse_score)}</td>
            <td>{rankScore(item.fusion_rank, item.fusion_score, 4)}</td>
            <td>{item.rerank_score?.toFixed(3) ?? '-'}</td><td>{item.final_rank ?? '-'}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="span-heading retrieval-selection"><h3>{selected.final_rank ? `Selected evidence #${selected.final_rank}` : 'Candidate'}</h3>
        <div className="document-actions">
          <button className="icon-button" type="button" title="Inspect index" aria-label="Inspect index"
            onClick={() => onIndex(selected.index_id)}><Layers size={15} /></button>
          <a className="icon-button" title="Open source version" aria-label="Open source version" target="_blank" rel="noopener noreferrer"
            href={sourceUrl(selected.document_id, selected.version_id, selected)}><FileText size={15} /></a>
        </div></div>
      <PassageDetails passage={selected} />
      {selected.parent && <details className="retrieval-details">
        <summary>Expanded parent</summary><PassageDetails passage={selected.parent} />
      </details>}
      <details className="retrieval-details"><summary>Run metadata</summary>
        <dl className="trace-fields">
          <dt>Configuration</dt><dd>{result.config_version}</dd>
          <dt>Embedding</dt><dd>{result.embedding.name} / {result.dimension} dimensions</dd>
          <dt>Embedding digest</dt><dd>{result.embedding.digest}</dd>
          <dt>Index IDs</dt><dd>{result.index_ids.join(', ')}</dd>
          {result.reranker_model && <><dt>Reranker</dt><dd>{result.reranker_model}</dd>
            <dt>Revision</dt><dd>{result.reranker_revision ?? 'Not scored'}</dd></>}
          {Object.entries(result.timings_ms).map(([stage, time]) => <div className="document-metadata-pair" key={stage}>
            <dt>{stageLabels[stage] ?? stage}</dt><dd>{duration(time)}</dd>
          </div>)}
        </dl></details>
    </div>}
  </section>;
}

function IndexInspector({ catalog, selected, onSelect }: {
  catalog: IndexInfo[]; selected: string; onSelect: (id: string) => void;
}) {
  const [page, setPage] = useState<{ index: string; offset: number } | null>(null);
  const [preview, setPreview] = useState<ChunkPreview | null>(null);
  const [error, setError] = useState('');
  const offset = page?.index === selected ? page.offset : 0;
  useEffect(() => {
    if (!selected) return;
    const abort = new AbortController();
    setError('');
    setPreview(null);
    chunks(selected, offset, abort.signal).then(result => {
      if (!abort.signal.aborted) setPreview(result);
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [selected, offset, catalog]);

  return <section className="surface retrieval-inspector" id="index-inspector" aria-label="Chunk inspector">
    <div className="panel-heading"><h2><Layers size={17} /> Chunk inspector</h2></div>
    {!catalog.length && !selected ? <p className="padded quiet">No active indexes.</p> : <div className="retrieval-body">
      <label className="retrieval-index-select">Index<select value={selected} onChange={event => onSelect(event.target.value)}>
        {!catalog.some(index => index.index_id === selected) && <option value={selected}>{selected}</option>}
        {catalog.map(index => <option value={index.index_id} key={index.index_id}>{index.name} / {chunkModes[index.mode]}</option>)}
      </select></label>
      {error ? <Alert message={error} /> : !preview || preview.index.index_id !== selected ? <p className="quiet" role="status">Loading chunks...</p> : <>
        <dl className="trace-fields retrieval-passage-meta">
          <dt>Version ID</dt><dd>{preview.index.version_id}</dd><dt>Index ID</dt><dd>{preview.index.index_id}</dd>
          <dt>Chunker</dt><dd>{preview.index.chunker_version}</dd>
          <dt>Embedding</dt><dd>{preview.index.embedding_model} / {preview.index.dimension} dimensions</dd>
          <dt>Embedding digest</dt><dd>{preview.index.embedding_digest}</dd>
          <dt>Passages</dt><dd>{preview.index.chunk_count} indexed / {preview.index.parent_count} parents</dd>
        </dl>
        <div className="retrieval-page"><span role="status">{preview.chunks.length ?
          `${offset + 1}-${offset + preview.chunks.length} of ${preview.total}` : preview.total ? 'No chunks on this page' : 'No chunks'}</span>
          <div className="document-actions">
            <button type="button" className="icon-button" title="Previous page" aria-label="Previous page" disabled={!offset}
              onClick={() => setPage({ index: selected, offset: Math.max(0, offset - pageSize) })}><ChevronLeft size={16} /></button>
            <button type="button" className="icon-button" title="Next page" aria-label="Next page" disabled={offset + preview.chunks.length >= preview.total}
              onClick={() => setPage({ index: selected, offset: offset + pageSize })}><ChevronRight size={16} /></button>
          </div></div>
        {preview.chunks.map(passage => <details className={`retrieval-details ${passage.parent_id ? 'retrieval-child' : ''}`} key={passage.chunk_id}>
          <summary>{preview.index.mode === 'hierarchical' ? passage.parent_id ? 'Child' : 'Parent' : 'Chunk'} / {passage.start_offset}-{passage.end_offset}
            {locationOf(passage) && ` / ${locationOf(passage)}`}</summary><PassageDetails passage={passage} />
        </details>)}
      </>}
    </div>}
  </section>;
}

export function RetrievalLab({ settings, error, onRefresh }: {
  settings: RetrievalSettings | null; error: string; onRefresh: () => void;
}) {
  const [query, setQuery] = useState('');
  const [first, setFirst] = useState<LayoutOptions | null>(null);
  const [second, setSecond] = useState<LayoutOptions | null>(null);
  const [comparing, setComparing] = useState(false);
  const [filter, setFilter] = useState({ document_id: '', source: '', top_k: searchDefaults.top_k, candidate_k: searchDefaults.candidate_k });
  const [inventory, setInventory] = useState<{ documents: Source[]; indexes: IndexInfo[] } | null>(null);
  const [revision, setRevision] = useState(0);
  const [inventoryError, setInventoryError] = useState('');
  const [searchError, setSearchError] = useState('');
  const [index, setIndex] = useState(() => new URLSearchParams(window.location.search).get('index') ?? '');
  const [results, setResults] = useState<{ query: string; left: SearchResult; right?: SearchResult } | null>(null);
  const [busy, setBusy] = useState(false);
  const pending = useRef<AbortController | null>(null);
  const enabled = settings?.enabled === true;
  const canRerank = Boolean(settings?.reranker_model);
  const defaults = { ...searchDefaults, mode: settings?.chunk_mode ?? searchDefaults.mode };
  const firstLayout = first ?? defaults;
  const secondLayout = second ?? { ...defaults, rerank: true };
  const documents = inventory?.documents.filter(doc => !filter.source || doc.source === filter.source) ?? [];

  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => {
    if (!enabled) return;
    const abort = new AbortController();
    setInventoryError('');
    Promise.all([sources(false, abort.signal), indexes(abort.signal)]).then(([documents, active]) => {
      if (!abort.signal.aborted) setInventory({ documents, indexes: active });
    }).catch(issue => { if (!abort.signal.aborted) setInventoryError(messageOf(issue)); });
    return () => abort.abort();
  }, [enabled, revision]);

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = query.trim();
    if (!enabled || !text || pending.current) return;
    const abort = new AbortController();
    pending.current = abort;
    setBusy(true);
    setSearchError('');
    setResults(null);
    function options(layout: LayoutOptions): SearchOptions {
      return { ...filter, ...layout, document_id: filter.document_id || null,
        source: filter.source === 'upload' || filter.source === 'folder' ? filter.source : null,
        rerank: canRerank && layout.rerank, expand_parents: layout.mode === 'hierarchical' && layout.expand_parents };
    }
    try {
      const result = comparing ? await compare(text, options(firstLayout), options(secondLayout), abort.signal)
        : { left: await search(text, options(firstLayout), abort.signal) };
      if (!abort.signal.aborted) setResults({ query: text, ...result });
    } catch (issue) { if (!abort.signal.aborted) setSearchError(messageOf(issue)); }
    finally { pending.current = null; if (!abort.signal.aborted) setBusy(false); }
  }

  function inspect(indexId: string) {
    setIndex(indexId);
    document.getElementById('index-inspector')?.scrollIntoView({ block: 'start' });
  }

  return <>
    <header className="page-heading"><div><p className="eyebrow">Workbench</p><h1>Retrieval Lab</h1></div>
      <div className="document-actions retrieval-header-actions">
        <div className="embedding-header"><Database size={16} aria-hidden="true" />
          <dl className="embedding-model"><dt>Embedding model</dt>
            <dd>{settings?.embedding_model ?? (error ? 'Unavailable' : settings ? 'Not configured' : 'Checking...')}</dd></dl></div>
        <button className="icon-button" type="button" title="Refresh index catalog" aria-label="Refresh index catalog" onClick={() => {
          setIndex(''); setRevision(value => value + 1); onRefresh();
        }}><RefreshCw size={17} /></button>
      </div></header>
    {(error || settings?.error || inventoryError || searchError) && <Alert message={error || settings?.error || inventoryError || searchError} />}
    {!settings && !error && <p className="quiet" role="status">Checking retrieval configuration...</p>}
    {enabled && <>
      <form className="retrieval-form" onSubmit={run}>
        <fieldset className="retrieval-inputs" disabled={busy}>
          <legend className="sr-only">Search query and filters</legend>
          <label className="retrieval-query">Query<input value={query} maxLength={1200} required placeholder="How do Amazon Bedrock Knowledge Bases use a vector store?"
            onChange={event => setQuery(event.target.value)} /></label>
          <label>Source<select value={filter.source} onChange={event => setFilter({ ...filter, source: event.target.value, document_id: '' })}>
            <option value="">All sources</option><option value="upload">Upload</option><option value="folder">Inbox</option>
          </select></label>
          <label>Document<select value={filter.document_id} onChange={event => setFilter({ ...filter, document_id: event.target.value })}>
            <option value="">All documents</option>{documents.map(doc => <option key={doc.document_id} value={doc.document_id}>{doc.name}</option>)}
          </select></label>
          <label>Results (top K)<input type="number" min="1" max="8" required value={filter.top_k || ''}
            onChange={event => setFilter({ ...filter, top_k: event.target.valueAsNumber })} /></label>
          <label>Candidate pool<input type="number" min={filter.top_k || 1} max="24" required value={filter.candidate_k || ''}
            onChange={event => setFilter({ ...filter, candidate_k: event.target.valueAsNumber })} /></label>
        </fieldset>
        <fieldset className="retrieval-layouts" disabled={busy}>
          <legend className="sr-only">Ranking configurations</legend>
          <Configuration label={comparing ? 'Configuration A' : 'Configuration'} value={firstLayout} canRerank={canRerank} onChange={setFirst} />
          {comparing && <Configuration label="Configuration B" value={secondLayout} canRerank={canRerank} onChange={setSecond} />}
        </fieldset>
        <div className="document-actions">
          <label className="document-filter"><input type="checkbox" checked={comparing} disabled={busy}
            onChange={event => setComparing(event.target.checked)} /> Compare</label>
          <button type="submit" className="button document-primary" disabled={busy || !query.trim()}><Search size={16} />
            {busy ? 'Searching...' : comparing ? 'Compare results' : 'Search'}</button>
        </div>
      </form>
      {results && <section className="retrieval-results" aria-label="Retrieval results">
        <h2>{results.query}</h2><div className={results.right ? 'retrieval-comparison' : undefined}>
          <Results title={results.right ? 'Configuration A' : 'Results'} result={results.left} onIndex={inspect} />
          {results.right && <Results title="Configuration B" result={results.right} onIndex={inspect} />}
        </div>
      </section>}
      {inventory && <IndexInspector catalog={inventory.indexes} selected={index || inventory.indexes[0]?.index_id || ''} onSelect={setIndex} />}
    </>}
  </>;
}