import { ChevronLeft, ChevronRight, CircleAlert, Database, Layers, RefreshCw, Trash2 } from 'lucide-react';
import { useEffect, useState } from 'react';
import { messageOf } from './api';
import { chunkModes, embeddingInventory, indexUrl } from './retrieval-api';
import type { ChunkMode, EmbeddingInventory, RetrievalSettings } from './retrieval-api';

export function KnowledgeStorage({ settings, settingsError, revision, locked, onRefresh, onRechunk, onFlush }: {
  settings: RetrievalSettings | null; settingsError: string; revision: number; locked: boolean;
  onRefresh: () => void; onRechunk: (mode: ChunkMode) => void; onFlush: () => void;
}) {
  const [navigation, setNavigation] = useState<{ revision: number; offsets: number[] }>({ revision, offsets: [0] });
  const [inventory, setInventory] = useState<EmbeddingInventory | null>(null);
  const [error, setError] = useState('');
  const offsets = navigation.revision === revision ? navigation.offsets : [0];
  const offset = offsets.at(-1) ?? 0;
  const enabled = settings?.enabled === true;

  useEffect(() => {
    if (!enabled) return;
    const abort = new AbortController();
    setError('');
    setInventory(null);
    embeddingInventory(offset, abort.signal).then(result => {
      if (!abort.signal.aborted) setInventory(result);
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [enabled, offset, revision, settings?.embedding_model]);

  return <>
    <section className="surface knowledge-storage" aria-label="Embedding inventory">
      <div className="panel-heading"><h2><Database size={17} /> Embedding inventory</h2>
        <button className="icon-button" type="button" title="Refresh embedding inventory" aria-label="Refresh embedding inventory"
          onClick={onRefresh}><RefreshCw size={15} /></button></div>
      <div className="retrieval-body">
        <div className="knowledge-index-options">
          <label>Default chunking strategy
            <select value={settings?.chunk_mode ?? ''} disabled={!enabled || !settings?.chunk_mode || locked}
              onChange={event => onRechunk(event.target.value as ChunkMode)}>
              {!settings?.chunk_mode && <option value="">Unavailable</option>}
              {Object.entries(chunkModes).map(([mode, label]) => <option value={mode} key={mode}>{label}</option>)}
            </select>
          </label>
          <dl className="embedding-model"><dt>Embedding model</dt><dd>{settings?.embedding_model ?? 'Not configured'}</dd></dl>
        </div>
        {error || settingsError ? <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{error || settingsError}</p>
          : !settings ? <p className="quiet" role="status">Checking retrieval configuration...</p>
          : !enabled ? <p className="quiet">{settings.error ?? 'Embeddings are disabled.'}</p>
          : !inventory ? <p className="quiet" role="status">Counting vectors...</p>
          : !inventory.indexes.length && !offset ? <p className="quiet">No compatible active indexes.</p>
          : <>
            <div className="retrieval-table embedding-table" tabIndex={0} role="region" aria-label="Stored vector counts">
              <table><caption className="sr-only">Exact Qdrant counts for compatible active indexes</caption>
                <thead><tr><th>Source</th><th>Strategy</th><th>Dimensions</th><th>Stored / expected</th><th>Parents</th><th><span className="sr-only">Inspect</span></th></tr></thead>
                <tbody>{inventory.indexes.map(index => <tr key={index.index_id}>
                  <th scope="row">{index.name}</th>
                  <td>{chunkModes[index.mode]}{index.mode === settings.chunk_mode && <small>Default</small>}</td>
                  <td>{index.dimension}</td>
                  <td className={index.stored_vectors === index.chunk_count ? undefined : 'embedding-mismatch'}>
                    {index.stored_vectors.toLocaleString()} / {index.chunk_count.toLocaleString()}
                    {index.stored_vectors !== index.chunk_count && <small>Count mismatch</small>}</td>
                  <td>{index.parent_count.toLocaleString()}</td>
                  <td><a className="icon-button" title="Inspect chunks" aria-label={`Inspect ${index.name}, ${chunkModes[index.mode]}`}
                    href={indexUrl(index.index_id)} target="_blank" rel="noopener noreferrer"><Layers size={15} /></a></td>
                </tr>)}</tbody>
              </table>
            </div>
            {(offset > 0 || inventory.next_offset !== null) && <div className="retrieval-page">
              <span role="status">{inventory.indexes.length ? `${offset + 1}-${offset + inventory.indexes.length}` : 'No more indexes'}</span>
              <div className="document-actions">
                <button className="icon-button" type="button" title="Previous page" aria-label="Previous embedding page" disabled={!offset}
                  onClick={() => setNavigation({ revision, offsets: offsets.slice(0, -1) })}><ChevronLeft size={16} /></button>
                <button className="icon-button" type="button" title="Next page" aria-label="Next embedding page"
                  disabled={inventory.next_offset === null} onClick={() => {
                    if (inventory.next_offset !== null) setNavigation({ revision, offsets: [...offsets, inventory.next_offset] });
                  }}><ChevronRight size={16} /></button>
              </div></div>}
          </>}
      </div>
    </section>
    <section className="knowledge-flush" aria-labelledby="knowledge-flush-title">
      <div><h2 id="knowledge-flush-title">Flush Knowledge Base</h2>
        <p className="quiet">Permanently deletes all stored documents, versions, chunks, and embeddings. Chat runs and original inbox files are kept. Automatic inbox scans pause until the next manual scan.</p></div>
      <button className="button knowledge-danger" type="button" disabled={locked} onClick={onFlush}>
        <Trash2 size={16} /> Flush Knowledge Base</button>
    </section>
  </>;
}