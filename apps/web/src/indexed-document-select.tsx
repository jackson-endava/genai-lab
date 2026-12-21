import { useEffect, useState } from 'react';
import { messageOf } from './api';
import { indexedSources } from './retrieval-api';
import type { IndexedSource } from './retrieval-api';

export function IndexedDocumentSelect({ label, allLabel, value, onChange, disabled, fixture = false, revision = 0, required }: {
  label: string; allLabel: string; value: string; onChange: (value: string) => void; disabled?: boolean; fixture?: boolean; revision?: number; required?: boolean;
}) {
  const [documents, setDocuments] = useState<IndexedSource[]>([]);
  const [error, setError] = useState('');

  useEffect(() => {
    const abort = new AbortController();
    indexedSources(abort.signal).then(result => {
      if (!abort.signal.aborted) { setDocuments(result); setError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setError(messageOf(issue)); });
    return () => abort.abort();
  }, [revision]);

  const missing = value && !(fixture && value === 'fixture') && !documents.some(item => item.document_id === value);
  return <label>{label}
    <select value={value} onChange={event => onChange(event.target.value)} disabled={disabled} required={required}>
      <option value="">{allLabel}</option>
      {fixture && <option value="fixture">Bundled Bedrock study note</option>}
      {missing && <option value={value}>Previously selected document</option>}
      {documents.map(item => <option value={item.document_id} key={item.document_id}>
        {item.name} ({item.source === 'upload' ? 'Upload' : 'Inbox'})</option>)}
    </select>
    {error && <span className="quiet" role="alert">{error}</span>}
  </label>;
}