import { ChevronDown, CircleAlert, Cpu, Database, FlaskConical, ListOrdered, Play, RefreshCw, Square } from 'lucide-react';
import { useEffect, useState } from 'react';
import { localCatalog, messageOf, updateLocalModel } from './api';
import type { Catalog, LocalCatalog, LocalModelGroup, ModelRole } from './api';
import { artifactName, artifactStatus, trainingArtifacts } from './training-api';
import type { Artifact } from './training-api';

type Change = { role: ModelRole; name: string; loaded: boolean };
type ChangeProps = { pending: Change | null; disabled: boolean; onChange: (change: Change) => void };

function ModelAction({ change, pending, disabled, onChange }: ChangeProps & { change: Change }) {
  const active = pending?.role === change.role && pending.name === change.name;
  const Icon = change.loaded ? Square : Play;
  const label = change.loaded ? 'Unload' : 'Load';
  return <button className="button compact model-action" type="button" disabled={disabled || pending !== null}
    aria-label={`${label} ${change.name}`} onClick={() => onChange(change)}>
    <Icon size={14} aria-hidden="true" />{active ? 'Working...' : label}</button>;
}

function ModelIssue({ message }: { message: string }) {
  return <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

function OllamaModels({ role, group, ...actions }: ChangeProps & { role: 'chat' | 'embedding'; group: LocalModelGroup }) {
  const Icon = role === 'chat' ? Cpu : Database;
  const title = role === 'chat' ? 'Chat models' : 'Embedding models';
  return <section className="surface model-role" aria-label={title}>
    <div className="panel-heading"><h2><Icon size={17} /> {title}</h2><span className="quiet">Ollama</span></div>
    {group.error ? <ModelIssue message={group.error} /> : group.models.length ? <ul className="service-list model-list">
      {group.models.map(model => <li key={model.name}>
        <div className="model-entry"><strong>{model.name}</strong><p className="quiet model-details">
          <span>{model.loaded === null ? 'Load state unknown' : model.loaded ? 'Loaded' : 'Not loaded'}</span>
          {model.placement && <span>{model.placement}</span>}{model.quantization && <span>{model.quantization}</span>}
          {group.configured_model === model.name && <span>{role === 'chat' ? 'Default' : 'Used for retrieval'}</span>}
        </p></div>
        <ModelAction change={{ role, name: model.name, loaded: model.loaded === true }} {...actions} />
      </li>)}
    </ul> : <p className="quiet padded">No installed {role === 'chat' ? 'chat' : 'embedding'} models.</p>}
    {role === 'embedding' && !group.configured_model && <p className="quiet padded">No embedding model configured for retrieval.</p>}
    {group.configured_model && !group.error && !group.models.some(model => model.name === group.configured_model) &&
      <ModelIssue message={`Configured model ${group.configured_model} is unavailable for this role.`} />}
  </section>;
}

export function Models({ chat, selected, modelError, onSelect, onRefresh }: {
  chat: Catalog | null; selected: string; modelError: string; onSelect: (name: string) => void; onRefresh: () => void;
}) {
  const [inventory, setInventory] = useState<LocalCatalog | null>(null);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [pending, setPending] = useState<Change | null>(null);
  const [inventoryError, setInventoryError] = useState('');
  const [notice, setNotice] = useState('');
  const [actionError, setActionError] = useState('');
  const [artifacts, setArtifacts] = useState<Artifact[]>();
  const [artifactError, setArtifactError] = useState('');

  useEffect(() => {
    const abort = new AbortController();
    localCatalog(abort.signal).then(result => {
      if (!abort.signal.aborted) { setInventory(result); setInventoryError(''); }
    }).catch(issue => {
      if (!abort.signal.aborted) setInventoryError(messageOf(issue));
    }).finally(() => { if (!abort.signal.aborted) setLoading(false); });
    return () => abort.abort();
  }, [revision]);

  useEffect(() => {
    const abort = new AbortController();
    trainingArtifacts(abort.signal).then(result => {
      if (!abort.signal.aborted) { setArtifacts(result); setArtifactError(''); }
    }).catch(issue => { if (!abort.signal.aborted) setArtifactError(messageOf(issue)); });
    return () => abort.abort();
  }, [revision]);

  function refresh() { setLoading(true); setRevision(current => current + 1); onRefresh(); }

  async function change(next: Change) {
    if (pending || loading) return;
    setPending(next); setActionError(''); setNotice('');
    try {
      await updateLocalModel(next.role, next.name, next.loaded ? 'unload' : 'load');
      setNotice(!next.loaded && next.role === 'reranker' ? `Selected and loaded ${next.name} for live retrieval.`
        : `${next.loaded ? 'Unloaded' : 'Loaded'} ${next.name}.`);
    } catch (issue) { setActionError(messageOf(issue)); }
    finally { setPending(null); refresh(); }
  }

  const actions = { pending, disabled: loading || Boolean(inventoryError), onChange: change };
  const reranker = inventory?.reranker;
  const rerankers = inventory?.rerankers ?? [];
  const trained = artifacts?.filter(item => item.approved_at) ?? [];
  const baseModels = chat?.models.filter(model => !model.artifact_id) ?? [];
  const trainedModels = chat?.models.filter(model => model.artifact_id) ?? [];
  const baseSelected = baseModels.some(model => model.name === selected) ? selected : '';
  const trainedSelected = trainedModels.some(model => model.name === selected) ? selected : '';
  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Models</h1></div>
      <div className="evaluation-actions"><a className="button compact" href="/model-lab"><FlaskConical size={15} /> Model Lab</a>
        <button className="button" onClick={refresh} disabled={loading || pending !== null}><RefreshCw size={16} /> Refresh</button></div>
    </header>
    <div className="models-content">
      <section className="surface" aria-label="Ollama or API Chat model">
        <div className="model-bar">
          <span className="model-icon"><Cpu size={18} /></span>
          <div className="model-selection">
            <label htmlFor="active-chat-model">{chat?.provider === 'api' ? 'Model API' : 'Ollama'} <span>/ Chat model</span></label>
            <div className="select-wrap">
              <select id="active-chat-model" value={baseSelected} disabled={!baseModels.length} onChange={event => onSelect(event.target.value)}>
                <option value="" disabled>{baseModels.length ? 'Select an installed model' : modelError ? 'No model available' : 'Checking availability...'}</option>
                {baseModels.map(model => <option key={model.name} value={model.name}>{model.label ?? model.name}</option>)}
              </select><ChevronDown size={14} aria-hidden="true" />
            </div>
          </div>
        </div>
        {modelError && <ModelIssue message={modelError} />}
      </section>
      {notice && <p className="quiet model-notice" role="status">{notice}</p>}
      {(actionError || inventoryError) && <ModelIssue message={actionError || inventoryError} />}
      <section className="surface model-role" aria-label="Approved trained models">
        <div className="panel-heading"><h2><FlaskConical size={17} /> Approved trained models</h2></div>
        <div className="model-bar">
          <div className="model-selection">
            <label htmlFor="trained-chat-model">Trained model <span>/ Chat model</span></label>
            <div className="select-wrap">
              <select id="trained-chat-model" value={trainedSelected} disabled={!trainedModels.length} onChange={event => onSelect(event.target.value)}>
                <option value="" disabled>{chat?.provider === 'api' ? 'Local provider required' : trainedModels.length ? 'Select a trained model or LoRA adapter' : 'No approved Chat models'}</option>
                {trainedModels.map(model => <option key={model.name} value={model.name}>{model.label ?? model.name}</option>)}
              </select><ChevronDown size={14} aria-hidden="true" />
            </div>
          </div>
        </div>
        {artifactError ? <ModelIssue message={artifactError} /> : trained.length ? <ul className="service-list model-list">
          {trained.map(item => <li key={item.artifact_id}>
            <div className="model-entry"><a className="span-link" href={`/model-lab?artifact=${encodeURIComponent(item.artifact_id)}`}>
              {artifactName(item)}</a><p className="quiet model-details"><span>{artifactStatus(item)}</span><span>{item.recipe.base_model}</span>
              <span>{item.dataset.name} v{item.dataset.version}</span><span>{item.chat_compatible ? 'Text generator / CPU' : 'Classification only'}</span></p></div>
          </li>)}
        </ul> : <p className="quiet padded">{artifacts ? 'No approved trained versions.' : 'Checking trained models...'}</p>}
      </section>
      {!inventory && loading && <p className="quiet padded" role="status">Checking local models...</p>}
      {inventory && <>
        <OllamaModels role="chat" group={inventory.chat} {...actions} />
        <OllamaModels role="embedding" group={inventory.embedding} {...actions} />
      </>}
      {reranker && <section className="surface model-role" aria-label="Reranker models">
        <div className="panel-heading"><h2><ListOrdered size={17} /> Reranker models</h2>
          <span className="quiet">Ollama</span></div>
        {rerankers.length > 0 && <div className="model-bar">
          <div className="model-selection">
            <label htmlFor="active-reranker">Active reranker</label>
            <div className="select-wrap">
              <select id="active-reranker" value={rerankers.some(entry => entry.enabled) ? reranker.name : ''}
                disabled={actions.disabled || pending !== null || !rerankers.some(entry => entry.available)}
                onChange={event => void change({ role: 'reranker', name: event.target.value, loaded: false })}>
                <option value="" disabled>Select an installed reranker</option>
                {rerankers.map(entry => <option key={entry.name} value={entry.name} disabled={!entry.available}>{entry.name}</option>)}
              </select><ChevronDown size={14} aria-hidden="true" />
            </div>
          </div>
        </div>}
        {rerankers.length ? <ul className="service-list model-list">{rerankers.map(entry => <li key={entry.name}>
          <div className="model-entry"><strong>{entry.name}</strong><p className="quiet model-details">
            <span>{entry.loaded ? 'Loaded' : entry.available ? 'Not loaded' : 'Unavailable'}</span>
            <span>{entry.backend === 'ollama' ? 'Ollama' : 'llama.cpp'}</span>
            {entry.placement && <span>{entry.placement}</span>}{entry.quantization && <span>{entry.quantization}</span>}
            {entry.enabled && <span>Selected for live retrieval</span>}
            {entry.revision && <span title={entry.revision}>Revision {entry.revision.split(':').at(-1)?.slice(0, 8)}</span>}
          </p>{entry.error && <p className="quiet">{entry.error}</p>}</div>
          <ModelAction {...actions} disabled={actions.disabled || (!entry.available && !entry.loaded)}
            change={{ role: 'reranker', name: entry.name, loaded: entry.loaded }} />
        </li>)}</ul> : <p className="quiet padded">No installed Ollama rerankers.</p>}
        {reranker.error && !rerankers.some(entry => entry.name === reranker.name) && <ModelIssue message={reranker.error} />}
      </section>}
    </div>
  </>;
}