import { Activity, ArrowUp, BookOpen, CircleAlert, ClipboardList, Cpu, Database, FileCode, FileText, FlaskConical, FolderOpen, MessagesSquare, Network,
  RefreshCw, Search, Server, Settings2, ShieldCheck, Square, SquarePen } from 'lucide-react';
import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import type { FormEvent, MouseEvent } from 'react';
import { catalog, health, messageOf, savedRun, stream } from './api';
import type { Catalog, Health, Message, Model, Provider } from './api';
import { sourceUrl } from './documents-api';
import { GovernanceStudio, policyStages } from './governance';
import { actionLabels } from './policies-api';
import { retrievalSettings } from './retrieval-api';
import type { GroundedResult, RetrievalSettings } from './retrieval-api';
import { useOutputTokens, useTemperature } from './sampling';
import { emptyTrace, TracePane, TraceState, withSpan } from './trace';
import type { RunTrace } from './trace';

const CacheLab = lazy(() => import('./cache-lab').then(module => ({ default: module.CacheLab })));
const EvaluationStudio = lazy(() => import('./evaluations').then(module => ({ default: module.EvaluationStudio })));
const KnowledgeBase = lazy(() => import('./knowledge').then(module => ({ default: module.KnowledgeBase })));
const Models = lazy(() => import('./models').then(module => ({ default: module.Models })));
const Operations = lazy(() => import('./operations').then(module => ({ default: module.Operations })));
const PromptLab = lazy(() => import('./prompt-lab').then(module => ({ default: module.PromptLab })));
const RetrievalLab = lazy(() => import('./retrieval').then(module => ({ default: module.RetrievalLab })));
const TrainingLab = lazy(() => import('./training-lab').then(module => ({ default: module.TrainingLab })));

const CHAT = '/chat';
const MODELS = '/models';
const INFRA = '/operations/infrastructure';
const OPERATIONS = '/operations';
const KNOWLEDGE = '/knowledge-base';
const RETRIEVAL = '/retrieval-lab';
const PROMPTS = '/prompt-lab';
const EVALUATIONS = '/evaluations';
const CACHE = '/cache-lab';
const TRAINING = '/model-lab';
const GOVERNANCE = '/governance';
const guides = { [CHAT]: 'chat-and-traces', [MODELS]: 'model-and-training', [KNOWLEDGE]: 'knowledge-base',
  [RETRIEVAL]: 'retrieval-lab', [PROMPTS]: 'prompt-lab', [EVALUATIONS]: 'evaluations', [CACHE]: 'cache-lab',
  [TRAINING]: 'model-and-training', [GOVERNANCE]: 'governance', [OPERATIONS]: 'operations', [INFRA]: 'infrastructure' };
const serviceLabels: Record<string, string> = {
  api: 'FastAPI', postgres: 'PostgreSQL', qdrant: 'Qdrant', redis: 'Redis', model: 'Model provider',
  embeddings: 'Local embeddings', reranker: 'Local reranker', prompts: 'Prompt registry', evaluations: 'Evaluation registry', policies: 'Policy registry',
};

function currentPath(): keyof typeof guides {
  const path = window.location.pathname;
  return Object.hasOwn(guides, path) ? path as keyof typeof guides : CHAT;
}
function providerLabel(provider: Catalog['provider']) { return provider === 'local' ? 'Ollama' : 'Model API'; }

type Turn = { id: number; prompt: string; answer: string; model: string;
  status: 'streaming' | 'complete' | 'failed' | 'cancelled'; grounded?: GroundedResult; error?: string };

function conversation(turns: Turn[], prompt: string): Message[] {
  const messages: Message[] = [{ role: 'user', content: prompt }];
  let length = prompt.length;
  for (const turn of [...turns].reverse()) {
    if (turn.status !== 'complete' || turn.grounded) continue;
    if (messages.length >= 23 || turn.answer.length > 4000 || length + turn.prompt.length + turn.answer.length > 16000) break;
    messages.unshift({ role: 'user', content: turn.prompt }, { role: 'assistant', content: turn.answer });
    length += turn.prompt.length + turn.answer.length;
  }
  return messages;
}

function Status({ ready, pending = false }: { ready: boolean; pending?: boolean }) {
  return <span className={`service-status ${pending ? 'pending' : ready ? 'ready' : 'unready'}`}>
    <span aria-hidden="true" />{pending ? 'Checking' : ready ? 'Ready' : 'Not ready'}</span>;
}

function Alert({ message }: { message: string }) {
  return <p className="alert" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

function Infrastructure({ state, loading, error, onRefresh }: {
  state: Health | null; loading: boolean; error: string; onRefresh: () => void;
}) {
  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Operations</p><h1>Infrastructure</h1></div>
      <button className="button" type="button" onClick={onRefresh} disabled={loading}><RefreshCw size={16} /> Refresh status</button>
    </header>
    {error && <Alert message={error} />}
    <section className="surface" aria-label="Service readiness">
      <div className="panel-heading"><h2><Activity size={17} /> Service readiness</h2>
        <div role="status">{loading || !error ? <Status ready={state?.ready ?? false} pending={loading || !state} /> :
          <span className="service-status unready"><span aria-hidden="true" />Status unavailable</span>}</div></div>
      {!error && state && <ul className="service-list">
        {state.checks.map(check => <li key={check.name}>
          <div className="service-identity"><span className="service-icon">
            {check.name === 'model' ? <Cpu size={18} /> : check.name === 'api' ? <Server size={18} /> : <Database size={18} />}
          </span><div><strong>{serviceLabels[check.name] ?? check.name}</strong><p>{check.detail}</p></div></div>
          <Status ready={check.ready} />
        </li>)}
      </ul>}
    </section>
  </>;
}

function Chat({ model, provider, modelError, retrieval, onRefresh, onGovernance }: {
  model: Model | undefined; provider?: Provider; modelError: string; retrieval: RetrievalSettings | null; onRefresh: () => void;
  onGovernance: (event: MouseEvent<HTMLAnchorElement>) => void;
}) {
  const [draft, setDraft] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const temperature = useTemperature(model);
  const [showSampling, setShowSampling] = useState(false);
  const [useDocuments, setUseDocuments] = useState(false);
  const outputTokens = useOutputTokens(model, { grounded: useDocuments });
  const [useSystemPrompt, setUseSystemPrompt] = useState(true);
  const [useDocumentPrompt, setUseDocumentPrompt] = useState(true);
  const [useGovernance, setUseGovernance] = useState(true);
  const [reuseCache, setReuseCache] = useState(true);
  const [rerank, setRerank] = useState(true);
  const [sending, setSending] = useState(false);
  const [trace, setTrace] = useState<RunTrace>(emptyTrace);
  const [traceError, setTraceError] = useState('');
  const [traceLoading, setTraceLoading] = useState(false);
  const nextTurn = useRef(0);
  const controller = useRef<AbortController | null>(null);
  const traceReader = useRef<AbortController | null>(null);
  const transcript = useRef<HTMLDivElement>(null);
  const trainedModel = Boolean(model?.artifact_id);
  const documentsAvailable = Boolean(retrieval?.enabled && provider === 'local');
  const withDocuments = useDocuments;
  const cacheAvailable = provider === 'local' && Boolean(model) && temperature.minimum === 0;
  const caching = cacheAvailable && reuseCache;
  const requestReady = !withDocuments || (documentsAvailable && useSystemPrompt);
  const samplingIssue = !outputTokens.valid ? `Max tokens must be between ${outputTokens.minimum} and ${outputTokens.maximum}.`
    : !caching && !temperature.valid ? `Temperature must be between ${temperature.minimum} and ${temperature.maximum}.` : '';

  useEffect(() => () => { controller.current?.abort(); traceReader.current?.abort(); }, []);
  useEffect(() => {
    const linked = currentPath() === CHAT ? new URLSearchParams(window.location.search).get('run') : null;
    if (linked) void openTrace(linked);
  }, []);
  useEffect(() => {
    if (turns.length && transcript.current) transcript.current.scrollTop = transcript.current.scrollHeight;
  }, [turns]);

  function closeTraceReader() {
    traceReader.current?.abort();
    traceReader.current = null;
    setTraceLoading(false);
  }

  async function openTrace(id: string) {
    if (controller.current) return;
    traceReader.current?.abort();
    const abort = new AbortController();
    traceReader.current = abort;
    setTrace(current => current.run?.run_id === id ? current : emptyTrace);
    setTraceLoading(true);
    setTraceError('');
    try {
      const run = await savedRun(id, abort.signal);
      if (abort.signal.aborted) return;
      setTrace({ run, spans: [] });
      await stream(`/api/runs/${encodeURIComponent(id)}/events`, update => {
        if (abort.signal.aborted || traceReader.current !== abort) return;
        if (update.kind === 'span') setTrace(current => withSpan(current, update.value));
        if (update.kind === 'problem') throw new Error(update.value.message);
      }, { signal: abort.signal });
    } catch (issue) {
      if (!abort.signal.aborted) setTraceError(messageOf(issue));
    } finally {
      if (traceReader.current === abort) {
        traceReader.current = null;
        setTraceLoading(false);
      }
    }
  }

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const prompt = draft.trim();
    if (!prompt || controller.current || !model || !requestReady || samplingIssue) return;
    const abort = new AbortController();
    controller.current = abort;
    const id = ++nextTurn.current;
    let completed = false;
    let runId = '';
    let failure: string | undefined;
    closeTraceReader();
    setTrace(emptyTrace);
    setTraceError('');
    setDraft('');
    setSending(true);
    setTurns(current => [...current, { id, prompt, answer: '', model: model.label ?? model.name, status: 'streaming' }]);
    try {
      await stream('/api/chat', update => {
        if (abort.signal.aborted || controller.current !== abort) return;
        if (update.kind === 'delta') {
          setTurns(current => current.map(turn => turn.id === id ? { ...turn, answer: turn.answer + update.value.text } : turn));
        } else if (update.kind === 'grounded') {
          setTurns(current => current.map(turn => turn.id === id ? { ...turn, grounded: update.value } : turn));
        } else if (update.kind === 'run') {
          runId = update.value.run_id;
          setTrace({ run: update.value, spans: [] });
        } else if (update.kind === 'span') {
          setTrace(current => withSpan(current, update.value));
        } else if (update.kind === 'done') {
          if (update.value.run_id !== runId) return;
          completed = true;
          setTrace(current => current.run?.run_id === update.value.run_id ? { ...current, run: update.value } : current);
        } else if (update.kind === 'problem') {
          throw new Error(update.value.message);
        }
      }, { method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: abort.signal,
        body: JSON.stringify({ model: model.name, temperature: temperature.override, max_tokens: outputTokens.override, governance: useGovernance,
          ...(caching ? { cache: true, temperature: 0 } : {}),
          messages: withDocuments || trainedModel || caching ? [{ role: 'user', content: prompt }] : conversation(turns, prompt),
          prompts: { system: useSystemPrompt ? 'active' : null, document: withDocuments && useDocumentPrompt ? 'active' : null },
          ...(withDocuments ? { retrieval: { top_k: 1, rerank: rerank && Boolean(retrieval?.reranker_model) } } : {}),
        }) });
      if (!completed) throw new Error('The stream ended before the model finished.');
    } catch (issue) {
      if (!abort.signal.aborted) failure = messageOf(issue);
    } finally {
      const status = completed ? 'complete' : abort.signal.aborted ? 'cancelled' : 'failed';
      setTurns(current => current.map(turn => turn.id === id ? { ...turn, status, error: failure } : turn));
      controller.current = null;
      setSending(false);
      if (!completed && runId) void openTrace(runId);
      onRefresh();
    }
  }

  return <>
    <header className="page-heading">
      <div><p className="eyebrow">Workbench</p><h1>Chat &amp; Traces</h1></div>
      <button className="button" type="button" disabled={sending || !(turns.length || draft || trace.run || traceLoading || traceError)} onClick={() => {
        closeTraceReader(); setTrace(emptyTrace); setTraceError(''); setTurns([]); setDraft('');
      }}>
        <SquarePen size={16} /> New chat</button>
    </header>
    <div className="workspace">
      <section className="surface chat-panel" aria-label="Chat">
        <div className="panel-heading"><h2><MessagesSquare size={17} /> Conversation</h2>
          <div className="panel-actions">{model && <span className="quiet chat-model">{model.label ?? model.name}{trainedModel ? ' / Single turn' : ''}</span>}
            <button className={`icon-button ${showSampling ? 'selected' : ''}`} title="Sampling settings" aria-label="Sampling settings"
              aria-expanded={showSampling} onClick={() => setShowSampling(!showSampling)}><Settings2 size={17} /></button></div></div>
        {showSampling && <fieldset className="sampling" disabled={sending}>
          <legend className="sr-only">Sampling settings</legend>
          <label>Temperature<input type="number" min={temperature.minimum} max={temperature.maximum} step="any" value={caching ? 0 : temperature.value}
            disabled={caching} placeholder={temperature.placeholder} aria-invalid={!caching && !temperature.valid}
            title={caching ? 'Cache reuse uses temperature 0' : 'Clear to use the model default'}
            onChange={event => temperature.setValue(event.target.value)} /><small className="quiet">{temperature.minimum} to {temperature.maximum}</small></label>
          <label>Max tokens<input type="number" min={outputTokens.minimum} max={outputTokens.maximum} step="1" value={outputTokens.value}
            placeholder={outputTokens.placeholder} aria-invalid={!outputTokens.valid} title="Clear to use the model default"
            onChange={event => outputTokens.setValue(event.target.value)} /><small className="quiet">{outputTokens.minimum} to {outputTokens.maximum}</small></label>
        </fieldset>}
        {modelError && <Alert message={modelError} />}
        <div ref={transcript} className="transcript" aria-label="Conversation messages">
          {!turns.length && <div className="empty-chat"><div className="empty-mark"><MessagesSquare size={27} strokeWidth={1.6} /></div>
            <h3>No messages</h3><button className="example" type="button" onClick={() => setDraft('Explain local model inference in one sentence.')}
              disabled={!model}>Explain local model inference <SquarePen size={13} /></button></div>}
          {turns.map(turn => <div className="turn" key={turn.id}>
            <article className="user-message"><p className="message-name">You</p><p>{turn.prompt}</p></article>
            <article className="assistant-message">
              <p className="message-name">{turn.model}</p>
              {turn.status === 'complete' && Boolean(turn.grounded?.citations.length) && <ul className="citation-list" aria-label="Source citations">
                {turn.grounded?.citations.map(citation => <li key={citation.number}>
                  <a href={sourceUrl(citation.document_id, citation.version_id, citation)} target="_blank" rel="noopener noreferrer">
                    <FileText size={14} aria-hidden="true" /> <span>[{citation.number}] {citation.name}
                      {citation.page !== null && ` / p. ${citation.page}`}{citation.section && ` / ${citation.section}`}</span>
                  </a>
                </li>)}
              </ul>}
              {turn.answer && <p>{turn.answer}</p>}
              {turn.status === 'failed' ? <p className="trace-error" role="alert">{turn.error ?? 'Response incomplete'}</p> :
                turn.status !== 'complete' && <p className="quiet" role="status">{
                turn.status === 'streaming' ? turn.answer ? 'Streaming...' : 'Waiting for model...' :
                  'Stopped'}</p>}
            </article>
          </div>)}
        </div>
        <form className="composer" onSubmit={send}>
          {samplingIssue && <Alert message={samplingIssue} />}
          <div className="composer-options">
            <label className="document-filter" title={!documentsAvailable ? retrieval?.error ?? 'A local generator and indexed documents are required.' : undefined}>
              <input type="checkbox" checked={withDocuments} disabled={sending || (!documentsAvailable && !withDocuments)}
                onChange={event => setUseDocuments(event.target.checked)} /> Use documents</label>
            <label className="document-filter" title="Use the active System prompt from Prompt Lab">
              <input type="checkbox" checked={useSystemPrompt} disabled={sending} onChange={event => setUseSystemPrompt(event.target.checked)} /> Use system prompt</label>
            {withDocuments && <label className="document-filter" title="Use the active Document role prompt from Prompt Lab">
              <input type="checkbox" checked={useDocumentPrompt} disabled={sending} onChange={event => setUseDocumentPrompt(event.target.checked)} /> Use document prompt</label>}
            {withDocuments && retrieval?.reranker_model && <label className="document-filter">
              <input type="checkbox" checked={rerank} disabled={sending} onChange={event => setRerank(event.target.checked)} /> Rerank</label>}
            <label className="document-filter" title={cacheAvailable ? 'Reuse answers to independent questions at temperature 0' : 'Cache reuse requires a local model that supports temperature 0'}>
              <input type="checkbox" checked={caching} disabled={sending || !cacheAvailable} onChange={event => setReuseCache(event.target.checked)} /> Use cache</label>
            <label className="document-filter" title="Apply the active input and output policy to the next request">
              <input type="checkbox" checked={useGovernance} disabled={sending} onChange={event => setUseGovernance(event.target.checked)} /> Use governance</label>
          </div>
          {withDocuments && !useSystemPrompt && <p className="quiet" role="status">Document Chat requires the System prompt.</p>}
          {useGovernance && <div className="composer-options" role="group" aria-label="Governance decisions">
            {trace.run ? Object.entries(policyStages).map(([stage, label]) => {
              const span = trace.spans.filter(value => value.stage === stage).at(-1);
              const decision = span?.policy;
              return <span className="quiet" key={stage}>{label}: {decision ? `${actionLabels[decision.action]} / v${decision.policy.version}` :
                span ? <TraceState status={span.status} /> : sending || traceLoading ? 'Pending' : 'Not recorded'}</span>;
            }) : <span className="quiet">No policy trace selected</span>}
            <a className="button compact" href={trace.run ? `${GOVERNANCE}?run=${encodeURIComponent(trace.run.run_id)}` : GOVERNANCE}
              onClick={onGovernance}><ShieldCheck size={15} /> Governance Studio</a>
          </div>}
          <div className="composer-input">
            <label htmlFor="message" className="sr-only">Message</label>
            <textarea id="message" placeholder="Message the model" value={draft} maxLength={withDocuments ? 1200 : 4000} rows={2}
              onChange={event => setDraft(event.target.value)} />
            {sending ? <button className="send" type="button" aria-label="Stop response" title="Stop response"
              onClick={() => controller.current?.abort()}><Square size={16} /></button> :
              <button className="send" type="submit" aria-label="Send message" title="Send message"
                disabled={!draft.trim() || (withDocuments && draft.trim().length > 1200) || !model || !requestReady || Boolean(samplingIssue)}><ArrowUp size={19} /></button>}
          </div>
        </form>
      </section>
      <TracePane trace={trace} busy={sending} retrieving={sending && withDocuments} loading={traceLoading} error={traceError} onOpen={openTrace} />
    </div>
  </>;
}

export function App() {
  const [path, setPath] = useState<keyof typeof guides>(currentPath);
  const [state, setState] = useState<Health | null>(null);
  const [models, setModels] = useState<Catalog | null>(null);
  const [picked, setPicked] = useState('');
  const [retrieval, setRetrieval] = useState<RetrievalSettings | null>(null);
  const [errors, setErrors] = useState({ infrastructure: '', model: '', retrieval: '' });
  const [loading, setLoading] = useState(true);
  const [revision, setRevision] = useState(0);
  const providerModels = models?.models.filter(entry => !entry.artifact_id) ?? [];
  const defaultModel = providerModels.find(entry => entry.name === models?.default_model) ?? providerModels[0];
  const model = models?.models.find(entry => entry.name === picked) ?? defaultModel;
  const local = models?.provider === 'local';

  useEffect(() => {
    function pop() { setPath(currentPath()); }
    window.addEventListener('popstate', pop);
    return () => window.removeEventListener('popstate', pop);
  }, []);

  useEffect(() => {
    const abort = new AbortController();
    Promise.allSettled([health(abort.signal), catalog(abort.signal), retrievalSettings(abort.signal)]).then(([infrastructure, inventory, settings]) => {
      if (abort.signal.aborted) return;
      setState(infrastructure.status === 'fulfilled' ? infrastructure.value : null);
      setModels(inventory.status === 'fulfilled' ? inventory.value : null);
      setRetrieval(settings.status === 'fulfilled' ? settings.value : null);
      setErrors({ infrastructure: infrastructure.status === 'rejected' ? messageOf(infrastructure.reason) : '',
        model: inventory.status === 'rejected' ? messageOf(inventory.reason) : '',
        retrieval: settings.status === 'rejected' ? messageOf(settings.reason) : '' });
      setLoading(false);
    });
    return () => abort.abort();
  }, [revision]);

  function refresh() { setLoading(true); setRevision(current => current + 1); }
  function navigate(event: MouseEvent<HTMLAnchorElement>, destination: keyof typeof guides) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (path === destination) return;
    window.history.pushState(null, '', event.currentTarget.href);
    setPath(destination);
    refresh();
  }

  return <>
    <a className="button skip-link" href="#main-content">Skip to main content</a>
    <header className="masthead">
      <a className="brand" href={CHAT} onClick={event => navigate(event, CHAT)}><span className="brand-mark"><Network size={20} /></span>
        <strong>GenAI Lab</strong></a>
      <div className="mast-status">{models && <span className="provider-label">{providerLabel(models.provider)}</span>}
        <Status ready={state?.ready ?? false} pending={loading} />
        <a className="icon-button help-link" title="Workflow guide" aria-label="Workflow guide" target="_blank" rel="noopener noreferrer"
          href={`/api/guides/docs/workflows/${guides[path]}.md`}><BookOpen size={16} /></a></div>
    </header>
    <div className="layout">
      <aside className="sidebar">
        <p className="eyebrow sidebar-label">Workspace</p>
        <nav aria-label="Workspace">
          <a href={CHAT} aria-current={path === CHAT ? 'page' : undefined} onClick={event => navigate(event, CHAT)}><MessagesSquare size={17} /> Chat &amp; Traces</a>
          <a href={KNOWLEDGE} aria-current={path === KNOWLEDGE ? 'page' : undefined} onClick={event => navigate(event, KNOWLEDGE)}><FolderOpen size={17} /> Knowledge Base</a>
          <a href={RETRIEVAL} aria-current={path === RETRIEVAL ? 'page' : undefined} onClick={event => navigate(event, RETRIEVAL)}><Search size={17} /> Retrieval Lab</a>
          <a href={PROMPTS} aria-current={path === PROMPTS ? 'page' : undefined} onClick={event => navigate(event, PROMPTS)}><FileCode size={17} /> Prompt Lab</a>
          <a href={EVALUATIONS} aria-current={path === EVALUATIONS ? 'page' : undefined} onClick={event => navigate(event, EVALUATIONS)}><ClipboardList size={17} /> Evaluations</a>
          <a href={CACHE} aria-current={path === CACHE ? 'page' : undefined} onClick={event => navigate(event, CACHE)}><Database size={17} /> Cache Lab</a>
          <a href={TRAINING} aria-current={path === TRAINING ? 'page' : undefined} onClick={event => navigate(event, TRAINING)}><FlaskConical size={17} /> Model Lab</a>
          <a href={GOVERNANCE} aria-current={path === GOVERNANCE ? 'page' : undefined} onClick={event => navigate(event, GOVERNANCE)}><ShieldCheck size={17} /> Governance</a>
          <a href={MODELS} aria-current={path === MODELS ? 'page' : undefined} onClick={event => navigate(event, MODELS)}><Cpu size={17} /> Models</a>
          <a href={OPERATIONS} aria-current={path === OPERATIONS ? 'page' : undefined} onClick={event => navigate(event, OPERATIONS)}><Activity size={17} /> Operations</a>
          <a href={INFRA} aria-current={path === INFRA ? 'page' : undefined} onClick={event => navigate(event, INFRA)}><Server size={17} /> Infrastructure</a>
        </nav>
        <span className="phase">PHASE 10</span>
      </aside>
      <main className="main" id="main-content" tabIndex={-1}>
        <div hidden={path !== CHAT}><Chat model={model} provider={models?.provider} modelError={errors.model} retrieval={retrieval}
          onRefresh={refresh} onGovernance={event => navigate(event, GOVERNANCE)} /></div>
        <Suspense fallback={<p className="quiet" role="status">Loading workspace...</p>}>
          {path === MODELS && <Models chat={models} selected={model?.name ?? ''} modelError={errors.model} onSelect={setPicked} onRefresh={refresh} />}
          {path === KNOWLEDGE && <KnowledgeBase retrieval={retrieval} retrievalError={errors.retrieval} onRefresh={refresh} />}
          {path === RETRIEVAL && <RetrievalLab settings={retrieval} error={errors.retrieval} onRefresh={refresh} />}
          {path === PROMPTS && <PromptLab model={model?.name} local={local} retrieval={retrieval?.enabled === true} />}
          {path === EVALUATIONS && <EvaluationStudio models={local ? models.models : []} preferredModel={local ? model?.name : undefined} />}
          {path === CACHE && <CacheLab model={local ? model : undefined}
            documentsAvailable={local && retrieval?.enabled === true} reranker={Boolean(retrieval?.reranker_model)} />}
          {path === TRAINING && <TrainingLab onArtifactsChanged={refresh} />}
          {path === GOVERNANCE && <GovernanceStudio />}
          {path === OPERATIONS && <Operations onRefresh={refresh} />}
          {path === INFRA && <Infrastructure state={state} loading={loading} error={errors.infrastructure} onRefresh={refresh} />}
        </Suspense>
      </main>
    </div>
  </>;
}