import { Background, BackgroundVariant, Handle, MarkerType, Position, ReactFlow } from '@xyflow/react';
import type { Edge, Node, NodeProps } from '@xyflow/react';
import { Activity, FolderOpen, GitBranch, List, Search } from 'lucide-react';
import { useId, useLayoutEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { Run, Span, Stage } from './api';
import { CacheDecisionDetails } from './cache-details';
import { sourceUrl } from './documents-api';
import { actionLabels, detectorLabels } from './policies-api';
import type { PolicyStamp } from './policies-api';
import { promptNames } from './prompts-api';
import type { PromptUse } from './prompts-api';
import { chunkModes } from './retrieval-api';
import type { RetrievalEvidence } from './retrieval-api';
import '@xyflow/react/dist/style.css';

const plainStages: Stage[] = ['request', 'provider', 'prompt', 'generation'];
const groundedStages: Stage[] = ['request', 'provider', 'retrieval', 'prompt', 'generation', 'grounding'];
const labels: Record<Stage, string> = {
  request: 'Request', input_policy: 'Input policy', provider: 'Provider', cache: 'Cache', retrieval: 'Retrieval', prompt: 'Render prompt',
  generation: 'Generation', grounding: 'Grounding', output_policy: 'Output policy',
};
const statuses = {
  running: 'Running', succeeded: 'Succeeded', failed: 'Failed', cancelled: 'Cancelled', skipped: 'Skipped',
  pending: 'Pending', queued: 'Queued', not_run: 'Not run',
};
export type TraceStatus = keyof typeof statuses;
export type TraceView = 'graph' | 'table';
export type TraceStep<Id extends string> = { id: Id; label: string; status: TraceStatus; durationMs?: number | null };
type StageViewProps<Id extends string> = {
  steps: TraceStep<Id>[]; selected: Id; detailsId: string; onSelect: (id: Id) => void;
};
type FlowNode = Node<{
  label: string; status: TraceStatus; selected: boolean; detailsId: string; onSelect: () => void;
}, 'span'>;

function TraceNode({ data, targetPosition, sourcePosition }: NodeProps<FlowNode>) {
  return <>
    <Handle type="target" position={targetPosition ?? Position.Left} isConnectable={false} />
    <button className={`trace-node nodrag nopan ${data.status}`} type="button"
      aria-pressed={data.selected} aria-controls={data.detailsId} onClick={data.onSelect}>
      <strong>{data.label}</strong><TraceState status={data.status} />
    </button>
    <Handle type="source" position={sourcePosition ?? Position.Right} isConnectable={false} />
  </>;
}

const types = { span: TraceNode };
const edgeOptions = { style: { stroke: '#709085' }, markerEnd: { type: MarkerType.ArrowClosed, color: '#709085', width: 15, height: 15 } };
const nodeWidth = 120;
const nodeHeight = 60;
const gap = 26;
const padding = 13;

export function TraceState({ status }: { status: TraceStatus }) {
  return <span className={`trace-state ${status}`}><span aria-hidden="true" />{statuses[status]}</span>;
}

export function duration(time?: number | null): string {
  if (time == null) return 'Not reported';
  return time >= 1000 ? `${(time / 1000).toFixed(2)} s` : `${Number(time.toFixed(1))} ms`;
}

export function clock(timestamp: string): string {
  return new Date(timestamp).toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function TraceGraph<Id extends string>({ steps, selected, detailsId, onSelect }: StageViewProps<Id>) {
  const graph = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const element = graph.current;
    if (!element) return;
    const measure = () => setWidth(element.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const columns = Math.max(1, Math.min(steps.length, Math.floor((width - 2 * padding + gap) / (nodeWidth + gap))));
  const rows = Math.ceil(steps.length / columns);
  const gridWidth = columns * (nodeWidth + gap) - gap;
  const gridHeight = rows * (nodeHeight + gap) - gap;
  const height = Math.max(144, gridHeight + 2 * padding);
  const viewport = { x: Math.max(0, Math.floor((width - gridWidth) / 2)), y: Math.floor((height - gridHeight) / 2), zoom: 1 };
  const nodes: FlowNode[] = steps.map((step, index) => {
    const row = Math.floor(index / columns);
    const slot = index % columns;
    const reversed = row % 2 !== 0;
    const column = reversed ? columns - 1 - slot : slot;
    return {
      id: step.id, type: 'span', width: nodeWidth, height: nodeHeight,
      position: { x: column * (nodeWidth + gap), y: row * (nodeHeight + gap) },
      targetPosition: slot === 0 && row > 0 ? Position.Top : reversed ? Position.Right : Position.Left,
      sourcePosition: slot === columns - 1 ? Position.Bottom : reversed ? Position.Left : Position.Right,
      data: {
        label: step.label, status: step.status, selected: selected === step.id, detailsId,
        onSelect: () => onSelect(step.id),
      },
    };
  });
  const edges: Edge[] = steps.slice(1).map((step, index) => ({
    id: `${steps[index].id}-${step.id}`, source: steps[index].id, target: step.id, type: 'straight',
  }));

  return <div ref={graph} className="trace-graph" role="group" aria-label="Execution graph" style={{ height }}>
    {width > 0 && <ReactFlow id={`trace-graph-${detailsId}`} nodes={nodes} edges={edges} nodeTypes={types} defaultEdgeOptions={edgeOptions} viewport={viewport}
      nodesDraggable={false} nodesConnectable={false} nodesFocusable={false} edgesFocusable={false}
      elementsSelectable={false} zoomOnScroll={false} zoomOnPinch={false} zoomOnDoubleClick={false}
      panOnDrag={false} autoPanOnNodeFocus={false} proOptions={{ hideAttribution: true }}>
      <Background color="#d2dfd7" gap={14} size={1.2} variant={BackgroundVariant.Dots} />
    </ReactFlow>}
  </div>;
}

export function TraceStages<Id extends string>({ indicator, view, onViewChange, ...viewProps }: StageViewProps<Id> & {
  indicator: ReactNode; view: TraceView; onViewChange: (view: TraceView) => void;
}) {
  const { steps, selected, detailsId, onSelect } = viewProps;
  return <>
    <div className="trace-toolbar">
      {indicator}
      <div className="segments" aria-label="Trace view">
        <button type="button" className={view === 'graph' ? 'active' : ''} aria-pressed={view === 'graph'} onClick={() => onViewChange('graph')}><GitBranch size={13} /> Graph</button>
        <button type="button" className={view === 'table' ? 'active' : ''} aria-pressed={view === 'table'} onClick={() => onViewChange('table')}><List size={13} /> Table</button>
      </div>
    </div>
    {view === 'graph' ? <TraceGraph {...viewProps} /> : <div className="trace-table">
      <table><caption className="sr-only">Execution stages</caption><thead><tr><th>Stage</th><th>Status</th><th>Duration</th></tr></thead>
        <tbody>{steps.map(step => <tr key={step.id}><th scope="row"><button type="button" className="span-link"
          aria-pressed={selected === step.id} aria-controls={detailsId} onClick={() => onSelect(step.id)}>{step.label}</button></th>
          <td><TraceState status={step.status} /></td><td>{duration(step.durationMs)}</td></tr>)}</tbody>
      </table>
    </div>}
  </>;
}

export type RunTrace = { run: Run | null; spans: Span[] };
export const emptyTrace: RunTrace = { run: null, spans: [] };

export function withSpan(trace: RunTrace, span: Span): RunTrace {
  const run = trace.run;
  if (!run || run.run_id !== span.run_id) return trace;
  const terminal = span.stage === 'request' && span.status !== 'skipped' && span.status !== 'running';
  const snapshot = { ...run.config_snapshot, ...(span.prompt && { prompt: span.prompt, prompt_version: span.prompt.version_id }),
    ...(span.policy && { policy: span.policy.policy }) };
  return { spans: [...trace.spans, span], run: { ...run, config_snapshot: snapshot,
    status: terminal ? span.status as Run['status'] : run.status, ended_at: terminal ? span.timestamp : run.ended_at } };
}

function PromptFields({ prompt, label = 'Prompt' }: { prompt: PromptUse; label?: string }) {
  const query = new URLSearchParams({ name: prompt.name, version: prompt.version_id });
  return <>
    <dt>{label}</dt><dd><a href={`/prompt-lab?${query}`} target="_blank" rel="noopener noreferrer">{promptNames[prompt.name]} v{prompt.version}</a></dd>
    <dt>Version ID</dt><dd>{prompt.version_id}</dd>
    <dt>Source</dt><dd>{prompt.source === 'trial' ? 'Pinned trial' : 'Active'}</dd>
    <dt>Role</dt><dd>{prompt.role}</dd>
    <dt>Template characters</dt><dd>{prompt.rendered_characters}</dd>
  </>;
}

export function PolicyFields({ policy }: { policy: PolicyStamp }) {
  const query = new URLSearchParams({ version: policy.version_id });
  return <><dt>Policy</dt><dd><a href={`/governance?${query}`} target="_blank" rel="noopener noreferrer">v{policy.version}</a></dd>
    <dt>Policy revision</dt><dd>{policy.revision ?? 'Candidate'}</dd><dt>Detector engine</dt><dd>{policy.engine}</dd></>;
}

function RetrievalSpan({ evidence }: { evidence: RetrievalEvidence }) {
  return <>
    <dl className="trace-fields">
      <dt>Ranking</dt><dd>{evidence.config_version}</dd>
      <dt>Embedding</dt><dd>{evidence.embedding.name}{evidence.dimension && ` / ${evidence.dimension} dimensions`}</dd>
      <dt>Embedding digest</dt><dd>{evidence.embedding.digest}</dd>
      <dt>Reranker</dt><dd>{evidence.reranker_model ?? 'Off'}</dd>
      {evidence.reranker_revision && <><dt>Reranker revision</dt><dd>{evidence.reranker_revision}</dd></>}
      {evidence.index_ids.length > 0 && <><dt>Index IDs</dt><dd>{evidence.index_ids.join(', ')}</dd></>}
      {Object.entries(evidence.timings_ms).map(([stage, time]) => <div className="document-metadata-pair" key={stage}>
        <dt>{stage.replaceAll('_', ' ')}</dt><dd>{duration(time)}</dd>
      </div>)}
    </dl>
    {evidence.candidates.length > 0 && <details className="trace-ranking">
      <summary>{evidence.candidates.length} ranked chunks</summary>
      <div className="trace-table"><table><caption className="sr-only">Saved candidate ranks</caption>
        <thead><tr><th>Chunk</th><th>Dense</th><th>BM25</th><th>RRF</th><th>Rerank</th><th>Final</th></tr></thead>
        <tbody>{evidence.candidates.map(item => <tr key={item.chunk_id}>
          <th scope="row"><a className="span-link" title={item.chunk_id} href={sourceUrl(item.document_id, item.version_id)}
            target="_blank" rel="noopener noreferrer">{item.chunk_id.slice(0, 8)}</a></th>
          <td>{item.dense_rank ?? '-'}</td><td>{item.sparse_rank ?? '-'}</td><td>{item.fusion_rank}</td>
          <td>{item.rerank_score?.toFixed(3) ?? '-'}</td><td>{item.final_rank ?? '-'}</td>
        </tr>)}</tbody>
      </table></div>
    </details>}
  </>;
}

export function TracePane({ trace, busy, retrieving, loading, error, onOpen }: {
  trace: RunTrace; busy: boolean; retrieving: boolean; loading: boolean; error: string; onOpen?: (runId: string) => void;
}) {
  const [view, setView] = useState<TraceView>('graph');
  const [selection, setSelection] = useState<{ run: string; stage: Stage } | null>(null);
  const [search, setSearch] = useState(false);
  const [lookup, setLookup] = useState('');
  const detailsId = useId();
  const lookupId = useId();
  const { run, spans } = trace;
  const snapshot = run?.config_snapshot;
  const availableStages = (snapshot ? snapshot.retrieval : retrieving) ? groundedStages : plainStages;
  const legacy = !busy && !loading && run && !snapshot?.prompt && !spans.some(span => span.stage === 'prompt');
  const versionedStages = legacy ? availableStages.filter(stage => stage !== 'prompt') : availableStages;
  const cacheStages: Stage[] = snapshot?.cache_requested || spans.some(span => span.stage === 'cache')
    ? [...versionedStages.slice(0, 2), 'cache', ...versionedStages.slice(2)] : versionedStages;
  const stages: Stage[] = !run || snapshot?.policy || spans.some(span => span.stage === 'input_policy' || span.stage === 'output_policy')
    ? ['request', 'input_policy', ...cacheStages.slice(1), 'output_policy'] : cacheStages;
  const latestFirst = [...stages].reverse();
  const latest: Partial<Record<Stage, Span>> = {};
  for (const span of spans) latest[span.stage] = span;
  const scope = run?.run_id ?? (busy ? 'sending' : 'idle');
  const activeStage = latestFirst.find(name => latest[name]?.status === 'running');
  const stage = selection?.run === scope ? selection.stage
    : activeStage ?? latestFirst.find(name => latest[name]?.status === 'failed') ?? latestFirst.find(name => latest[name]) ?? 'request';
  const current = latest[stage];
  const currentStatus = (name: Stage) => latest[name]?.status ?? (name === 'request' && busy ? 'running' : 'pending');
  const usage = latest.generation?.usage;
  const steps: TraceStep<Stage>[] = stages.map(name => ({
    id: name, label: labels[name], status: currentStatus(name), durationMs: latest[name]?.duration_ms,
  }));

  return <section className="surface trace-panel" aria-label="Run trace">
    <div className="panel-heading"><h2><Activity size={17} /> Run trace</h2>
      {onOpen && <button className={`icon-button ${search ? 'selected' : ''}`} aria-label="Open saved trace" title="Open saved trace"
        aria-expanded={search} disabled={busy} onClick={() => setSearch(!search)}><FolderOpen size={17} /></button>}</div>
    {search && onOpen && <form className="trace-lookup" onSubmit={event => { event.preventDefault(); if (lookup.trim()) onOpen(lookup.trim()); }}>
      <label className="sr-only" htmlFor={lookupId}>Run ID to open</label>
      <input id={lookupId} placeholder="Run ID" value={lookup} maxLength={36} onChange={event => setLookup(event.target.value)} />
      <button className="button compact" type="submit" disabled={busy || loading || !lookup.trim()}><Search size={14} /> Open</button>
    </form>}
    {error && <p className="trace-error" role="alert">{error}</p>}
    <TraceStages view={view} onViewChange={setView} steps={steps} selected={stage} detailsId={detailsId}
      onSelect={name => setSelection({ run: scope, stage: name })}
      indicator={run || busy ? <TraceState status={run?.status ?? 'running'} />
        : <span className="quiet">{loading ? 'Loading run...' : 'No run selected'}</span>} />
    <dl className="trace-metrics">
      <div><dt>Elapsed</dt><dd>{duration(latest.request?.duration_ms)}</dd></div>
      <div><dt>Input tokens</dt><dd>{usage?.input_tokens ?? 'Not reported'}</dd></div>
      <div><dt>Output tokens</dt><dd>{usage?.output_tokens ?? 'Not reported'}</dd></div>
    </dl>
    <div className="span-details" id={detailsId}>
      <div className="span-heading"><h3>{labels[stage]} span</h3><TraceState status={currentStatus(stage)} /></div>
      {current ? <>
        <dl className="trace-fields">
          <dt>Event time</dt><dd>{clock(current.timestamp)}</dd><dt>Duration</dt><dd>{duration(current.duration_ms)}</dd>
          <dt>Span ID</dt><dd>{current.span_id}</dd>
          {current.parent_span_id && <><dt>Parent span</dt><dd>{current.parent_span_id}</dd></>}
          {stage === 'request' && <>
            <dt>Request ID</dt><dd>{current.request_id}</dd>
            <dt>Trace ID</dt><dd>{current.trace_id}</dd>
            <dt>Run ID</dt><dd>{current.run_id}</dd>
          </>}
          {stage === 'provider' && snapshot && <>
            <dt>Provider</dt><dd>{snapshot.model.startsWith('trained:') ? 'Local Transformers' : snapshot.provider === 'local' ? 'Ollama' : 'Model API'}</dd>
            <dt>Model</dt><dd>{snapshot.model}</dd>
            <dt>Model version</dt><dd>{snapshot.model_version ?? 'Not reported'}</dd>
            <dt>Device setting</dt><dd>{snapshot.device}</dd>
          </>}
          {current.prompt && <PromptFields prompt={current.prompt} />}
          {current.policy && <>
            <PolicyFields policy={current.policy.policy} />
            <dt>Decision</dt><dd>{actionLabels[current.policy.action]}</dd>
            {current.policy.matches.map(match => <div className="document-metadata-pair" key={match.key}>
              <dt>{match.key}</dt><dd>{detectorLabels[match.detector]} / {actionLabels[match.action]} / {match.count}</dd></div>)}
            {current.policy.reason && <><dt>Reason</dt><dd>{current.policy.reason}</dd></>}
          </>}
          {stage === 'generation' && <>
            <dt>Input tokens</dt><dd>{current.usage?.input_tokens ?? 'Not reported'}</dd>
            <dt>Output tokens</dt><dd>{current.usage?.output_tokens ?? 'Not reported'}</dd>
            {snapshot && <>
              <dt>Temperature</dt><dd>{snapshot.temperature ?? 'Not resolved'}</dd>
              <dt>Max tokens</dt><dd>{snapshot.max_tokens ?? 'Not resolved'}</dd>
            </>}
          </>}
          {current.problem && <><dt>Error code</dt><dd>{current.problem.code}</dd></>}
        </dl>
        {current.cache && <CacheDecisionDetails decision={current.cache} />}
        {current.retrieval && <RetrievalSpan evidence={current.retrieval} />}
        {current.problem && <p className="trace-error">{current.problem.message}</p>}
        {current.reason && <p className="quiet">{current.reason}</p>}
      </> : <p className="quiet">No recorded events</p>}
    </div>
    {run && <details className="snapshot">
      <summary>Run configuration</summary>
      <dl className="trace-fields">
        <dt>Run ID</dt><dd><a className="span-link" href={`/operations?run=${encodeURIComponent(run.run_id)}`}>{run.run_id}</a></dd><dt>Trace ID</dt><dd>{run.trace_id}</dd>
        <dt>Request ID</dt><dd>{run.request_id}</dd><dt>Schema</dt><dd>v{run.schema_version}</dd>
        <dt>Provider</dt><dd>{run.config_snapshot.model.startsWith('trained:') ? 'Local Transformers' : run.config_snapshot.provider === 'local' ? 'Ollama' : 'Model API'}</dd>
        <dt>Model</dt><dd>{run.config_snapshot.model}</dd><dt>Model version</dt><dd>{run.config_snapshot.model_version ?? 'Not reported'}</dd>
        <dt>Temperature</dt><dd>{run.config_snapshot.temperature ?? 'Not resolved'}</dd><dt>Max tokens</dt><dd>{run.config_snapshot.max_tokens ?? 'Not resolved'}</dd>
        <dt>Device setting</dt><dd>{run.config_snapshot.device}</dd>
        {snapshot?.retrieval && <><dt>Chunk layout</dt><dd>{chunkModes[snapshot.retrieval.mode]}</dd>
          <dt>Rerank</dt><dd>{snapshot.retrieval.rerank ? 'On' : 'Off'}</dd></>}
        {snapshot?.prompt ? <PromptFields prompt={snapshot.prompt} /> : snapshot?.prompt_version &&
          <><dt>Prompt version</dt><dd>{snapshot.prompt_version}</dd></>}
        {snapshot?.system_prompt && <PromptFields prompt={snapshot.system_prompt} label="Additional System prompt" />}
        {snapshot?.policy && <PolicyFields policy={snapshot.policy} />}
        {snapshot?.grounding_version && <><dt>Grounding version</dt><dd>{snapshot.grounding_version}</dd></>}
      </dl>
    </details>}
  </section>;
}