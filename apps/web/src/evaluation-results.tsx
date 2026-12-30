import { Activity, CircleAlert, Download, FileText, GitCompare, ListChecks, RotateCcw } from 'lucide-react';
import { useState } from 'react';
import { sourceUrl } from './documents-api';
import { reportUrl } from './evaluations-api';
import type { EvaluationArm, EvaluationDetail, EvaluationPair, EvaluationRun, EvaluationSnapshot } from './evaluations-api';
import { promptNames } from './prompts-api';
import { chunkModes } from './retrieval-api';
import type { Citation } from './retrieval-api';
import { clock, duration, PolicyFields, TraceState } from './trace';

export function EvaluationIssue({ message }: { message: string }) {
  return <p className="alert evaluation-issue" role="alert"><CircleAlert size={16} aria-hidden="true" />{message}</p>;
}

function Citations({ title, citations }: { title: string; citations: Citation[] }) {
  if (!citations.length) return null;
  return <div className="evaluation-citations"><h3>{title}</h3>
    <ul className="citation-list">{citations.map(citation => <li key={citation.number}>
      <a href={sourceUrl(citation.document_id, citation.version_id, citation)} target="_blank" rel="noopener noreferrer">
        <FileText size={14} /> <span>[{citation.number}] {citation.name}
          {citation.page !== null && ` / p. ${citation.page}`}{citation.section && ` / ${citation.section}`}</span>
      </a></li>)}</ul></div>;
}

const metricLabels: Record<string, string> = {
  recall_at_k: 'Source recall@k', reciprocal_rank: 'Reciprocal rank', ndcg_at_k: 'nDCG@k', citation_coverage: 'Citation coverage',
};

function ArmOutput({ title, result, systemVersion }: { title: string; result: EvaluationArm; systemVersion?: string | null }) {
  return <article className="evaluation-arm">
    <div className="evaluation-row"><h3>{title}</h3><span className={`evaluation-tag ${result.scores?.passed ? 'pass' : 'error'}`}>
      {result.problem ? 'Execution error' : result.scores?.passed ? 'Passed' : 'Failed checks'}</span></div>
    {result.problem && <p className="trace-error">{result.problem.message}</p>}
    {result.output !== null ? <pre>{result.output}</pre> : <p className="quiet">{result.output_redacted ? 'Output withheld for private documents' : 'No output'}</p>}
    {result.output_redacted && result.output !== null && <p className="quiet">Credential-like text was redacted.</p>}
    <dl className="trace-fields">
      <dt>Outcome</dt><dd>{result.outcome ?? 'Not scored'}{result.answer_kind && ` / ${result.answer_kind.replaceAll('_', ' ')}`}</dd>
      <dt>Arm wall time</dt><dd>{duration(result.elapsed_ms)}</dd>
      <dt>Input / output tokens</dt><dd>{result.usage?.input_tokens ?? '-'} / {result.usage?.output_tokens ?? '-'}</dd>
      {systemVersion !== undefined && <><dt>System prompt</dt><dd>{systemVersion
        ? <a href={promptLink('chat', systemVersion)} target="_blank" rel="noopener noreferrer">{systemVersion}</a>
        : 'Built-in RAG instructions only'}</dd></>}
      {result.scores?.reference_overlap != null && <><dt>Reference overlap</dt><dd>{result.scores.reference_overlap.toFixed(3)}</dd></>}
      {Object.entries(result.scores?.retrieval ?? {}).map(([metric, value]) => <div className="document-metadata-pair" key={metric}>
        <dt>{metricLabels[metric]}</dt><dd>{value.toFixed(3)}</dd></div>)}
      {result.chat_run_id && <><dt>Chat trace</dt><dd><a href={`/chat?run=${encodeURIComponent(result.chat_run_id)}`} target="_blank" rel="noopener noreferrer">{result.chat_run_id}</a></dd></>}
    </dl>
    {result.scores && <ul className="evaluation-checks">{Object.entries(result.scores.checks).map(([name, ok]) =>
      <li key={name}><span className={`evaluation-tag ${ok ? 'pass' : 'error'}`}>{ok ? 'Pass' : 'Fail'}</span>{name.replaceAll('_', ' ')}</li>)}</ul>}
    <Citations title="Citations" citations={result.citations} />
    {result.rendered_template !== null && <details className="evaluation-disclosure">
      <summary>Rendered template</summary><pre>{result.rendered_template || '(empty template)'}</pre></details>}
    {result.rendered_system_template != null && <details className="evaluation-disclosure">
      <summary>Rendered System template</summary><pre>{result.rendered_system_template || '(empty template)'}</pre></details>}
  </article>;
}

function StageComparison({ pair }: { pair: EvaluationPair }) {
  const stages = [...new Set([...pair.baseline.stages, ...pair.candidate.stages].map(event => event.stage))];
  return <details className="evaluation-disclosure">
    <summary>Trace stages and duration</summary>
    <div className="trace-table"><table><thead><tr><th>Stage</th><th>Baseline</th><th>Candidate</th></tr></thead>
      <tbody>{stages.map(stage => <tr key={stage}><th scope="row">{stage === 'prompt' ? 'Render prompt' : stage}</th>
        {[pair.baseline, pair.candidate].map((arm, index) => {
          const entry = arm.stages.find(item => item.stage === stage);
          return <td key={index}>{entry ? <><TraceState status={entry.status} /> <span>{duration(entry.duration_ms)}</span></> : '-'}</td>;
        })}</tr>)}</tbody>
    </table></div>
  </details>;
}

function Evidence({ pair }: { pair: EvaluationPair }) {
  const evidence = pair.baseline.retrieval;
  if (!evidence) return null;
  const ranked = evidence.candidates.filter(item => item.final_rank !== null).sort((left, right) => left.final_rank! - right.final_rank!);
  return <details className="evaluation-disclosure">
    <summary>Shared retrieval evidence</summary>
    <Citations title="Eligible passages" citations={pair.baseline.evidence} />
    <div className="trace-table"><table><thead><tr><th>Rank</th><th>Chunk</th><th>Dense</th><th>BM25</th><th>RRF</th><th>Rerank</th></tr></thead>
      <tbody>{ranked.map(item => <tr key={item.chunk_id}><th scope="row">{item.final_rank}</th>
        <td><a href={sourceUrl(item.document_id, item.version_id)} target="_blank" rel="noopener noreferrer" title={item.chunk_id}>{item.chunk_id.slice(0, 8)}</a></td>
        <td>{item.dense_rank ?? '-'}</td><td>{item.sparse_rank ?? '-'}</td><td>{item.fusion_rank}</td><td>{item.rerank_score?.toFixed(3) ?? '-'}</td>
      </tr>)}</tbody></table></div>
  </details>;
}

function Snapshot({ snapshot }: { snapshot: EvaluationSnapshot }) {
  return <details className="evaluation-disclosure">
    <summary>Frozen configuration</summary>
    <dl className="trace-fields">
      <dt>Model</dt><dd>{snapshot.model.name}</dd><dt>Model digest</dt><dd>{snapshot.model.digest}</dd>
      <dt>Device</dt><dd>{snapshot.device}</dd><dt>Sampling</dt><dd>{snapshot.temperature} temperature / {snapshot.max_tokens} tokens / seed {snapshot.seed}</dd>
      <dt>Repetitions</dt><dd>{snapshot.repetitions}</dd><dt>Scorer</dt><dd>{snapshot.scorer_version}</dd>
      {snapshot.policy && <PolicyFields policy={snapshot.policy} />}
      {snapshot.retrieval && <><dt>Retrieval</dt><dd>{snapshot.retrieval_version} / {chunkModes[snapshot.retrieval.mode]} / top {snapshot.retrieval.top_k}</dd>
        <dt>Grounding</dt><dd>{snapshot.grounding_version}</dd><dt>Embedding</dt><dd>{snapshot.embedding?.name} / {snapshot.embedding_device}</dd>
        <dt>Embedding digest</dt><dd>{snapshot.embedding?.digest}</dd><dt>Reranker</dt><dd>{snapshot.reranker?.name ?? 'Off'}</dd>
        {snapshot.reranker && <><dt>Reranker revision</dt><dd>{snapshot.reranker.digest}</dd></>}
        {Object.entries(snapshot.indexes).map(([index, version]) => <div className="document-metadata-pair" key={index}>
          <dt>Index / version</dt><dd>{index} / {version}</dd></div>)}</>}
    </dl>
  </details>;
}

function promptLink(route: EvaluationRun['route'], versionId: string) {
  return `/prompt-lab?${new URLSearchParams({ name: route, version: versionId })}`;
}

function Trends({ run, recent }: { run: EvaluationRun; recent: EvaluationRun[] }) {
  const history = recent.filter(item => item.status === 'succeeded' && item.request.dataset_version_id === run.request.dataset_version_id);
  if (history.length < 2) return null;
  return <details className="evaluation-disclosure"><summary>Recent results for this dataset version</summary>
    <div className="trace-table"><table><thead><tr><th>Run</th><th>Prompt pair</th><th>Baseline passed</th><th>Candidate passed</th><th>Regressions</th></tr></thead>
      <tbody>{history.slice(0, 10).map(item => <tr key={item.run_id}><th scope="row"><a href={`/evaluations?run=${item.run_id}`}>{clock(item.created_at)}</a></th>
        <td>v{item.baseline_version} / v{item.candidate_version}</td><td>{item.baseline_passes}/{item.completed_pairs}</td>
        <td>{item.candidate_passes}/{item.completed_pairs}</td><td>{item.regressions}</td></tr>)}</tbody>
    </table></div>
  </details>;
}

const changeLabels = { regression: 'Regression', improvement: 'Improvement', unchanged: 'Unchanged', error: 'Execution error' };

export function EvaluationResults({ detail, recent, retrying, onRetry }: {
  detail: EvaluationDetail; recent: EvaluationRun[]; retrying: boolean; onRetry: () => void;
}) {
  const [picked, setPicked] = useState('');
  const [filter, setFilter] = useState('all');
  const { run, dataset, pairs, events } = detail;
  const visible = filter === 'all' ? pairs : pairs.filter(pair => pair.change === filter);
  const selected = visible.find(item => `${item.case_key}:${item.repetition}` === picked) ?? visible[0];
  const caseInfo = selected ? dataset.cases.find(item => item.key === selected.case_key) : undefined;
  const progress = run.status === 'running' || run.status === 'queued';
  const failedPair = run.problem?.code === 'evaluation_case_error'
    ? pairs.find(pair => pair.baseline.problem || pair.candidate.problem) : undefined;
  const failure = failedPair?.baseline.problem ?? failedPair?.candidate.problem;
  const system = run.request.settings.system_prompts;
  return <div className="evaluation-detail">
    <section className="surface" aria-label="Evaluation overview">
      <div className="panel-heading evaluation-row evaluation-wrap"><h2><Activity size={17} /> {dataset.name}</h2><TraceState status={run.status} /></div>
      <div className="evaluation-body">
        <div className="evaluation-row evaluation-wrap">
          <p className="quiet">Dataset version {dataset.version} / {promptNames[run.route]} / v{run.baseline_version} to v{run.candidate_version} / {run.trigger}</p>
          <div className="evaluation-actions">
            <a className="button compact" href={promptLink(run.route, run.request.candidate_version_id)} target="_blank" rel="noopener noreferrer"><GitCompare size={14} /> Review prompt</a>
            {run.status === 'failed' && <button className="button compact" type="button" disabled={retrying} onClick={onRetry}><RotateCcw size={14} /> Retry</button>}
            <a className="button compact" href={reportUrl(run.run_id, 'json')}><Download size={14} /> JSON</a>
            <a className="button compact" href={reportUrl(run.run_id, 'csv')}><Download size={14} /> CSV</a>
          </div>
        </div>
        <p className="quiet" role="status">{run.completed_pairs} of {run.total_pairs} pairs recorded</p>
        {progress && <progress className="evaluation-progress" value={run.completed_pairs} max={run.total_pairs} aria-label="Evaluation progress" />}
        {run.problem && <EvaluationIssue message={failedPair && failure
          ? `${failedPair.case_key} (${failedPair.baseline.problem ? 'baseline' : 'candidate'}): ${failure.message}`
          : run.problem.message} />}
        <dl className="evaluation-metrics">
          <div><dt>Baseline passes</dt><dd>{run.baseline_passes}</dd></div><div><dt>Candidate passes</dt><dd>{run.candidate_passes}</dd></div>
          <div><dt>Regressions</dt><dd className={run.regressions ? 'evaluation-regression' : undefined}>{run.regressions}</dd></div>
          <div><dt>Improvements</dt><dd>{run.improvements}</dd></div><div><dt>Pair errors</dt><dd>{run.errors}</dd></div>
        </dl>
        {run.snapshot && <Snapshot snapshot={run.snapshot} />}
        <details className="evaluation-disclosure"><summary>Workflow history</summary>
          <ol className="evaluation-events">{events.map(event => <li key={event.sequence}>
            <time dateTime={event.timestamp}>{clock(event.timestamp)}</time> <strong>{event.stage}</strong> <TraceState status={event.status} />
            {event.case_key && <span>{event.case_key} / repeat {event.repetition}</span>}{event.reason && <span>{event.reason}</span>}
          </li>)}</ol>
        </details>
        <Trends run={run} recent={recent} />
      </div>
    </section>
    {pairs.length > 0 && <section className="surface" aria-label="Case comparison">
      <div className="panel-heading evaluation-row evaluation-wrap"><h2><ListChecks size={17} /> Case comparison</h2>
        <select aria-label="Filter case results" value={filter} onChange={event => setFilter(event.target.value)}>
          <option value="all">All cases</option><option value="regression">Regressions</option>
          <option value="improvement">Improvements</option><option value="error">Execution errors</option>
        </select>
      </div>
      <div className="evaluation-body">
        {selected ? <>
          <label>Case and repetition<select value={`${selected.case_key}:${selected.repetition}`} onChange={event => setPicked(event.target.value)}>
            {visible.map(pair => <option value={`${pair.case_key}:${pair.repetition}`} key={`${pair.case_key}:${pair.repetition}`}>
              {pair.case_key} / repeat {pair.repetition} / {changeLabels[pair.change]}</option>)}
          </select></label>
          {caseInfo && <div className="evaluation-case">
            <h3>{caseInfo.question}</h3>
            <p className="quiet">Expected: {caseInfo.expected}{caseInfo.require_generated ? ' / generated answer' : ''}</p>
            {caseInfo.reference_answer && <p className="quiet">Reference: {caseInfo.reference_answer}</p>}
            {caseInfo.required_phrases.length > 0 && <p className="quiet">Required: {caseInfo.required_phrases.join(', ')}</p>}
            {caseInfo.forbidden_phrases.length > 0 && <p className="quiet">Forbidden: {caseInfo.forbidden_phrases.join(', ')}</p>}
          </div>}
          {run.request.settings.repetitions > 1 && <div className="quiet">
            Across saved repeats: baseline passed {pairs.filter(pair => pair.case_key === selected.case_key && pair.baseline.scores?.passed).length},
            candidate passed {pairs.filter(pair => pair.case_key === selected.case_key && pair.candidate.scores?.passed).length} of {pairs.filter(pair => pair.case_key === selected.case_key).length}.
          </div>}
          <div className="prompt-pair"><ArmOutput title={`Baseline v${run.baseline_version}`} result={selected.baseline}
            systemVersion={run.route === 'document-selection' ? system?.baseline_version_id ?? null : undefined} />
            <ArmOutput title={`Candidate v${run.candidate_version}`} result={selected.candidate}
              systemVersion={run.route === 'document-selection' ? system?.candidate_version_id ?? null : undefined} /></div>
          {selected.output_diff.length > 0 && <details className="evaluation-disclosure"><summary>Output diff</summary>
            <pre className="prompt-diff">{selected.output_diff.map((line, index) => <span key={index}
              className={line.startsWith('+') ? 'addition' : line.startsWith('-') ? 'deletion' : undefined}>{line || ' '}</span>)}</pre>
          </details>}
          <StageComparison pair={selected} /><Evidence pair={selected} />
        </> : <p className="quiet">No cases match this filter.</p>}
      </div>
    </section>}
  </div>;
}