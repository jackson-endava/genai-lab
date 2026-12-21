import type { CacheDecision, CacheEntry } from './cache-api';

export const cacheVerdicts = { exact_hit: 'Exact hit', semantic_hit: 'Semantic hit', miss: 'Miss', bypassed: 'Bypassed' };

export function cacheLabel(reason: string) { return reason.replaceAll('_', ' '); }

export function CacheBadge({ verdict }: { verdict: CacheDecision['verdict'] }) {
  return <span className={`cache-badge ${verdict}`}><span aria-hidden="true" />{cacheVerdicts[verdict]}</span>;
}

export function CacheEntryDetails({ entry }: { entry: CacheEntry }) {
  const lineage = entry.lineage;
  return <dl className="trace-fields">
    <dt>Origin run</dt><dd><a href={`/chat?run=${entry.origin_run_id}`} target="_blank" rel="noopener noreferrer">{entry.origin_run_id}</a></dd>
    <dt>Entry ID</dt><dd>{entry.entry_id}</dd><dt>Expires</dt><dd>{new Date(entry.expires_at).toLocaleString()}</dd>
    <dt>Original generation</dt><dd>{Math.round(entry.generation_ms)} ms</dd><dt>Scope / access</dt><dd>{lineage.scope} / {lineage.access}</dd>
    <dt>Policy</dt><dd>{lineage.policy}</dd><dt>Conversation</dt><dd>{lineage.context}</dd>
    <dt>Model</dt><dd>{lineage.model.name} / {lineage.model.digest} / {lineage.model_device}</dd>
    <dt>Answer mode</dt><dd>{lineage.retrieval ? 'Document RAG' : 'Model only'}</dd>
    <dt>Embedding</dt><dd>{lineage.embedding ? `${lineage.embedding.name} / ${lineage.embedding.digest} / ${lineage.embedding_device}` : 'Exact only'}</dd>
    <dt>Sampling</dt><dd>Temperature 0 / {lineage.max_tokens} tokens</dd>
    <dt>{lineage.retrieval ? 'Document prompt' : 'System prompt'}</dt><dd>{lineage.prompt_version_id ?
      <a href={`/prompt-lab?${new URLSearchParams({ name: lineage.route, version: lineage.prompt_version_id })}`}
        target="_blank" rel="noopener noreferrer">{lineage.prompt_version_id}</a> : 'Off'}</dd>
    {lineage.retrieval && <>
      {lineage.system_prompt_version_id && <><dt>System prompt</dt><dd>
        <a href={`/prompt-lab?${new URLSearchParams({ name: 'chat', version: lineage.system_prompt_version_id })}`}
          target="_blank" rel="noopener noreferrer">{lineage.system_prompt_version_id}</a></dd></>}
      <dt>Reranker</dt><dd>{lineage.reranker ? `${lineage.reranker.name} / ${lineage.reranker.digest}` : 'Off'}</dd>
      <dt>Retrieval</dt><dd>{lineage.retrieval_version} / {lineage.retrieval.mode} / top {lineage.retrieval.top_k}</dd>
      <dt>Grounding</dt><dd>{lineage.grounding_version}</dd>
    </>}
    <dt>Equivalence</dt><dd>{lineage.equivalence_version}</dd>
    {Object.entries(lineage.indexes).map(([id, version]) => <div className="document-metadata-pair" key={id}>
      <dt>Index / version</dt><dd>{id} / {version}</dd></div>)}
    {Object.entries(lineage.revisions).map(([name, revision]) => <div className="document-metadata-pair" key={name}>
      <dt>Revision</dt><dd>{name}: {revision}</dd></div>)}
  </dl>;
}

export function CacheDecisionDetails({ decision }: { decision: CacheDecision }) {
  return <div className="cache-decision">
    <CacheBadge verdict={decision.verdict} />
    <dl className="trace-fields">
      <dt>Reason</dt><dd>{decision.reason === 'source_not_approved' ? 'Source approval was required by the previous cache policy' : cacheLabel(decision.reason)}</dd>
      {decision.namespace && <><dt>Namespace</dt><dd>{decision.namespace}</dd></>}
      {decision.exact_key && <><dt>Exact key</dt><dd>{decision.exact_key}</dd></>}
    </dl>
    {decision.candidates.length > 0 && <div className="trace-table cache-candidates">
      <table><caption className="sr-only">Cache eligibility checks</caption>
        <thead><tr><th>Entry</th><th>Cosine</th><th>Eligibility</th><th>TTL</th></tr></thead>
        <tbody>{decision.candidates.map(item => <tr key={item.entry_id}>
          <th scope="row" title={item.entry_id}>{item.entry_id.slice(0, 8)}</th><td>{item.similarity?.toFixed(3) ?? 'Exact'}</td>
          <td>{cacheLabel(item.verdict)}{item.mismatches.length > 0 && <small>{item.mismatches.map(cacheLabel).join(', ')}</small>}</td>
          <td>{item.remaining_seconds == null ? '-' : `${item.remaining_seconds} s`}</td>
        </tr>)}</tbody>
      </table>
    </div>}
    {decision.entry && <details className="evaluation-disclosure"><summary>Reused response lineage</summary><CacheEntryDetails entry={decision.entry} /></details>}
  </div>;
}