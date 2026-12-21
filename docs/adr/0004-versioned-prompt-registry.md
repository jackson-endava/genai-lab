# ADR 0004: Versioned Prompt Registry

**Status:** Accepted in [Phase 05](../../phases/05-prompt-lifecycle/README.md).

**Context:** Learners need to compare real prompts and inspect their effects without changing what regular chat serves as a side effect of editing or trying a candidate.

**Decision:** PostgreSQL keeps immutable prompt content separate from lifecycle state. The seeded routes are Chat (system instructions) and Document selection (evidence and answer guidance in the local user message). Explicit approval is bound to the active revision; promotion and rollback move the pointer and append an idempotent event in one transaction. Revision checks reject stale decisions even after an active version is restored.

**Decision:** Use Python's literal `Template` substitution with an exact typed schema. Live rendering uses stored defaults. A local trial can override values and pin a version for one request. Document evidence and the generated answer schema are assembled outside the editable template; citations are validated against active sources. Traces record render lineage and character counts but never copy rendered text, values, or excerpts.

**Consequences:** Candidate submission records a versioned comparison request (baseline and candidate IDs) in the lifecycle transaction by default. Phase 06 owns consumption, dataset/config freezing, and scoring. Phase 07 can use activation events and prompt version lineage for scoped cache eligibility. Neither workflow is simulated here. Manual trials use actual inference and do not guarantee repeatable output or a frozen index.

**Current use:** Edit, compare, and promote from [Prompt Lab](../workflows/prompt-lab.md), not from Chat. Explicit document Chat uses its selected System role and can omit the saved Document template. Skipping that template does not skip grounding rules. Inspect the render span to see which roles and versions were applied.