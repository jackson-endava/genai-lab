# ADR 0009: Versioned Local Guardrails

**Status:** Accepted in [Phase 09](../../phases/09-guardrails/README.md).

**Context:** A candidate policy must not silently change serving, a blocked request must stop before work outside the gate, and a stale cached response must not bypass a policy change.

**Decision:** Use immutable rules and a single PostgreSQL active revision. Compare both versions on the same bounded, labeled examples and store only the digest and decisions. Require explicit approval of a passing report tied to the current baseline. Update the active revision, cache invalidation, and activation audit in the same transaction. Pin the policy to the run and store its identity and decision metadata in the existing trace. Keep phrase-based topic and injection checks separate from optional semantic classification. Use Presidio's recognizers without a language-model dependency and bounded regex evaluation.

**Consequences:** The migration starts permissive. Existing cache records expire normally and cannot hit under new lineage. Model-only answers with output rules are buffered until checked; a cited answer that would require redaction is withheld. Detector errors fail closed. These are local policy controls, not comprehensive content or PII detection, and individual review holds are not resumable.

**Chat control:** **Use governance** starts on in the composer, which explicitly specifies whether a request is governed. Opted-out runs do not pin a policy, evaluate either stage, access governed cache entries, or save a replay verifier. Cache Lab, evaluations, and eligible replay retain enforcement. Redaction rules can use a bounded literal replacement; overlapping rules with conflicting replacements use the default mask.

**Apply this decision:** Preview a rule on synthetic text in [Governance Studio](../workflows/governance.md), then compare a saved version against the active baseline before activating it. Inspect the new revision and rule IDs in a governed Chat trace to tell enforcement apart from a model refusal. To restore older rules, compare that saved version against the current baseline and activate it as a new revision.