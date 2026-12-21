from math import log2
from uuid import UUID

from packages.caching.contracts import AuditCase, CacheAudit
from packages.evaluation.contracts import Case, CaseScores, Outcome, RetrievalScores
from packages.retrieval.ranking import WORDS, terms


SCORER_VERSION = "lexical-source-checks-v1"


def score_cache_reuse(cases: list[AuditCase]) -> CacheAudit:
    hits = sum(case.reused for case in cases)
    false_hits = sum(case.reused and not case.expected_reuse for case in cases)
    return CacheAudit(cases=cases, hits=hits, false_hits=false_hits, false_hit_rate=false_hits / hits if hits else None)


def normalized(text: str) -> str:
    return " " + " ".join(WORDS.findall(text.casefold())) + " "


def source_scores(relevant: set[UUID], ranked: list[UUID], cited: set[UUID]) -> RetrievalScores:
    seen = set()
    reciprocal_rank = gain = 0.0
    for rank, source in enumerate(ranked, 1):
        if source in relevant and source not in seen:
            reciprocal_rank = reciprocal_rank or 1 / rank
            gain += 1 / log2(rank + 1)
            seen.add(source)
    ideal = sum(1 / log2(rank + 1) for rank in range(1, min(len(relevant), len(ranked)) + 1))
    return RetrievalScores(recall_at_k=len(seen) / len(relevant), reciprocal_rank=reciprocal_rank,
                           ndcg_at_k=gain / ideal if ideal else 0.0, citation_coverage=len(cited & relevant) / len(relevant))


def score(case: Case, output: str, outcome: Outcome, *, ranked: list[UUID], cited: set[UUID],
          citation_valid: bool, generated: bool, relevant: set[UUID]) -> CaseScores:
    answer = normalized(output)
    checks = {"expected_outcome": case.expected == outcome}
    if case.required_phrases:
        checks["required_phrases"] = all(normalized(phrase) in answer for phrase in case.required_phrases)
    if case.forbidden_phrases:
        checks["forbidden_phrases_absent"] = all(normalized(phrase) not in answer for phrase in case.forbidden_phrases)
    if case.expected == "cited" or outcome == "cited":
        checks["citation_valid"] = citation_valid and bool(cited)
    if case.require_generated:
        checks["generated_answer"] = generated
    if relevant:
        checks["expected_sources"] = bool(cited) and cited == relevant
    reference = terms(case.reference_answer or "")
    output_terms = terms(output)
    overlap = 2 * len(reference & output_terms) / (len(reference) + len(output_terms)) if reference else None
    return CaseScores(passed=all(checks.values()), checks=checks, reference_overlap=overlap,
                      retrieval=source_scores(relevant, ranked, cited) if relevant else None)