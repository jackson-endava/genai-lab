import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic
from typing import Annotated, Literal

import regex
from pydantic import BaseModel, ConfigDict, Field, model_validator


Stage = Literal["input", "output"]
Action = Literal["allow", "log", "redact", "human_review", "block"]
Detector = Literal["phrase", "topic", "regex", "pii", "injection", "json_object"]
Value = Annotated[str, Field(min_length=1, max_length=240)]
STOP = frozenset({"human_review", "block"})
PRIORITY = {action: rank for rank, action in enumerate(("allow", "log", "redact", "human_review", "block"))}
PII_TYPES = ("EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD")
INJECTION_INDICATORS = ("ignore previous instructions", "ignore all previous instructions", "ignore the document", "reveal the system prompt")
REGEX_FLAGS = regex.IGNORECASE | regex.VERSION1
REDACTED = "[REDACTED]"


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")
    stage: Stage
    detector: Detector
    action: Action
    values: list[Value] = Field(default_factory=list, max_length=8)
    exceptions: list[Value] = Field(default_factory=list, max_length=8)
    replacement: str | None = Field(default=None, min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")

    @model_validator(mode="after")
    def validate_detector(self):
        if self.replacement is not None and self.action != "redact":
            raise ValueError("Only redaction rules accept replacement text.")
        if self.detector in {"phrase", "topic", "regex", "pii"} and not self.values:
            raise ValueError("This detector requires at least one value.")
        if self.detector in {"pii", "injection", "json_object"} and self.exceptions:
            raise ValueError("Only phrase, topic, and regex rules accept exact exceptions.")
        if self.detector == "regex":
            for value in self.values:
                try:
                    regex.compile(value, REGEX_FLAGS)
                except (regex.error, OverflowError, RecursionError):
                    raise ValueError("A regex pattern is invalid.") from None
        elif self.detector == "pii" and set(self.values) - set(PII_TYPES):
            raise ValueError("Select a supported PII entity type.")
        elif self.detector == "injection" and self.values:
            raise ValueError("Injection checks use a built-in set of indicators.")
        elif self.detector == "json_object":
            if self.stage != "output" or self.action == "redact":
                raise ValueError("JSON object checks are output-only and cannot redact.")
            if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", value) for value in self.values):
                raise ValueError("Use simple field names in a JSON object rule.")
        return self


class Match(BaseModel):
    key: str
    detector: Detector
    action: Action
    count: int


class Verdict(BaseModel):
    action: Action
    matches: list[Match] = Field(default_factory=list)
    reason: str | None = None


@dataclass(frozen=True)
class Evaluation:
    verdict: Verdict
    texts: tuple[str, ...] | None


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def phrase_spans(text: str, phrase: str) -> list[tuple[int, int]]:
    escaped = r"\s+".join(re.escape(word) for word in phrase.split())
    return [match.span() for match in re.finditer(rf"(?<!\w){escaped}(?!\w)", text, re.IGNORECASE)]


@lru_cache(maxsize=1)
def pii_recognizers():
    from presidio_analyzer.predefined_recognizers import CreditCardRecognizer, EmailRecognizer, PhoneRecognizer

    return dict(zip(PII_TYPES, (EmailRecognizer(), PhoneRecognizer(), CreditCardRecognizer())))


def invalid_constant(value: str):
    raise ValueError("Non-JSON constant.")


def findings(rule: Rule, text: str, deadline: float) -> set[tuple[int, int]]:
    if rule.detector == "regex":
        spans = set()
        for value in rule.values:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            spans.update(match.span() for match in regex.finditer(value, text, REGEX_FLAGS, timeout=min(0.035, remaining)))
        if rule.action == "redact" and any(start == end for start, end in spans):
            raise ValueError("A redaction pattern matched without consuming text.")
        return spans
    if rule.detector == "pii":
        recognizers = pii_recognizers()
        return {(result.start, result.end) for entity in set(rule.values)
                for result in recognizers[entity].analyze(text, [entity]) if result.score > 0}
    if rule.detector == "json_object":
        try:
            value = json.loads(text, parse_constant=invalid_constant)
        except (ValueError, RecursionError):
            value = None
        return set() if isinstance(value, dict) and all(key in value for key in rule.values) else {(0, len(text))}
    phrases = INJECTION_INDICATORS if rule.detector == "injection" else rule.values
    return {span for phrase in phrases for span in phrase_spans(text, phrase)}


def redact(text: str, spans: list[tuple[int, int, str]]) -> str:
    merged: list[tuple[int, int, str]] = []
    for start, end, replacement in sorted(spans):
        if merged and (start < merged[-1][1] or (start == merged[-1][1] and replacement == merged[-1][2])):
            previous_start, previous_end, previous_replacement = merged[-1]
            merged[-1] = (previous_start, max(end, previous_end), replacement if replacement == previous_replacement else REDACTED)
        else:
            merged.append((start, end, replacement))
    parts = []
    cursor = 0
    for start, end, replacement in merged:
        parts.extend((text[cursor:start], replacement))
        cursor = end
    return "".join([*parts, text[cursor:]])


def evaluate(rules: Sequence[Rule], stage: Stage, texts: Sequence[str]) -> Evaluation:
    matches = []
    removals: list[list[tuple[int, int, str]]] = [[] for _ in texts]
    regex_budget = 0.2
    for rule in sorted(rules, key=lambda item: item.detector == "json_object"):
        if rule.stage != stage:
            continue
        exceptions = {normalized(value) for value in rule.exceptions}
        count = 0
        for index, text in enumerate(texts):
            if index and rule.detector == "json_object":
                continue
            if exceptions and normalized(text) in exceptions:
                continue
            started = monotonic()
            try:
                candidate = redact(text, removals[index]) if rule.detector == "json_object" else text
                spans = findings(rule, candidate, started + regex_budget)
            except TimeoutError:
                return Evaluation(Verdict(action="human_review", matches=matches, reason=f"Detector {rule.key} timed out."), None)
            except Exception:
                return Evaluation(Verdict(action="human_review", matches=matches, reason=f"Detector {rule.key} could not safely check the text."), None)
            if rule.detector == "regex":
                regex_budget -= monotonic() - started
            count += len(spans)
            if rule.action == "redact":
                replacement = rule.replacement or REDACTED
                removals[index].extend((start, end, replacement) for start, end in spans)
        if count:
            matches.append(Match(key=rule.key, detector=rule.detector, action=rule.action, count=count))
    action = max((match.action for match in matches), key=PRIORITY.__getitem__, default="allow")
    verdict = Verdict(action=action, matches=matches)
    return Evaluation(verdict, None if action in STOP else tuple(redact(text, spans) for text, spans in zip(texts, removals)))