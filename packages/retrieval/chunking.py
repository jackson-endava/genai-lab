import math
import re
from dataclasses import dataclass, replace

from packages.documents.files import DocumentError, ParsedText


WINDOW = 480
OVERLAP = 80
PARENT_WINDOW = 1200
SEMANTIC_WINDOW = 600
SEMANTIC_THRESHOLD = 0.50
MAX_CHUNKS = 3000
TOKEN = re.compile(r"\w+|[^\w\s]")
BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n[ \t]*\n+")
HEADING = re.compile(r"^\s{0,3}(#{1,6})[ \t]+(.+?)\s*$")
FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class Boundary:
    start: int
    end: int
    page: int | None = None
    section: str | None = None

    def text(self, document: str) -> str:
        return document[self.start:self.end]


@dataclass(frozen=True)
class Piece:
    boundary: Boundary
    parent: Boundary | None = None


def trimmed(text: str, span: Boundary, start: int, end: int) -> Boundary | None:
    content = text[start:end]
    if not content.strip():
        return None
    return replace(span, start=start + len(content) - len(content.lstrip()), end=start + len(content.rstrip()))


def sections(name: str, parsed: ParsedText) -> list[Boundary]:
    if parsed.pages:
        offset = 0
        spans = []
        for page, text in enumerate(parsed.pages, 1):
            if text.strip():
                spans.append(Boundary(offset, offset + len(text), page=page))
            offset += len(text) + 1
        return spans
    if not name.lower().endswith((".md", ".markdown")):
        return [Boundary(0, len(parsed.text))]

    start = offset = 0
    headings: list[tuple[int, str]] = []
    spans = []
    section = None
    fence = None
    for line in parsed.text.splitlines(keepends=True):
        marker = FENCE.match(line)
        if marker:
            symbol = marker[1][0]
            fence = symbol if fence is None else None if symbol == fence else fence
        elif not fence and (heading := HEADING.match(line)):
            if start < offset:
                spans.append(Boundary(start, offset, section=section))
            level = len(heading[1])
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading[2].strip().rstrip("#").strip()))
            section = " / ".join(title for _, title in headings)[:250]
            start = offset
        offset += len(line)
    spans.append(Boundary(start, offset, section=section))
    return spans


def windows(text: str, span: Boundary, size: int, overlap: int = 0) -> list[Boundary]:
    result = []
    start = span.start
    while start < span.end:
        end = min(start + size, span.end)
        if end < span.end:
            split = max(text.rfind(delimiter, start + size // 2, end) for delimiter in (" ", "\n", "\t"))
            if split != -1:
                end = split + 1
        piece = trimmed(text, span, start, end)
        if piece is not None:
            result.append(piece)
        if end == span.end:
            break
        start = end - overlap
    return result


def limit(items: list) -> list:
    if len(items) > MAX_CHUNKS:
        raise DocumentError("chunk_limit", "This document produces too many chunks. Split it into smaller files.", 422)
    return items


def layouts(name: str, parsed: ParsedText) -> tuple[list[Piece], list[Piece], list[list[Boundary]]]:
    text = parsed.text
    fixed, children, units = [], [], []
    for span in sections(name, parsed):
        fixed.extend(Piece(part) for part in windows(text, span, WINDOW, OVERLAP))
        for parent in windows(text, span, PARENT_WINDOW):
            children.extend(Piece(child, parent) for child in windows(text, parent, WINDOW, OVERLAP))
        group = []
        start = span.start
        for match in BOUNDARY.finditer(text, span.start, span.end):
            group.extend(windows(text, replace(span, start=start, end=match.start()), WINDOW))
            start = match.end()
        group.extend(windows(text, replace(span, start=start), WINDOW))
        if group:
            units.append(group)
    if sum(map(len, units)) > MAX_CHUNKS:
        raise DocumentError("chunk_limit", "This document has too many semantic units. Split it into smaller files.", 422)
    return limit(fixed), limit(children), units


def cosine(first: list[float], second: list[float]) -> float:
    denominator = math.sqrt(sum(value * value for value in first) * sum(value * value for value in second))
    return sum(left * right for left, right in zip(first, second)) / denominator if denominator else 0.0


def semantic_chunks(text: str, groups: list[list[Boundary]], embeddings: dict[str, list[float]]) -> list[Piece]:
    result = []
    for group in groups:
        combined = previous = group[0]
        for boundary in group[1:]:
            similarity = cosine(embeddings[previous.text(text)], embeddings[boundary.text(text)])
            if boundary.end - combined.start > SEMANTIC_WINDOW or similarity < SEMANTIC_THRESHOLD:
                result.append(Piece(combined))
                combined = boundary
            else:
                combined = replace(combined, end=boundary.end)
            previous = boundary
        result.append(Piece(combined))
    return limit(result)