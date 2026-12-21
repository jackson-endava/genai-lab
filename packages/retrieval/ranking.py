import math
import re
from collections import Counter, defaultdict
from uuid import UUID


WORDS = re.compile(r"[^\W_]+")
STOP = set(("a an and are as at be by can could did do does for from had has have how i in is it its "
            "me of on or our please should tell than that the their there these they this to use was what when "
            "where which who why will with would you your" ).split())


def terms(text: str) -> set[str]:
    return set(WORDS.findall(text.casefold())) - STOP


def bm25(query: str, corpus: dict[UUID, str], limit: int) -> list[tuple[UUID, float]]:
    wanted = terms(query)
    if not wanted or not corpus:
        return []
    frequencies = {chunk_id: Counter(WORDS.findall(text.casefold())) for chunk_id, text in corpus.items()}
    lengths = {chunk_id: sum(counts.values()) for chunk_id, counts in frequencies.items()}
    average = sum(lengths.values()) / len(lengths) or 1
    scores: defaultdict[UUID, float] = defaultdict(float)
    for word in sorted(wanted):
        matches = [(chunk_id, counts[word]) for chunk_id, counts in frequencies.items() if word in counts]
        weight = math.log1p((len(corpus) - len(matches) + 0.5) / (len(matches) + 0.5))
        for chunk_id, frequency in matches:
            normalization = 1.2 * (0.25 + 0.75 * lengths[chunk_id] / average)
            scores[chunk_id] += weight * (frequency * 2.2 / (frequency + normalization))
    return sorted(scores.items(), key=lambda entry: (-entry[1], str(entry[0])))[:limit]


def fuse(*rankings: list[tuple[UUID, float]]) -> list[tuple[UUID, float]]:
    scores: defaultdict[UUID, float] = defaultdict(float)
    for ranking in rankings:
        for position, (chunk_id, _) in enumerate(ranking, 1):
            scores[chunk_id] += 1 / (60 + position)
    return sorted(scores.items(), key=lambda entry: (-entry[1], str(entry[0])))