import re

from packages.retrieval.grounding import grounding_terms


EQUIVALENCE_VERSION = "question-frames-v2"
FRAMES = (
    ("definition", re.compile(r"(?i)^what does (.+) mean$")),
    ("definition", re.compile(r"(?i)^(?:what is|(?:please )?explain|(?:please )?define) (.+)$")),
    ("topic", re.compile(r"(?i)^(?:what (?:does the (?:document|source)|do the (?:documents|sources)) say about|(?:please )?tell me about) (.+)$")),
    ("mechanism", re.compile(r"(?i)^(?:how does|in what way does) (.+)$")),
)
SUBJECT = re.compile(r"[A-Za-z0-9]+(?:[ -][A-Za-z0-9]+){0,9}")
QUALIFIERS = frozenset((
    "and or versus vs compare except without not never latest today current now my your our me it this that "
    "them here there instead only briefly detailed explain describe list tables examples why where when if than "
    "someone anybody person address phone login credentials token password attached previous above below"
).split())
PRIVATE = re.compile(
    r"(?i)\b(?:api[ _-]?key|pass(?:word|phrase)|secret(?:[ _-]?key)?|access[ _-]?token|credentials?|"
    r"private[ _-]?key|authorization|social security|credit card|account (?:id|number))\b"
    r"|\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bsk-[A-Z0-9_-]{12,}\b"
    r"|\b[0-9]{12,}\b|\bBearer\s+\S+|https?://\S*@"
)
DOCUMENT_CONTEXT = re.compile(r"\b(?:document|documents|uploaded|attached|prior conversation)\b", re.IGNORECASE)
REFUSAL = re.compile(r"\b(?:i (?:do not|don't) know|cannot answer|can't answer|not enough (?:evidence|information)|as an ai)\b", re.IGNORECASE)


def signature(question: str) -> tuple[str, str] | None:
    plain = question.strip().removesuffix("?").removesuffix(".")
    for intent, frame in FRAMES:
        match = frame.fullmatch(plain)
        if match is None:
            continue
        subject = match[1]
        if SUBJECT.fullmatch(subject) and not QUALIFIERS.intersection(subject.casefold().split()):
            return intent, subject
    return None


def equivalence(query: tuple[str, str] | None, candidate: tuple[str, str] | None) -> str:
    if query is None or candidate is None:
        return "unrecognized_question_frame"
    if query[0] != candidate[0]:
        return "different_intent"
    if query[1] != candidate[1]:
        return "different_subject"
    return "equivalent_frame"


def private_text(text: str) -> bool:
    return PRIVATE.search(text) is not None


def model_question(question: str) -> bool:
    return signature(question) is not None and not DOCUMENT_CONTEXT.search(question)


def model_answer_ok(question: str, answer: str, *, semantic: bool = False) -> bool:
    if not answer.strip() or private_text(answer) or REFUSAL.search(answer):
        return False
    if not semantic:
        return True
    frame = signature(question)
    if frame is None or not model_question(question):
        return False
    subject = grounding_terms(frame[1])
    answer_terms = grounding_terms(answer)
    return bool(subject) and subject <= answer_terms and bool(answer_terms - grounding_terms(question))