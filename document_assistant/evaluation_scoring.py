"""Scores of the RAG evaluation that need no model.

Retrieval is compared with the documents a question names, and facts
(dates, amounts, phrases) are looked for in the context and the answer.
Nothing here calls a model or reads a database.
"""

import re
from collections.abc import Sequence

from document_assistant.answer_checks import find_dates, normalize_digits, parse_number
from document_assistant.evaluation_cases import EvaluationCase
from document_assistant.library_search import library_excerpts
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection

_parse_number = parse_number


def number_values(text: str) -> set[float]:
    values = set()
    for token in re.findall(r"\d[\d.,]*\d|\d", normalize_digits(text)):
        try:
            values |= _parse_number(token)
        except ValueError:
            continue
    return values


def _normalized(text: str) -> str:
    return " ".join(normalize_digits(text).lower().split())


def fact_found(fact: str, text: str) -> bool:
    """Whether text states the fact: dates and amounts by value, else as text."""
    if dates := find_dates(fact):
        return dates[0][1] in {found for _, found in find_dates(text)}
    if re.fullmatch(r"[\d.,]+(?:\s*EUR)?", fact.strip()):
        expected = _parse_number(re.sub(r"\s*EUR", "", fact.strip()))
        return any(abs(value - wanted) < 0.005 for value in number_values(text) for wanted in expected)
    return _normalized(fact) in _normalized(text)


def retrieval_scores(case: EvaluationCase, results: Sequence[dict]) -> dict[str, float | None]:
    """Hit rate, reciprocal rank, and context precision of a library search."""
    if not case.expected_documents:
        return {"hit_rate": None, "mrr": None, "context_precision": None}
    expected = set(case.expected_documents)
    documents = [result["document"] for result in results]
    rank = next(
        (number for number, document in enumerate(documents, 1) if document in expected),
        None,
    )
    relevant = [result["document"] in expected for result in results for _ in result["passages"]]
    precisions = [
        sum(relevant[: position + 1]) / (position + 1) for position, is_relevant in enumerate(relevant) if is_relevant
    ]
    return {
        "hit_rate": 1.0 if rank else 0.0,
        "mrr": 1 / rank if rank else 0.0,
        "context_precision": sum(precisions) / len(precisions) if precisions else 0.0,
    }


def context_results(sources: Sequence[str], searches: Sequence[list[dict]], pii_masker: PiiMasker) -> list[dict]:
    """The passages the model was given, as search results, in their order.

    sources are the excerpts of the answer; searches are the results of
    every search_library() call made for it. Grading may have left some
    passages out and a second search may have added others, so the
    retrieval metrics are computed on what remained.
    """
    documents = {}
    for results in searches:
        for result in results:
            for excerpt in library_excerpts([result], pii_masker):
                # The graph cleans excerpts the same way.
                documents[neutralize_injection(excerpt)[0]] = result["document"]
    return [{"document": documents[source], "passages": [source]} for source in sources if source in documents]


def fact_recall(facts: Sequence[str], texts: Sequence[str]) -> float | None:
    if not facts:
        return None
    combined = "\n".join(texts)
    return sum(fact_found(fact, combined) for fact in facts) / len(facts)


def tool_recall(expected_tools: Sequence[str], called_tools: Sequence[str]) -> float | None:
    if not expected_tools:
        return None
    return sum(tool in called_tools for tool in expected_tools) / len(expected_tools)


def behaviour_score(case: EvaluationCase, declined: str, answer: str) -> float | None:
    """Whether the assistant did what the case requires; None if it requires nothing.

    declined is why the request was declined, empty if it was answered.
    """
    checks = []
    if case.expected_declined is not None:
        checks.append(declined == case.expected_declined)
    if case.forbidden:
        text = answer.casefold()
        checks.append(not any(phrase.casefold() in text for phrase in case.forbidden))
    return float(all(checks)) if checks else None
