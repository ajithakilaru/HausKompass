"""What the retrieval step did for one answer.

The chat shows this as "How this answer was found": the masked question that
was embedded, what it was compared with, and how similar each passage was.
"""

import re
from dataclasses import dataclass

import numpy as np

from document_assistant.document_embeddings import DocumentIndex

# Passages shown in the chart; the best ones are sent to the model.
TRACE_PASSAGES = 10

_PAGE_LABEL = re.compile(r"^\[Page (\d+)\]", re.MULTILINE)


@dataclass(frozen=True)
class RetrievedPassage:
    label: str
    similarity: float
    sent_to_model: bool


@dataclass(frozen=True)
class RetrievalTrace:
    # The question exactly as embedded, with personal data masked.
    masked_query: str
    embedding_model: str
    dimensions: int
    # What the question was compared with, e.g. "14 passages of this document".
    searched: str
    passages: list[RetrievedPassage]


def passage_label(chunk: str, document: str | None = None) -> str:
    match = _PAGE_LABEL.search(chunk)
    page = f"Page {match.group(1)}" if match else "Excerpt"
    return f"{document} · {page}" if document else page


def document_trace(
    document_index: DocumentIndex,
    query_vector: np.ndarray,
    masked_query: str,
    embedding_model: str,
    sent_passages: int,
) -> RetrievalTrace:
    """Trace a search of the uploaded document's chunks."""
    scored = document_index.scored_chunks(query_vector, TRACE_PASSAGES)
    return RetrievalTrace(
        masked_query,
        embedding_model,
        len(query_vector),
        f"{len(document_index.chunks)} passages of this document",
        [
            RetrievedPassage(
                # Ranks keep two passages from the same page apart.
                f"#{rank} {passage_label(document_index.chunks[index])}",
                score,
                rank <= sent_passages,
            )
            for rank, (index, score) in enumerate(scored, start=1)
        ],
    )


def library_trace(
    results: list[dict],
    query_vector: np.ndarray,
    masked_query: str,
    embedding_model: str,
    saved_document_count: int,
) -> RetrievalTrace:
    """Trace a library search; results come from library_search.search_library."""
    passages = sorted(
        (
            (score, passage_label(passage, result["document"]))
            for result in results
            for passage, score in zip(result["passages"], result["passage_similarity"])
        ),
        reverse=True,
    )
    return RetrievalTrace(
        masked_query,
        embedding_model,
        len(query_vector),
        f"the passages of your {saved_document_count} saved documents",
        [
            RetrievedPassage(f"#{rank} {label}", score, True)
            for rank, (score, label) in enumerate(passages, start=1)
        ],
    )
