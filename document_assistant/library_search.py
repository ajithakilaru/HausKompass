"""The search of the saved documents as the chat uses it.

search_library() returns the best documents with their passages;
library_excerpts() and library_overview() turn the library into masked
text for the prompt.
"""

from datetime import date
from pathlib import Path

import numpy as np
from langchain_openai import OpenAIEmbeddings

from document_assistant.document_embeddings import embed_query
from document_assistant.document_extraction import load_extraction, stated_amounts
from document_assistant.document_search import (
    embed_saved_documents,
    rank_saved_documents,
    saved_document_passages,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    get_document,
    list_documents,
    list_saved_extractions,
)
from document_assistant.due_dates import next_yearly_deadlines
from document_assistant.pii_masking import PiiMasker

SEARCH_RESULT_DOCUMENTS = 3


def search_library(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    pii_masker: PiiMasker,
    query: str,
    database_path: Path = DATABASE_PATH,
    query_vector: np.ndarray | None = None,
    today: date | None = None,
) -> list[dict]:
    """Return the best-matching saved documents with their best passages.

    Passages carry pii_masker's placeholders; the other fields are not yet
    masked. Pass query_vector when the query is already embedded. today
    decides which yearly deadlines lie in the past.
    """
    today = today or date.today()
    embed_saved_documents(embeddings, embedding_model, database_path)
    if query_vector is None:
        query_vector = embed_query(embeddings, pii_masker, query)
    results = []
    for hit in rank_saved_documents(query_vector, embedding_model, SEARCH_RESULT_DOCUMENTS, database_path, query):
        document = get_document(hit.document_id, database_path)
        if document is None:
            continue
        passages, document_masker = saved_document_passages(
            embeddings,
            embedding_model,
            hit.document_id,
            query_vector,
            database_path=database_path,
            query=query,
        )
        results.append(
            {
                "document": document.filename,
                "category": document.category,
                "saved_on": document.saved_at[:10],
                "relevance": round(hit.score, 2),
                # Same person, same placeholder as in the chat.
                "passages": [pii_masker.adopt(passage, document_masker) for passage, _ in passages],
                "passage_similarity": [round(score, 3) for _, score in passages],
                "next_yearly_deadlines": next_yearly_deadlines(document.extraction_json, today),
                "amounts": letter_amounts(document.extraction_json),
            }
        )
    return results


def letter_amounts(extraction_json: str | None) -> list[str]:
    """The amounts a saved letter states, with their pages, for the search
    tool's result.

    A search finds the passage that matches the question, which is often
    not the page with the amount: a deadline on page 2, the new rent it
    asks to agree to on page 1. (In the header of every excerpt, the model
    did not use them: 0 of 9 answers.)
    """
    return stated_amounts(load_extraction(extraction_json)) if extraction_json else []


def library_excerpts(results: list[dict], pii_masker: PiiMasker) -> list[str]:
    """Format search_library() results as masked excerpts for the prompt."""
    return [
        pii_masker.mask(f"Document: {result['document']} (category {result['category']}, saved {result['saved_on']})\n")
        + passage
        for result in results
        for passage in result["passages"]
    ]


def library_overview(pii_masker: PiiMasker, database_path: Path = DATABASE_PATH) -> str:
    """List the saved documents with their kind, masked, for the prompt.

    With this list the model can tell that a letter the user asks about is
    not saved, instead of answering from a similar document.
    """
    kinds = {}
    for document_id, _, extraction_json in list_saved_extractions(database_path):
        extraction = load_extraction(extraction_json)
        detail = next(
            (
                str(value)
                for field in ("insurance_type", "service", "tax_type")
                if (value := getattr(extraction, field, None))
            ),
            None,
        )
        kinds[document_id] = extraction.document_type + (f": {detail}" if detail else "")
    lines = [
        f"- {document.filename} (category {document.category}"
        + (f"; {kinds[document.document_id]}" if document.document_id in kinds else "")
        + f"; saved {document.saved_at[:10]})"
        for document in list_documents(database_path)
    ]
    return pii_masker.mask("\n".join(lines)) if lines else "(none)"
