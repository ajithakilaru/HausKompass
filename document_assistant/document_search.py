from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_openai import OpenAIEmbeddings

from document_assistant.document_chunks import split_into_chunks
from document_assistant.document_embeddings import (
    CHUNK_CHARACTERS,
    CHUNK_OVERLAP,
    DocumentIndex,
    build_document_index,
    embed_query,
    rank_by_similarity,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    get_document,
    list_documents,
    list_unembedded_document_ids,
    load_document_chunk_vectors,
    load_document_embeddings,
    resolve_database_path,
    save_document_embeddings,
)
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    score: float


def _saved_document_text(pdf_bytes: bytes) -> str:
    # Saved photos and scans are image-only PDFs; they are read with the
    # local text recognition, once, and then taken from its cache.
    return extract_pdf_text(pdf_bytes)


def embed_saved_documents(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> list[str]:
    """Embed saved documents that have no embeddings yet.

    Returns the filenames of documents whose text could not be read.
    """
    unreadable_filenames = []
    for document_id in list_unembedded_document_ids(
        embedding_model, database_path
    ):
        document = get_document(document_id, database_path)
        if document is None:
            continue
        try:
            document_text = _saved_document_text(document.pdf_bytes)
        except PdfDocumentError:
            unreadable_filenames.append(document.filename)
            continue
        index = build_document_index(embeddings, PiiMasker().mask(document_text))
        save_document_embeddings(
            document_id, embedding_model, index.vectors, database_path
        )
    return unreadable_filenames


def search_saved_documents(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    query: str,
    limit: int = 5,
    database_path: Path = DATABASE_PATH,
) -> list[SearchHit]:
    """Return saved documents ranked by their best-matching chunk."""
    return rank_saved_documents(
        embed_query(embeddings, PiiMasker(), query),
        embedding_model,
        limit,
        database_path,
    )


def rank_saved_documents(
    query_vector: np.ndarray,
    embedding_model: str,
    limit: int = 5,
    database_path: Path = DATABASE_PATH,
) -> list[SearchHit]:
    """Rank saved documents against an already embedded, masked query."""
    document_ids, vectors = load_document_embeddings(
        embedding_model, database_path
    )
    if not document_ids:
        return []
    order, scores = rank_by_similarity(query_vector, vectors)

    best_scores: dict[str, float] = {}
    for index, score in zip(order, scores, strict=True):
        best_scores.setdefault(document_ids[index], float(score))
        if len(best_scores) == limit:
            break
    return [SearchHit(document_id, score) for document_id, score in best_scores.items()]


@lru_cache(maxsize=64)
def _cached_saved_document_text(document_id: str, database_path: Path) -> str:
    # Saved photos need OCR, which takes seconds, so keep recent texts.
    # Document IDs are content hashes, so a cached text never goes stale.
    document = get_document(document_id, database_path)
    if document is None:
        raise PdfDocumentError("The saved document no longer exists.")
    return _saved_document_text(document.pdf_bytes)


def saved_document_passages(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    document_id: str,
    query_vector: np.ndarray,
    limit: int = 2,
    database_path: Path = DATABASE_PATH,
) -> tuple[list[tuple[str, float]], PiiMasker]:
    """Return a saved document's best-matching masked chunks and their masker.

    Each chunk comes with its similarity to the query, in document order.

    The chunks are masked by a masker of their own, which is returned so the
    caller can relabel the placeholders with PiiMasker.adopt().
    """
    pii_masker = PiiMasker()
    masked_text = pii_masker.mask(
        _cached_saved_document_text(
            document_id, resolve_database_path(database_path)
        )
    )
    chunks = split_into_chunks(masked_text, CHUNK_CHARACTERS, CHUNK_OVERLAP)
    vectors = load_document_chunk_vectors(document_id, embedding_model, database_path)
    if len(vectors) != len(chunks):
        # The chunking or masking rules changed since the document was
        # embedded, so the stored vectors no longer line up with the chunks.
        index = build_document_index(embeddings, masked_text)
        save_document_embeddings(
            document_id, embedding_model, index.vectors, database_path
        )
    else:
        index = DocumentIndex(chunks=chunks, vectors=vectors)
    scored = sorted(index.scored_chunks(query_vector, limit))
    return [(index.chunks[position], score) for position, score in scored], pii_masker


def learn_saved_document_values(
    pii_masker: PiiMasker,
    known_document_ids: set[str],
    database_path: Path = DATABASE_PATH,
) -> None:
    """Let pii_masker learn the personal data in saved documents, locally.

    Afterwards a name or address from any saved document is masked even
    where no rule would recognize it, for example typed into a question.
    known_document_ids is updated with the documents learned.
    """
    resolved_path = resolve_database_path(database_path)
    for document in list_documents(resolved_path):
        if document.document_id in known_document_ids:
            continue
        try:
            pii_masker.mask(
                _cached_saved_document_text(document.document_id, resolved_path)
            )
        except PdfDocumentError:
            pass
        known_document_ids.add(document.document_id)
