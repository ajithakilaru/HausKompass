"""Search in the saved documents by meaning.

Every chunk of every saved document has a vector; a question is compared
with all of them in one matrix product. That product takes milliseconds
even for thousands of chunks. What costs time is reading the vectors: each
is several kilobytes in an encrypted database. So the matrix of a library
is read once and kept in memory until the library changes (library_vectors).
"""

from collections import Counter, OrderedDict
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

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
    document_chunk_counts,
    get_document,
    list_documents,
    list_unembedded_document_ids,
    load_document_embeddings,
    load_document_text,
    resolve_database_path,
    save_document_embeddings,
    save_document_text,
)
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker

# Libraries whose vectors are kept in memory, the most recently used ones.
# A thousand chunks take about six megabytes.
CACHED_LIBRARIES = 16


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    score: float


@dataclass(frozen=True)
class _LibraryVectors:
    """The chunk vectors of one library from one embedding model."""

    # document_chunk_counts() of these vectors, to notice a change.
    counts: tuple[tuple[str, int], ...]
    document_ids: list[str]
    vectors: np.ndarray


_library_vectors: OrderedDict[tuple[Path, str], _LibraryVectors] = OrderedDict()
_library_vectors_lock = Lock()


def library_vectors(embedding_model: str, database_path: Path = DATABASE_PATH) -> tuple[list[str], np.ndarray]:
    """Each chunk's document ID and the matrix of all chunk embeddings.

    Taken from memory while the library is unchanged. Whether it changed is
    asked of the database every time, so a document added or deleted here,
    in another session, or by another server process is seen at once.
    """
    database_path = resolve_database_path(database_path)
    key = (database_path, embedding_model)
    counts = document_chunk_counts(embedding_model, database_path)
    with _library_vectors_lock:
        cached = _library_vectors.get(key)
        if cached is not None and cached.counts == counts:
            _library_vectors.move_to_end(key)
            return cached.document_ids, cached.vectors
    document_ids, vectors = load_document_embeddings(embedding_model, database_path)
    # Shared between sessions of the account: nobody may change it.
    vectors.flags.writeable = False
    loaded = _LibraryVectors(
        # Counted from what was read, in case the library changed meanwhile.
        tuple(sorted(Counter(document_ids).items())),
        document_ids,
        vectors,
    )
    with _library_vectors_lock:
        _library_vectors[key] = loaded
        _library_vectors.move_to_end(key)
        while len(_library_vectors) > CACHED_LIBRARIES:
            _library_vectors.popitem(last=False)
    return document_ids, vectors


def _document_vectors(document_id: str, embedding_model: str, database_path: Path) -> np.ndarray:
    """One document's chunk embeddings in chunk order."""
    document_ids, vectors = library_vectors(embedding_model, database_path)
    rows = [row for row, owner in enumerate(document_ids) if owner == document_id]
    if not rows:
        return np.empty((0, 0), dtype=np.float32)
    return vectors[rows]


def _saved_document_text(pdf_bytes: bytes) -> str:
    # Saved photos and scans are image-only PDFs; they are read with the
    # local text recognition, once, and then taken from its cache.
    return extract_pdf_text(pdf_bytes)


_UNREADABLE = "No text could be read from this document."


def stored_document_text(document_id: str, database_path: Path = DATABASE_PATH) -> str:
    """A saved document's text, read from its PDF only the first time.

    The text is kept in the database (document_texts), so a search after a
    restart needs neither the PDF nor text recognition. A document whose text
    could not be read is remembered as such and raises PdfDocumentError at
    once, without its PDF being loaded again.
    """
    stored = load_document_text(document_id, database_path)
    if stored is not None:
        text, unreadable = stored
        if unreadable:
            raise PdfDocumentError(_UNREADABLE)
        return text
    document = get_document(document_id, database_path)
    if document is None:
        raise PdfDocumentError("The saved document no longer exists.")
    try:
        text = _saved_document_text(document.pdf_bytes)
    except PdfDocumentError:
        save_document_text(document_id, "", unreadable=True, database_path=database_path)
        raise
    save_document_text(document_id, text, database_path=database_path)
    return text


def embed_saved_documents(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    database_path: Path = DATABASE_PATH,
) -> list[str]:
    """Embed saved documents that have no embeddings yet.

    Returns the filenames of documents whose text could not be read.
    """
    unreadable_filenames = []
    unembedded = list_unembedded_document_ids(embedding_model, database_path)
    filenames = (
        {record.document_id: record.filename for record in list_documents(database_path)} if unembedded else {}
    )
    for document_id in unembedded:
        if document_id not in filenames:
            continue
        try:
            document_text = stored_document_text(document_id, database_path)
        except PdfDocumentError:
            unreadable_filenames.append(filenames[document_id])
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
    document_ids, vectors = library_vectors(embedding_model, database_path)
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
    # The text is in the database; recent ones are also kept in memory.
    # Document IDs are content hashes, so a cached text never goes stale.
    return stored_document_text(document_id, database_path)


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
    vectors = _document_vectors(document_id, embedding_model, database_path)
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
        with suppress(PdfDocumentError):
            pii_masker.mask(_cached_saved_document_text(document.document_id, resolved_path))
        known_document_ids.add(document.document_id)
