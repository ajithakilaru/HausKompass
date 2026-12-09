from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from document_assistant.document_chunks import split_into_chunks
from document_assistant.observability import trace_embedding
from document_assistant.pii_masking import PiiMasker

CHUNK_CHARACTERS = 1500
CHUNK_OVERLAP = 200
CHAT_CONTEXT_CHUNKS = 6
# Seconds to wait for embeddings, and how often a failed request is sent again.
EMBEDDING_TIMEOUT_SECONDS = 30
EMBEDDING_RETRIES = 2


def create_embeddings_model(api_key: str, model_name: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model_name,
        api_key=SecretStr(api_key),
        base_url="https://openrouter.ai/api/v1",
        # OpenRouter expects raw text, not the token IDs LangChain sends by default.
        check_embedding_ctx_length=False,
        timeout=EMBEDDING_TIMEOUT_SECONDS,
        max_retries=EMBEDDING_RETRIES,
    )


def _model_name(embeddings: OpenAIEmbeddings) -> str:
    return getattr(embeddings, "model", None) or "unknown"


def _normalized(vectors: Sequence[Sequence[float]] | Sequence[float]) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def embed_masked_texts(
    embeddings: OpenAIEmbeddings, masked_texts: Sequence[str]
) -> np.ndarray:
    """Embed texts that have already been through PiiMasker.mask()."""
    texts = list(masked_texts)
    with trace_embedding("embed-passages", _model_name(embeddings), texts) as done:
        vectors = _normalized(embeddings.embed_documents(texts))
        done(*vectors.shape)
    return vectors


def embed_query(
    embeddings: OpenAIEmbeddings, pii_masker: PiiMasker, query: str
) -> np.ndarray:
    """Mask a search query or question, then embed it."""
    masked = pii_masker.mask(query)
    with trace_embedding("embed-query", _model_name(embeddings), [masked]) as done:
        vector = _normalized(embeddings.embed_query(masked))
        done(1, len(vector))
    return vector


def rank_by_similarity(
    query_vector: np.ndarray, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return row indices of vectors, most similar first, and their scores."""
    scores = vectors @ query_vector
    order = np.argsort(-scores)
    return order, scores[order]


@dataclass(frozen=True)
class DocumentIndex:
    chunks: list[str]
    vectors: np.ndarray

    def scored_chunks(
        self, query_vector: np.ndarray, limit: int
    ) -> list[tuple[int, float]]:
        """Return (chunk index, similarity) of the best matches, best first."""
        order, scores = rank_by_similarity(query_vector, self.vectors)
        return [
            (int(index), float(score))
            for index, score in zip(order[:limit], scores[:limit])
        ]

    def relevant_chunks(self, query_vector: np.ndarray, limit: int) -> list[str]:
        """Return the best-matching chunks in their original document order."""
        return [
            self.chunks[index]
            for index, _ in sorted(self.scored_chunks(query_vector, limit))
        ]


def build_document_index(
    embeddings: OpenAIEmbeddings, masked_document_text: str
) -> DocumentIndex:
    chunks = split_into_chunks(masked_document_text, CHUNK_CHARACTERS, CHUNK_OVERLAP)
    return DocumentIndex(chunks=chunks, vectors=embed_masked_texts(embeddings, chunks))
