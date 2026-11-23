"""Curated reference notes on German household paperwork.

The notes are Markdown files in knowledge_base/: one file per topic, with a
"# Topic" heading and one "## Section" per rule. Each section is embedded
once and its embedding is stored in the database, so the chat can look up
the rules that apply to a question.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_openai import OpenAIEmbeddings

from document_assistant.document_embeddings import (
    embed_masked_texts,
    embed_query,
    rank_by_similarity,
)
from document_assistant.document_store import (
    DATABASE_PATH,
    load_knowledge_embeddings,
    save_knowledge_embeddings,
)
from document_assistant.pii_masking import PiiMasker

KNOWLEDGE_DIRECTORY = Path(__file__).resolve().parent.parent / "knowledge_base"
KNOWLEDGE_RESULT_SECTIONS = 3
KNOWLEDGE_NOTICE = (
    "General information on German rules as of 2026, not legal advice. The "
    "user's contract or letter can set different terms."
)


@dataclass(frozen=True)
class KnowledgeSection:
    topic: str
    title: str
    body: str

    @property
    def text(self) -> str:
        return f"{self.topic}: {self.title}\n{self.body}"

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def parse_knowledge_file(markdown: str) -> list[KnowledgeSection]:
    topic_match = re.search(r"^# (.+)$", markdown, re.MULTILINE)
    if topic_match is None:
        raise ValueError("A knowledge file must start with a '# Topic' heading.")
    topic = topic_match.group(1).strip()
    parts = re.split(r"^## (.+)$", markdown, flags=re.MULTILINE)
    # parts is [preamble, title, body, title, body, ...].
    return [
        KnowledgeSection(topic, title.strip(), body.strip())
        for title, body in zip(parts[1::2], parts[2::2])
        if body.strip()
    ]


def load_knowledge_sections(
    directory: Path = KNOWLEDGE_DIRECTORY,
) -> list[KnowledgeSection]:
    return [
        section
        for path in sorted(directory.glob("*.md"))
        for section in parse_knowledge_file(path.read_text(encoding="utf-8"))
    ]


def knowledge_vectors(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    sections: list[KnowledgeSection],
    database_path: Path = DATABASE_PATH,
) -> np.ndarray:
    """Return one embedding per section, embedding only new or edited ones."""
    stored = load_knowledge_embeddings(embedding_model, database_path)
    missing = [section for section in sections if section.text_hash not in stored]
    if missing:
        # The notes hold no personal data, but every embedded text is masked.
        pii_masker = PiiMasker()
        vectors = embed_masked_texts(
            embeddings, [pii_masker.mask(section.text) for section in missing]
        )
        new_vectors = {
            section.text_hash: vector for section, vector in zip(missing, vectors)
        }
        save_knowledge_embeddings(embedding_model, new_vectors, database_path)
        stored |= new_vectors
    return np.stack([stored[section.text_hash] for section in sections])


def search_knowledge(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    pii_masker: PiiMasker,
    query: str,
    limit: int = KNOWLEDGE_RESULT_SECTIONS,
    directory: Path = KNOWLEDGE_DIRECTORY,
    database_path: Path = DATABASE_PATH,
) -> list[KnowledgeSection]:
    """Return the reference sections that best match the query."""
    sections = load_knowledge_sections(directory)
    if not sections:
        return []
    vectors = knowledge_vectors(embeddings, embedding_model, sections, database_path)
    order, _ = rank_by_similarity(embed_query(embeddings, pii_masker, query), vectors)
    return [sections[index] for index in order[:limit]]
