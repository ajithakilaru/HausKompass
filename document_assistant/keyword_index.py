"""Search the passages of the saved documents by their words, next to the search by meaning.

The search by meaning (document_search.py) compares the question's vector
with the vectors of the passages. It finds what is meant even in other
words, but it is weak at exact strings: an invoice number, a policy number,
an amount, a date. So every passage is also kept in an SQLite full-text
index (FTS5, table chunk_search), and a search ranks both ways and combines
the two rankings by reciprocal rank fusion (fused_order): a passage high in
either list comes out high.

Only the terms of the question that contain a digit are looked up, each as
an exact phrase (match_query). Ordinary words are left to the search by
meaning: in one letter nearly every passage has "the", "and", or the
letter's subject, and ranking by them pushed the passage with the answer out
of the context in the quality test. A question without such a term is
ranked by meaning alone.

The passages are kept as they were embedded: masked and without phrases
that try to instruct the AI (prepared_text.py), inside the encrypted
database. A name in the question is not found in them, as it was replaced
by a placeholder; numbers and words are.

The functions take an open connection, so document_store can keep the
index in step with the vectors in the same transaction.
"""

import re
from collections.abc import Hashable, Iterable, Sequence
from typing import TypeVar

from document_assistant import database

# The constant of reciprocal rank fusion: a smaller one weighs the top
# ranks more. 60 is the value of the paper that introduced it.
FUSION_K = 60
# Terms of the question looked up, at most; the rest is left out.
MOST_QUERY_TERMS = 16
# Passages a keyword search returns, at most.
KEYWORD_RESULTS = 200

_WORD = re.compile(r"\w+")
# A term of the question: what stands between spaces.
_TERM = re.compile(r"\S+")
_Item = TypeVar("_Item", bound=Hashable)


def replace_passages(connection: database.Connection, document_id: str, chunks: Sequence[str]) -> None:
    """Index a document's passages, in chunk order, in place of the ones before."""
    connection.execute("DELETE FROM chunk_search WHERE document_id = ?", (document_id,))
    connection.executemany(
        "INSERT INTO chunk_search (text, document_id, chunk_index) VALUES (?, ?, ?)",
        [(chunk, document_id, index) for index, chunk in enumerate(chunks)],
    )


def match_query(text: str) -> str | None:
    """The question's terms with a digit as an FTS5 query, any of them; None if it has none.

    "NF-2026-0418" becomes the phrase "nf 2026 0418", as the index splits
    it. Each phrase is quoted and holds only letters and digits, so nothing
    in the question is read as FTS5 syntax.
    """
    phrases = [
        " ".join(_WORD.findall(term)).lower()
        for term in _TERM.findall(text)
        if any(character.isdigit() for character in term)
    ]
    unique = list(dict.fromkeys(phrase for phrase in phrases if phrase))
    if not unique:
        return None
    return " OR ".join(f'"{phrase}"' for phrase in unique[:MOST_QUERY_TERMS])


def keyword_ranking(
    connection: database.Connection, query: str, document_id: str | None = None
) -> list[tuple[str, int]]:
    """(document_id, chunk_index) of the passages that contain words of query, best first (BM25)."""
    match = match_query(query)
    if match is None:
        return []
    sql = "SELECT document_id, chunk_index FROM chunk_search WHERE chunk_search MATCH ?"
    parameters: list = [match]
    if document_id is not None:
        sql += " AND document_id = ?"
        parameters.append(document_id)
    sql += " ORDER BY bm25(chunk_search) LIMIT ?"
    parameters.append(KEYWORD_RESULTS)
    return [(row[0], int(row[1])) for row in connection.execute(sql, parameters)]


def fused_order(*rankings: Iterable[_Item]) -> list[_Item]:
    """The items of several rankings, best first, by reciprocal rank fusion.

    Each ranking lists items best first; an item scores 1 / (FUSION_K + rank)
    in each list it is in. Ties keep the order of the first ranking.
    """
    scores: dict[_Item, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (FUSION_K + rank)
    return sorted(scores, key=lambda item: -scores[item])
