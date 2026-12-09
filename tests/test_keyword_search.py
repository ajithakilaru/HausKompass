"""The search of the saved documents by their words, combined with the search by meaning."""

import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from test_document_search import RecordingEmbeddings, _pdf

from document_assistant.document_embeddings import embed_query
from document_assistant.document_search import (
    embed_saved_documents,
    rank_saved_documents,
    saved_document_passages,
    search_saved_documents,
)
from document_assistant.document_store import (
    _connect,
    delete_document,
    keyword_matches,
    list_unindexed_document_ids,
    save_document,
)
from document_assistant.keyword_index import fused_order, match_query
from document_assistant.pii_masking import PiiMasker
from document_assistant.schema_rollback import rollback_database

# The words the test embeddings know: the meaning of a text, for these tests.
VOCABULARY = ["strom", "versicherung", "miete"]


class FusionTests(unittest.TestCase):
    def test_an_item_high_in_either_ranking_comes_out_high(self) -> None:
        self.assertEqual(fused_order(["a", "b", "c"], ["c", "d"])[:2], ["c", "a"])
        # One ranking alone keeps its order.
        self.assertEqual(fused_order(["a", "b", "c"], []), ["a", "b", "c"])

    def test_the_question_is_never_read_as_search_syntax(self) -> None:
        # Only terms with a digit, each as a phrase; nothing else of the question.
        self.assertEqual(match_query('NF-2026-0418 "OR" * NEAR( 76,00'), '"nf 2026 0418" OR "76 00"')
        self.assertIsNone(match_query("Was muss ich zahlen? -"))


class HybridSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "documents.db"
        self.embeddings = RecordingEmbeddings(VOCABULARY)
        # Two electricity bills; only one has the number. By meaning, a
        # question made of a number is nearest to the rental contract.
        self._save("strom-a", "Strom Strom Strom Abschlag Januar")
        self._save("strom-b", "Strom Rechnungsnummer NF-2026-0418")
        self._save("miete", "Miete Miete Versicherung Kaution 1500 Euro")
        embed_saved_documents(self.embeddings, "test-model", self.path)

    def _save(self, document_id: str, text: str) -> None:
        save_document(document_id, f"{document_id}.pdf", "Bills", "", _pdf(text), database_path=self.path)

    def test_an_exact_number_finds_its_document_first(self) -> None:
        query = "NF-2026-0418"
        by_meaning = rank_saved_documents(embed_query(self.embeddings, PiiMasker(), query), "test-model", 3, self.path)
        self.assertEqual(by_meaning[0].document_id, "miete")

        hits = search_saved_documents(self.embeddings, "test-model", query, 3, self.path)

        self.assertEqual(hits[0].document_id, "strom-b")
        # The score shown stays the similarity by meaning.
        self.assertLessEqual(hits[0].score, 1.0)

    def test_the_passages_of_a_document_are_chosen_by_words_too(self) -> None:
        query = "NF-2026-0418"
        passages, _ = saved_document_passages(
            self.embeddings,
            "test-model",
            "strom-b",
            embed_query(self.embeddings, PiiMasker(), query),
            limit=1,
            database_path=self.path,
            query=query,
        )

        self.assertIn("NF-2026-0418", passages[0][0])

    def test_the_index_goes_with_the_document(self) -> None:
        self.assertEqual({document for document, _ in keyword_matches("Kaution 1500", self.path)}, {"miete"})

        delete_document("miete", self.path)

        self.assertEqual(keyword_matches("Kaution 1500", self.path), [])

    def test_documents_embedded_before_the_index_are_added_to_it(self) -> None:
        with closing(_connect(self.path)) as connection, connection:
            connection.execute("DELETE FROM chunk_search")
        self.assertEqual(sorted(list_unindexed_document_ids(self.path)), ["miete", "strom-a", "strom-b"])
        before = len(self.embeddings.received)

        embed_saved_documents(self.embeddings, "test-model", self.path)

        self.assertEqual(list_unindexed_document_ids(self.path), [])
        # From the stored text, without new vectors.
        self.assertEqual(len(self.embeddings.received), before)
        self.assertEqual(keyword_matches("Kaution 1500", self.path), [("miete", 0)])

    def test_the_rollback_drops_the_index_and_keeps_the_vectors(self) -> None:
        self.assertEqual(rollback_database(self.path, 16), 18)

        with closing(_connect(self.path)) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
            vectors = connection.execute("SELECT count(*) FROM document_chunks").fetchone()[0]
        self.assertNotIn("chunk_search", tables)
        self.assertEqual(vectors, 3)


if __name__ == "__main__":
    unittest.main()
