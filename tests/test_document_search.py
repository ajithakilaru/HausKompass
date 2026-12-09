import tempfile
import unittest
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import numpy as np
import pymupdf

from document_assistant import document_search
from document_assistant.document_chunks import split_into_chunks, split_into_sections
from document_assistant.document_embeddings import CHUNK_CHARACTERS, CHUNK_OVERLAP, DocumentIndex, build_document_index
from document_assistant.document_search import (
    CACHED_LIBRARIES,
    embed_saved_documents,
    library_vectors,
    search_saved_documents,
)
from document_assistant.document_store import (
    delete_document,
    list_unembedded_document_ids,
    load_document_text,
    save_document,
)

VOCABULARY = ["strom", "versicherung", "steuer", "auto", "miete"]


class RecordingEmbeddings:
    """Keyword-count embeddings that record every text they are given."""

    def __init__(self, vocabulary: list[str] = VOCABULARY) -> None:
        self.received: list[str] = []
        self.vocabulary = vocabulary

    def _vector(self, text: str) -> list[float]:
        self.received.append(text)
        return [0.01 + text.lower().count(word) for word in self.vocabulary]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def _pdf(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
    return document.tobytes()


class SplitIntoChunksTests(unittest.TestCase):
    def test_chunks_keep_page_labels_and_stay_within_limit(self) -> None:
        text = "[Page 1]\n" + "Wort " * 100 + "\n\n[Page 2]\nKurz"
        chunks = split_into_chunks(text, max_characters=120, overlap=20)

        self.assertTrue(all(len(chunk) <= 120 for chunk in chunks))
        self.assertTrue(all(chunk.startswith("[Page ") for chunk in chunks))
        self.assertEqual(chunks[-1], "[Page 2]\nKurz")
        self.assertFalse(any("Wort" in chunk and "Kurz" in chunk for chunk in chunks))

    def test_short_document_is_one_chunk(self) -> None:
        self.assertEqual(split_into_chunks("[Page 1]\nHallo", 1000), ["[Page 1]\nHallo"])

    def test_sections_group_whole_pages(self) -> None:
        text = "\n\n".join(f"[Page {n}]\n" + "x" * 40 for n in range(1, 6))
        sections = split_into_sections(text, max_characters=110)

        self.assertEqual(len(sections), 3)
        self.assertTrue(sections[0].startswith("[Page 1]"))
        self.assertIn("[Page 2]", sections[0])
        self.assertTrue(sections[2].startswith("[Page 5]"))


class DocumentIndexTests(unittest.TestCase):
    def test_relevant_chunks_are_returned_in_document_order(self) -> None:
        index = DocumentIndex(
            chunks=["a", "b", "c"],
            vectors=np.array([[1, 0], [0, 1], [0.9, 0.1]], dtype=np.float32),
        )
        self.assertEqual(index.relevant_chunks(np.array([1, 0], dtype=np.float32), 2), ["a", "c"])

    def test_index_embeds_the_text_it_is_given(self) -> None:
        embeddings = RecordingEmbeddings()
        index = build_document_index(embeddings, "[Page 1]\nStrom [NAME_1]")
        self.assertEqual(embeddings.received, ["[Page 1]\nStrom [NAME_1]"])
        self.assertEqual(index.vectors.shape, (1, len(VOCABULARY)))


class LibrarySearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"
        self.embeddings = RecordingEmbeddings()
        for document_id, text in [
            (
                "strom",
                (
                    "Empfänger: Laura Beispiel, Blumenweg 17, 74072 Heilbronn\n"
                    "Strom Jahresabrechnung. IBAN: DE12 5001 0517 5407 3249 31"
                ),
            ),
            ("auto", "Versicherungsnehmer: Daniel Testmann\nAuto Versicherung"),
        ]:
            save_document(
                document_id=document_id,
                filename=f"{document_id}.pdf",
                category="Test",
                summary="",
                pdf_bytes=_pdf(text),
                database_path=self.database_path,
            )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _search(self, query: str):
        embed_saved_documents(self.embeddings, "fake-model", self.database_path)
        return search_saved_documents(self.embeddings, "fake-model", query, database_path=self.database_path)

    def test_matching_document_ranks_first(self) -> None:
        hits = self._search("Versicherung fürs Auto")
        self.assertEqual([hit.document_id for hit in hits], ["auto", "strom"])

    def test_text_is_masked_before_embedding(self) -> None:
        self._search("Strom für DE12 5001 0517 5407 3249 31 oder laura@example.de")

        sent = "\n".join(self.embeddings.received)
        for value in [
            "Laura",
            "Beispiel",
            "Blumenweg",
            "Heilbronn",
            "Testmann",
            "DE12",
            "laura@example.de",
        ]:
            self.assertNotIn(value, sent)
        self.assertIn("Strom", sent)

    def test_documents_are_embedded_once_per_model(self) -> None:
        self._search("Strom")
        self.assertEqual(list_unembedded_document_ids("fake-model", self.database_path), [])
        self.assertEqual(len(list_unembedded_document_ids("other-model", self.database_path)), 2)

    def test_deleted_document_is_not_found(self) -> None:
        self._search("Strom")
        delete_document("strom", self.database_path)
        hits = self._search("Strom")
        self.assertEqual([hit.document_id for hit in hits], ["auto"])

    def test_the_text_is_read_from_the_pdf_once_and_then_from_the_database(self) -> None:
        self._search("Strom")
        stored = load_document_text("strom", self.database_path)
        assert stored is not None
        self.assertIn("Strom Jahresabrechnung", stored[0])
        self.assertFalse(stored[1])
        # As after a restart: nothing in memory, and the PDF is not read again.
        document_search._cached_saved_document_text.cache_clear()
        with mock.patch.object(document_search, "_saved_document_text") as read_pdf:
            passages, _ = document_search.saved_document_passages(
                self.embeddings, "fake-model", "strom", np.ones(len(VOCABULARY), dtype=np.float32),
                database_path=self.database_path,
            )
        read_pdf.assert_not_called()
        self.assertIn("Strom", passages[0][0])

    def _passages(self, document_id: str):
        return document_search.saved_document_passages(
            self.embeddings, "fake-model", document_id, np.ones(len(VOCABULARY), dtype=np.float32),
            database_path=self.database_path,
        )[0]

    def test_vectors_made_from_other_passages_are_made_again_even_with_the_same_count(self) -> None:
        from contextlib import closing

        from document_assistant.document_store import _connect, document_chunk_hashes
        from document_assistant.pii_masking import PiiMasker
        from document_assistant.prepared_text import chunk_hashes, prepare_for_ai

        self._search("Strom")
        # The passages were stored as every path prepares them: masked, without instructions to the AI.
        prepared, _ = prepare_for_ai(document_search.stored_document_text("strom", self.database_path), PiiMasker())
        expected = chunk_hashes(split_into_chunks(prepared, CHUNK_CHARACTERS, CHUNK_OVERLAP))
        self.assertEqual(document_chunk_hashes("strom", "fake-model", self.database_path), expected)

        # As if the text had been prepared differently when it was embedded: same count, other passages.
        with closing(_connect(self.database_path)) as connection, connection:
            connection.execute("UPDATE document_chunks SET text_hash = 'other' WHERE document_id = 'strom'")
        self.embeddings.received.clear()
        passages = self._passages("strom")

        self.assertIn("Strom", passages[0][0])
        # Embedded again, and the hashes fit the passages once more.
        self.assertTrue(any("Strom Jahresabrechnung" in text for text in self.embeddings.received))
        self.assertEqual(document_chunk_hashes("strom", "fake-model", self.database_path), expected)
        # And the library ranking reads the new vectors, though the count stayed the same.
        self.embeddings.received.clear()
        self._passages("strom")
        self.assertFalse(any("Strom Jahresabrechnung" in text for text in self.embeddings.received))

    def test_a_document_without_text_is_not_read_again_on_every_search(self) -> None:
        save_document(
            document_id="empty",
            filename="empty.pdf",
            category="Test",
            summary="",
            pdf_bytes=_pdf(""),
            database_path=self.database_path,
        )
        reads = mock.patch.object(
            document_search, "_saved_document_text", wraps=document_search._saved_document_text
        )
        with reads as read_pdf:
            first = embed_saved_documents(self.embeddings, "fake-model", self.database_path)
            second = embed_saved_documents(self.embeddings, "fake-model", self.database_path)
        self.assertEqual(first, ["empty.pdf"])
        self.assertEqual(second, ["empty.pdf"])
        # The three letters once each; the second time none of them.
        self.assertEqual(read_pdf.call_count, 3)
        self.assertEqual(load_document_text("empty", self.database_path), ("", True))

    def test_the_stored_text_goes_with_its_document(self) -> None:
        self._search("Strom")
        delete_document("strom", self.database_path)
        self.assertIsNone(load_document_text("strom", self.database_path))

    def test_going_back_drops_only_the_stored_texts(self) -> None:
        from document_assistant.schema_rollback import rollback_database, schema_version

        self._search("Strom")
        rollback_database(self.database_path, 11)
        self.assertEqual(schema_version(self.database_path), 11)
        document_search._cached_saved_document_text.cache_clear()
        # The newer app takes the database up again and reads the PDF again.
        hits = self._search("Strom")
        self.assertEqual(hits[0].document_id, "strom")
        # Going back also dropped the hashes of the passages, so the search
        # embedded the document once more, from its text read again from the PDF.
        self.assertIn("Strom", load_document_text("strom", self.database_path)[0])

    def _loads(self):
        """Count how often the vectors are read from the database."""
        return mock.patch.object(
            document_search,
            "load_document_embeddings",
            wraps=document_search.load_document_embeddings,
        )

    def test_the_vectors_are_read_once_while_the_library_is_unchanged(self) -> None:
        with self._loads() as load:
            first = self._search("Strom")
            second = self._search("Versicherung fürs Auto")
            self._search("Strom")

        self.assertEqual(load.call_count, 1)
        self.assertEqual([hit.document_id for hit in first], ["strom", "auto"])
        self.assertEqual([hit.document_id for hit in second], ["auto", "strom"])

    def test_a_new_document_is_found_at_once(self) -> None:
        with self._loads() as load:
            self._search("Miete")
            save_document(
                document_id="miete",
                filename="miete.pdf",
                category="Test",
                summary="",
                pdf_bytes=_pdf("Miete Miete Nebenkosten"),
                database_path=self.database_path,
            )
            hits = self._search("Miete")

        self.assertEqual(hits[0].document_id, "miete")
        self.assertEqual(load.call_count, 2)

    def test_each_model_and_each_library_has_its_own_vectors(self) -> None:
        self._search("Strom")
        other_path = Path(self.temporary_directory.name) / "other.db"

        self.assertEqual(library_vectors("other-model", self.database_path)[0], [])
        self.assertEqual(library_vectors("fake-model", other_path)[0], [])
        ids, vectors = library_vectors("fake-model", self.database_path)
        self.assertEqual(sorted(set(ids)), ["auto", "strom"])
        self.assertEqual(len(ids), len(vectors))
        # Sessions of an account share the matrix, so it cannot be changed.
        with self.assertRaises(ValueError):
            vectors[0, 0] = 1.0

    def test_only_the_most_recently_used_libraries_stay_in_memory(self) -> None:
        self._search("Strom")
        for number in range(CACHED_LIBRARIES):
            library_vectors("fake-model", Path(self.temporary_directory.name) / f"{number}.db")

        self.assertLessEqual(len(document_search._library_vectors), CACHED_LIBRARIES)
        self.assertNotIn((self.database_path, "fake-model"), document_search._library_vectors)
        # It is simply read again when it is needed.
        hits = self._search("Strom")
        self.assertEqual(hits[0].document_id, "strom")


if __name__ == "__main__":
    unittest.main()
