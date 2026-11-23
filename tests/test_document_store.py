import tempfile
import unittest
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant.document_store import (
    delete_document,
    get_document,
    list_documents,
    save_document,
)


class DocumentStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_saved_document_persists_and_can_be_deleted(self) -> None:
        pdf_bytes = b"%PDF-1.4 test document"
        self.assertTrue(
            save_document(
                document_id="document-hash",
                filename="invoice.pdf",
                category="Invoice",
                summary="Payment is due by November 1.",
                pdf_bytes=pdf_bytes,
                database_path=self.database_path,
            )
        )

        documents = list_documents(self.database_path)
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].category, "Invoice")

        saved = get_document("document-hash", self.database_path)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.pdf_bytes, pdf_bytes)
        self.assertEqual(saved.summary, "Payment is due by November 1.")

        self.assertTrue(delete_document("document-hash", self.database_path))
        self.assertIsNone(get_document("document-hash", self.database_path))
        self.assertFalse(delete_document("document-hash", self.database_path))

    def test_duplicate_document_is_not_overwritten(self) -> None:
        self.assertTrue(
            save_document(
                "document-hash",
                "first.pdf",
                "Invoice",
                "First summary",
                b"first PDF",
                self.database_path,
            )
        )
        self.assertFalse(
            save_document(
                "document-hash",
                "second.pdf",
                "Contract",
                "Second summary",
                b"second PDF",
                self.database_path,
            )
        )

        saved = get_document("document-hash", self.database_path)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.filename, "first.pdf")
        self.assertEqual(saved.pdf_bytes, b"first PDF")


if __name__ == "__main__":
    unittest.main()
