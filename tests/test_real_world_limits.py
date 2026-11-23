"""Scanned and protected PDFs, the daily AI-request limit, and the key file."""

import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from streamlit.testing.v1 import AppTest

from document_assistant import database, pdf_reader
from document_assistant.pdf_reader import (
    PdfDocumentError,
    PdfPasswordError,
    extract_pdf_text,
    pdf_needs_password,
    unlock_pdf,
)
from document_assistant.usage_limit import (
    DEFAULT_DAILY_LIMIT,
    LIMIT_VARIABLE,
    daily_limit,
    record_requests,
    requests_today,
)


def _text_pdf(text: str = "Rechnung 184,60 EUR") -> pymupdf.Document:
    document = pymupdf.open()
    document.new_page().insert_text((72, 100), text, fontsize=14)
    return document


def _scanned_pdf(text: str = "Rechnung Nummer 4711") -> bytes:
    """A PDF whose only page is a picture of text, as a scanner makes it."""
    with _text_pdf(text) as source:
        picture = source[0].get_pixmap(dpi=150)
    scan = pymupdf.open()
    page = scan.new_page(width=picture.width, height=picture.height)
    page.insert_image(page.rect, pixmap=picture)
    return scan.tobytes()


class ScannedPdfTests(unittest.TestCase):
    def setUp(self) -> None:
        pdf_reader._ocr_cache.clear()

    def test_a_scanned_page_is_read_with_local_text_recognition(self) -> None:
        scan = _scanned_pdf()
        # The page has no selectable text.
        with pymupdf.open(stream=scan, filetype="pdf") as document:
            self.assertEqual(document[0].get_text().strip(), "")

        text = extract_pdf_text(scan)

        self.assertTrue(text.startswith("[Page 1]\n"))
        self.assertIn("4711", text)

    def test_a_scan_is_recognised_once(self) -> None:
        scan = _scanned_pdf()
        with mock.patch.object(
            pdf_reader, "read_image_text", return_value="Seite"
        ) as recognise:
            self.assertEqual(extract_pdf_text(scan), extract_pdf_text(scan))

        self.assertEqual(recognise.call_count, 1)

    def test_only_a_limited_number_of_scanned_pages_is_read(self) -> None:
        document = pymupdf.open()
        for _ in range(pdf_reader.MAX_OCR_PAGES + 3):
            document.new_page()
        with mock.patch.object(
            pdf_reader, "read_image_text", return_value="Seite"
        ) as recognise:
            text = extract_pdf_text(document.tobytes())

        self.assertEqual(recognise.call_count, pdf_reader.MAX_OCR_PAGES)
        self.assertEqual(text.count("[Page "), pdf_reader.MAX_OCR_PAGES)

    def test_a_pdf_with_nothing_readable_is_refused(self) -> None:
        document = pymupdf.open()
        document.new_page()
        with self.assertRaisesRegex(PdfDocumentError, "No readable text"):
            extract_pdf_text(document.tobytes())


def _protected_pdf() -> bytes:
    with _text_pdf() as document:
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="geheim", owner_pw="owner"
        )


class ProtectedPdfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.protected = _protected_pdf()

    def test_a_protected_pdf_asks_for_its_password(self) -> None:
        self.assertTrue(pdf_needs_password(self.protected))
        with _text_pdf() as document:
            self.assertFalse(pdf_needs_password(document.tobytes()))
        self.assertFalse(pdf_needs_password(b"not a pdf"))
        with self.assertRaises(PdfPasswordError):
            extract_pdf_text(self.protected)

    def test_the_right_password_gives_a_readable_copy(self) -> None:
        with self.assertRaises(PdfPasswordError):
            unlock_pdf(self.protected, "falsch")

        unlocked = unlock_pdf(self.protected, "geheim")

        self.assertFalse(pdf_needs_password(unlocked))
        self.assertIn("184,60 EUR", extract_pdf_text(unlocked))


def _password_page(pdf_hex: str) -> None:
    import streamlit as st

    from document_assistant.pdf_reader import extract_pdf_text
    from document_assistant.pdf_unlock_ui import unlocked_pdf

    st.text(extract_pdf_text(unlocked_pdf(bytes.fromhex(pdf_hex), "test")))


class PasswordPageTests(unittest.TestCase):
    def test_the_page_waits_for_the_right_password(self) -> None:
        app = AppTest.from_function(
            _password_page, args=(_protected_pdf().hex(),), default_timeout=30
        ).run()
        # Nothing is read before a password is entered.
        self.assertEqual(len(app.text), 0)
        self.assertIn("password-protected", app.text_input[0].label)

        app.text_input[0].set_value("falsch").run()
        self.assertEqual(app.error[0].value, "That password does not open this PDF.")
        self.assertEqual(len(app.text), 0)

        app.text_input[0].set_value("geheim").run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("184,60 EUR", app.text[0].value)


def _limited_page(database_path: str) -> None:
    from pathlib import Path

    import streamlit as st

    from document_assistant.usage_limit import use_ai_requests

    allowed = use_ai_requests("question", database_path=Path(database_path))
    st.text(f"allowed: {allowed}")


class DailyLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.database_path = Path(self.directory.name) / "documents.db"

    def test_requests_are_counted_per_day(self) -> None:
        yesterday, today = date(2026, 11, 21), date(2026, 11, 22)
        record_requests("question", 2, self.database_path, yesterday)
        record_requests("question", 1, self.database_path, today)
        record_requests("document", 3, self.database_path, today)

        self.assertEqual(requests_today(self.database_path, today), 4)
        self.assertEqual(requests_today(self.database_path, yesterday), 2)

    def test_the_limit_comes_from_the_settings(self) -> None:
        with mock.patch.dict(os.environ, {LIMIT_VARIABLE: "50"}):
            self.assertEqual(daily_limit(), 50)
        with mock.patch.dict(os.environ, {LIMIT_VARIABLE: "0"}):
            self.assertIsNone(daily_limit())
        with mock.patch.dict(os.environ, {LIMIT_VARIABLE: "many"}):
            self.assertEqual(daily_limit(), DEFAULT_DAILY_LIMIT)
        with mock.patch.dict(os.environ):
            os.environ.pop(LIMIT_VARIABLE, None)
            self.assertEqual(daily_limit(), DEFAULT_DAILY_LIMIT)

    def test_a_request_over_the_limit_is_refused_and_not_counted(self) -> None:
        with mock.patch.dict(os.environ, {LIMIT_VARIABLE: "2"}):
            app = AppTest.from_function(
                _limited_page, args=(str(self.database_path),), default_timeout=30
            )
            self.assertEqual(app.run().text[0].value, "allowed: True")
            self.assertEqual(app.run().text[0].value, "allowed: True")

            app.run()

            self.assertEqual(app.text[0].value, "allowed: False")
            self.assertIn("limit of 2 AI requests", app.warning[0].value)
            self.assertEqual(requests_today(self.database_path), 2)

    def test_without_a_limit_every_request_is_allowed(self) -> None:
        with mock.patch.dict(os.environ, {LIMIT_VARIABLE: "0"}):
            app = AppTest.from_function(
                _limited_page, args=(str(self.database_path),), default_timeout=30
            )
            for _ in range(3):
                self.assertEqual(app.run().text[0].value, "allowed: True")
            self.assertEqual(len(app.warning), 0)


class KeyFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.key_file = Path(self.directory.name) / "database.key"
        self.key = database.generate_key()

    def _key_from_file(self) -> str:
        variables = {database.KEY_FILE_VARIABLE: str(self.key_file)}
        with mock.patch.dict(os.environ, variables):
            # The file is used, not the key in the environment.
            os.environ[database.KEY_VARIABLE] = database.generate_key()
            return database.database_key()

    def test_the_key_can_be_kept_in_a_file_outside_the_project(self) -> None:
        self.key_file.write_text(self.key + "\n", encoding="utf-8")
        self.assertEqual(self._key_from_file(), self.key)

        # The line that the key generator prints is accepted as it is.
        self.key_file.write_text(
            f"{database.KEY_VARIABLE}={self.key}\n", encoding="utf-8"
        )
        self.assertEqual(self._key_from_file(), self.key)

    def test_a_missing_or_wrong_key_file_stops_the_app(self) -> None:
        with self.assertRaisesRegex(database.DatabaseKeyError, "cannot be read"):
            self._key_from_file()
        self.key_file.write_text("not a key", encoding="utf-8")
        with self.assertRaisesRegex(database.DatabaseKeyError, "64 hexadecimal"):
            self._key_from_file()


if __name__ == "__main__":
    unittest.main()
