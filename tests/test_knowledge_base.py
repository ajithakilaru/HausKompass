import json
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from test_document_search import RecordingEmbeddings

from document_assistant.chat_tools import build_chat_tools
from document_assistant.knowledge_base import (
    load_knowledge_sections,
    parse_knowledge_file,
    search_knowledge,
)
from document_assistant.pii_masking import PiiMasker

INSURANCE_NOTES = """# Insurance (Versicherung)

## Cancellation after a premium increase

After a Versicherung raises the premium, you may cancel within one month.

Sources: § 40 VVG

## Withdrawal

A new Versicherung can be withdrawn from within 14 days.

Sources: § 8 VVG
"""
RENTAL_NOTES = """# Rental (Miete)

## Rent increase

The Miete may rise by at most 20 % in three years.

Sources: § 558 BGB
"""


class ParseKnowledgeTests(unittest.TestCase):
    def test_each_section_becomes_one_note(self) -> None:
        sections = parse_knowledge_file(INSURANCE_NOTES)

        self.assertEqual(
            [(section.topic, section.title) for section in sections],
            [
                ("Insurance (Versicherung)", "Cancellation after a premium increase"),
                ("Insurance (Versicherung)", "Withdrawal"),
            ],
        )
        self.assertTrue(sections[0].body.endswith("Sources: § 40 VVG"))

    def test_a_file_without_a_topic_heading_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_knowledge_file("## Section\nText")

    def test_every_shipped_note_names_its_legal_source(self) -> None:
        sections = load_knowledge_sections()

        self.assertGreaterEqual(len(sections), 20)
        for section in sections:
            with self.subTest(section.title):
                self.assertRegex(section.body, re.compile(r"^Sources: §", re.MULTILINE))


class SearchKnowledgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.notes_directory = root / "notes"
        self.notes_directory.mkdir()
        (self.notes_directory / "insurance.md").write_text(INSURANCE_NOTES, "utf-8")
        (self.notes_directory / "rental.md").write_text(RENTAL_NOTES, "utf-8")
        self.database_path = root / "documents.db"
        self.embeddings = RecordingEmbeddings()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _search(self, query: str, limit: int = 1) -> list:
        return search_knowledge(
            self.embeddings,
            "test-model",
            PiiMasker(),
            query,
            limit,
            self.notes_directory,
            self.database_path,
        )

    def test_returns_the_best_matching_note(self) -> None:
        [section] = self._search("Miete erhöht")
        self.assertEqual(section.title, "Rent increase")

    def test_notes_are_embedded_once(self) -> None:
        self._search("Miete")
        self.assertEqual(len(self.embeddings.received), 3 + 1)

        self._search("Versicherung")
        # Only the second query is embedded; the notes come from the database.
        self.assertEqual(len(self.embeddings.received), 3 + 2)

    def test_an_edited_note_is_embedded_again(self) -> None:
        self._search("Miete")
        (self.notes_directory / "rental.md").write_text(
            RENTAL_NOTES.replace("20 %", "15 %"), "utf-8"
        )
        self._search("Miete")
        self.assertEqual(len(self.embeddings.received), 3 + 1 + 1 + 1)

    def test_queries_are_masked_before_embedding(self) -> None:
        self._search("Frau Laura Beispiel, IBAN DE89370400440532013000, Miete")
        self.assertNotIn("Laura", "".join(self.embeddings.received))
        self.assertNotIn("DE89370400440532013000", "".join(self.embeddings.received))

    def test_chat_tool_returns_notes_with_the_notice(self) -> None:
        tools = build_chat_tools(
            self.embeddings,
            "test-model",
            PiiMasker(),
            None,
            date(2026, 10, 28),
            self.database_path,
            self.notes_directory,
        )
        look_up = {chat_tool.name: chat_tool for chat_tool in tools}[
            "look_up_household_rules"
        ]

        result = json.loads(look_up.invoke({"query": "Versicherung kündigen"}))

        self.assertIn("not legal advice", result["notice"])
        self.assertEqual(
            result["notes"][0]["note"].split(" - ")[0], "Insurance (Versicherung)"
        )
        self.assertIn("Sources:", result["notes"][0]["text"])


if __name__ == "__main__":
    unittest.main()
