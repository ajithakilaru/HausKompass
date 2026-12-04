import tempfile
import unittest
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage, SystemMessage
from test_chat_tools import ScriptedChatModel
from test_document_search import RecordingEmbeddings

from document_assistant.help_ui import GUIDE_DIRECTORY, answer_guide_question
from document_assistant.knowledge_base import load_knowledge_sections
from document_assistant.pii_masking import PiiMasker

GUIDE = """# Guide

## Calendar and reminders

Tick the deadlines and press the button to add them to the calendar.

## Privacy and personal data

Personal data is masked before anything is sent.
"""


class GuideContentTests(unittest.TestCase):
    def test_the_shipped_guide_covers_every_page(self) -> None:
        text = " ".join(section.body for section in load_knowledge_sections(GUIDE_DIRECTORY))
        for page in ["Documents", "Calendar", "Conversations", "Analytics", "Reference notes"]:
            with self.subTest(page):
                self.assertIn(page, text)


class AnswerGuideQuestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.guide_directory = root / "guide"
        self.guide_directory.mkdir()
        (self.guide_directory / "guide.md").write_text(GUIDE, "utf-8")
        self.database_path = root / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_answers_from_guide_sections_with_the_question_masked(self) -> None:
        model = ScriptedChatModel(AIMessage(content="Tick them. (Guide: Calendar)"))
        embeddings = RecordingEmbeddings()

        text, sections = answer_guide_question(
            model,
            embeddings,
            "test-model",
            PiiMasker(),
            "Frau Laura Beispiel asks: how do I add a deadline?",
            [],
            self.guide_directory,
            self.database_path,
        )

        self.assertEqual(text, "Tick them. (Guide: Calendar)")
        self.assertEqual(
            {section.title for section in sections},
            {"Calendar and reminders", "Privacy and personal data"},
        )
        sent = model.received[0]
        self.assertIsInstance(sent[0], SystemMessage)
        # The guide sections are data, in a message of their own.
        self.assertNotIn("Calendar and reminders", sent[0].content)
        self.assertIn("<guide>\n## ", sent[-2].content)
        self.assertIn("Calendar and reminders", sent[-2].content)
        self.assertNotIn("Laura", sent[-1].content)
        self.assertNotIn("Laura", "".join(embeddings.received))


if __name__ == "__main__":
    unittest.main()
