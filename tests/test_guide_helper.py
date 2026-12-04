"""The guide in the sidebar of every page, and the first steps of an account."""

import tempfile
import unittest

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant.help_ui import (
    EXAMPLE_QUESTIONS,
    GUIDE_DIRECTORY,
    PAGE_QUESTIONS,
)
from document_assistant.knowledge_base import load_knowledge_sections


def _helper(page: str, with_model: bool = True) -> None:
    """The sidebar guide of one page, with a scripted answer."""
    from unittest import mock

    import streamlit as st

    from document_assistant import help_ui

    def answer(model, embeddings, embedding_model, pii_masker, question, history, **_):
        st.session_state.asked = question
        return f"Answer to: {question}", []

    with (
        mock.patch.object(help_ui, "answer_guide_question", answer),
        mock.patch.object(help_ui, "use_ai_requests", lambda kind: True),
        mock.patch.object(help_ui, "learn_saved_document_values", lambda *_: None),
    ):
        help_ui.render_guide_helper(
            object() if with_model else None,
            object() if with_model else None,
            "test-model",
            page,
        )


def _first_steps(directory: str, saved: bool, deadline: bool, asked: bool) -> None:
    from datetime import date
    from pathlib import Path
    from unittest import mock

    from document_assistant import document_store
    from document_assistant.calendar_store import NewCalendarEvent, add_calendar_events
    from document_assistant.conversation_store import save_conversation
    from document_assistant.document_store import save_document, set_user_id_provider
    from document_assistant.first_steps_ui import render_first_steps

    with mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory) / "users"):
        set_user_id_provider(lambda: "issuer|test")
        try:
            if saved:
                save_document("doc", "strom.pdf", "Energy", "Summary", b"%PDF-1")
            if deadline:
                add_calendar_events([NewCalendarEvent("doc", "strom.pdf", date(2026, 12, 1), "Pay", 1, 7)])
            if asked:
                save_conversation("conversation", "library", "Saved documents", [])
            render_first_steps()
        finally:
            set_user_id_provider(None)


@slow
class GuideHelperTests(unittest.TestCase):
    def test_every_page_question_is_one_the_guide_can_answer(self) -> None:
        guide = " ".join(f"{section.title} {section.body}" for section in load_knowledge_sections(GUIDE_DIRECTORY))
        for words in [
            "Key data",
            "Form assistant",
            "Tax deductions",
            "Proof still needed",
            "Workflow",
            "Reference notes",
            "Analytics",
            "reminder",
        ]:
            with self.subTest(words):
                self.assertIn(words, guide)

    def test_the_examples_are_about_the_open_page(self) -> None:
        app = AppTest.from_function(_helper, args=("tax",), default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.sidebar.expander[0].label, "Ask the guide")
        self.assertEqual(app.sidebar.pills[0].options, PAGE_QUESTIONS["tax"])

        # A page without its own questions gets the general ones.
        app = AppTest.from_function(_helper, args=("elsewhere",), default_timeout=30).run()
        self.assertEqual(app.sidebar.pills[0].options, EXAMPLE_QUESTIONS[:2])

    def test_an_example_is_asked_and_answered_in_the_sidebar(self) -> None:
        app = AppTest.from_function(_helper, args=("tax",), default_timeout=30).run()

        app.sidebar.pills[0].set_value(PAGE_QUESTIONS["tax"][0]).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.session_state["asked"], "How do I find tax deductions?")
        shown = [element.value for element in app.sidebar.markdown]
        self.assertIn("How do I find tax deductions?", shown)
        self.assertIn("Answer to: How do I find tax deductions?", shown)
        # The example is asked once, not again on the next rerun.
        self.assertEqual(len(app.session_state["help_messages"]), 2)
        app.run()
        self.assertEqual(len(app.session_state["help_messages"]), 2)

    def test_a_typed_question_is_answered_and_only_the_last_one_is_shown(self) -> None:
        app = AppTest.from_function(_helper, args=("calendar",), default_timeout=30).run()

        app.sidebar.chat_input[0].set_value("First question").run()
        app.sidebar.chat_input[0].set_value("Second question").run()

        shown = [element.value for element in app.sidebar.markdown]
        self.assertIn("Answer to: Second question", shown)
        self.assertNotIn("Answer to: First question", shown)
        self.assertEqual(len(app.session_state["help_messages"]), 4)
        captions = [caption.value for caption in app.sidebar.caption]
        self.assertIn("The Help page shows the whole conversation.", captions)

    def test_without_an_api_key_the_helper_says_what_is_missing(self) -> None:
        app = AppTest.from_function(_helper, args=("documents", False), default_timeout=30).run()

        self.assertIn("OpenRouter API key", app.sidebar.info[0].value)
        self.assertEqual(len(app.sidebar.chat_input), 0)


@slow
class FirstStepsTests(unittest.TestCase):
    def _app(self, saved: bool, deadline: bool, asked: bool) -> AppTest:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = AppTest.from_function(
            _first_steps,
            args=(directory.name, saved, deadline, asked),
            default_timeout=30,
        ).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_a_new_account_sees_all_steps_open(self) -> None:
        app = self._app(False, False, False)

        self.assertEqual(app.expander[0].label, "First steps (0 of 3 done)")
        steps = " ".join(element.value for element in app.markdown)
        self.assertIn("**Save a letter**", steps)
        self.assertIn("“Yes, save it”", steps)

    def test_steps_are_ticked_off_from_the_account_s_data(self) -> None:
        app = self._app(True, True, False)

        self.assertEqual(app.expander[0].label, "First steps (2 of 3 done)")
        steps = " ".join(element.value for element in app.markdown)
        self.assertIn("~~Save a letter~~", steps)
        self.assertIn("~~Put a deadline in your calendar~~", steps)
        self.assertIn("**Ask a question**", steps)

    def test_the_list_disappears_once_everything_is_done(self) -> None:
        app = self._app(True, True, True)

        self.assertEqual(len(app.expander), 0)


if __name__ == "__main__":
    unittest.main()
