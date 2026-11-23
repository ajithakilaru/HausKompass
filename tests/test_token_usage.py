"""Tokens and cost of the model calls: counted, saved, and shown."""

import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
import developer_mode
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from document_assistant.token_usage import (
    ModelCall,
    Usage,
    UsageTracker,
    format_cost,
    markdown_cost,
    record_model_calls,
    total,
    usage_by,
    usage_of,
    usage_records,
)


def _answer(input_tokens: int, output_tokens: int, cost: float | None) -> AIMessage:
    return AIMessage(
        content="OK",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        response_metadata={
            "model_name": "openai/gpt-4o-mini",
            "token_usage": {} if cost is None else {"cost": cost},
        },
    )


class UsageTrackerTests(unittest.TestCase):
    def test_every_call_of_a_model_is_noted_with_its_kind_of_work(self) -> None:
        tracker = UsageTracker()
        model = FakeMessagesListChatModel(
            responses=[_answer(1000, 50, 0.0004), _answer(200, 10, None)],
            callbacks=[tracker],
        )

        tracker.kind = "document"
        model.invoke("Summarize this.")
        tracker.kind = "question"
        # A copy of the model, as exact() makes one, is counted as well.
        model.model_copy().invoke("When is it due?")

        self.assertTrue(tracker.pending())
        self.assertEqual(
            tracker.take(),
            [
                ModelCall("document", "openai/gpt-4o-mini", 1000, 50, 0.0004),
                ModelCall("question", "openai/gpt-4o-mini", 200, 10, None),
            ],
        )
        # Taken calls are handed over once.
        self.assertFalse(tracker.pending())
        self.assertEqual(tracker.take(), [])

    def test_an_answer_without_usage_is_not_counted(self) -> None:
        tracker = UsageTracker()
        model = FakeMessagesListChatModel(
            responses=[AIMessage(content="OK")], callbacks=[tracker]
        )

        model.invoke("Hello")

        self.assertEqual(tracker.take(), [])

    def test_sums_keep_track_of_calls_without_a_cost(self) -> None:
        used = usage_of(
            [
                ModelCall("question", "a", 1000, 50, 0.0004),
                ModelCall("question", "a", 200, 10, None),
            ]
        )

        self.assertEqual(used, Usage(2, 1200, 60, 0.0004, 1))
        self.assertEqual(used.tokens, 1260)
        self.assertEqual(total([used, used]).calls, 4)

    def test_costs_keep_the_digits_that_matter(self) -> None:
        self.assertEqual(format_cost(0), "$0.0000")
        self.assertEqual(format_cost(0.00000255), "< $0.0001")
        self.assertEqual(format_cost(0.00094), "$0.0009")
        self.assertEqual(format_cost(0.1234), "$0.1234")
        self.assertEqual(format_cost(1234.5), "$1,234.50")
        # In Markdown, two dollar signs would start a formula.
        self.assertEqual(markdown_cost(0.1234), chr(92) + "$0.1234")


class UsageStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def test_calls_are_added_up_per_day_kind_and_model(self) -> None:
        monday, tuesday = date(2026, 11, 16), date(2026, 11, 17)
        record_model_calls(
            [
                ModelCall("question", "openai/gpt-4o-mini", 1000, 50, 0.0004),
                ModelCall("question", "openai/gpt-4o-mini", 500, 20, None),
                ModelCall("document", "anthropic/claude-haiku-5.5", 3000, 400, 0.002),
            ],
            self.database_path,
            monday,
        )
        record_model_calls(
            [ModelCall("question", "openai/gpt-4o-mini", 100, 5, 0.0001)],
            self.database_path,
            tuesday,
        )

        records = usage_records(database_path=self.database_path)

        self.assertEqual(
            [(record.day, record.kind, record.usage.calls) for record in records],
            [(monday, "document", 1), (monday, "question", 2), (tuesday, "question", 1)],
        )
        self.assertEqual(records[1].usage, Usage(2, 1500, 70, 0.0004, 1))
        # Most expensive first.
        by_kind = usage_by(records, "kind")
        self.assertEqual(list(by_kind), ["document", "question"])
        self.assertAlmostEqual(by_kind["question"].cost, 0.0005)
        self.assertEqual(
            list(usage_by(records, "model")),
            ["anthropic/claude-haiku-5.5", "openai/gpt-4o-mini"],
        )
        # Only the days of a period.
        self.assertEqual(
            [record.day for record in usage_records(tuesday, self.database_path)],
            [tuesday],
        )

    def test_nothing_to_record_changes_nothing(self) -> None:
        record_model_calls([], self.database_path)

        self.assertEqual(usage_records(database_path=self.database_path), [])


def _sidebar(directory: str, calls: list[tuple]) -> None:
    from pathlib import Path
    from unittest import mock

    import streamlit as st

    from document_assistant import document_store
    from document_assistant.document_store import set_user_id_provider
    from document_assistant.token_usage import ModelCall, usage_records
    from document_assistant.usage_limit import use_ai_requests
    from document_assistant.usage_ui import render_usage, usage_tracker

    with mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory) / "users"):
        set_user_id_provider(lambda: "issuer|test")
        try:
            panel = st.sidebar.empty()
            render_usage(panel)
            if st.button("Work"):
                # A page announces its work, then the model is called.
                use_ai_requests("form")
                tracker = usage_tracker()
                tracker._calls.extend(ModelCall(tracker.kind, *call) for call in calls)
                render_usage(panel)
            st.session_state.saved = [
                (record.kind, record.usage.calls) for record in usage_records()
            ]
        finally:
            set_user_id_provider(None)


class UsageSidebarTests(unittest.TestCase):
    def _app(self, calls: list[tuple]) -> AppTest:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        app = AppTest.from_function(
            _sidebar, args=(directory.name, calls), default_timeout=30
        ).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _figures(self, app: AppTest) -> str:
        # Dollar signs are escaped for Markdown.
        return " ".join(caption.value for caption in app.sidebar.caption).replace(
            chr(92) + "$", "$"
        )

    def test_a_new_session_starts_at_zero(self) -> None:
        app = self._app([])

        self.assertIn("Tokens and cost", app.sidebar.markdown[0].value)
        figures = self._figures(app)
        self.assertIn("This session: 0 tokens · $0.0000", figures)
        self.assertIn("Today: 0 tokens · $0.0000", figures)
        self.assertNotIn("Last request", figures)

    def test_work_is_shown_at_once_and_saved_for_the_account(self) -> None:
        app = self._app(
            [("openai/gpt-4o-mini", 3000, 200, 0.0012), ("openai/gpt-4o-mini", 800, 100, 0.0005)]
        )

        app.button[0].click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        figures = self._figures(app)
        self.assertIn("Last request (Form assistant): 4,100 tokens · $0.0017", figures)
        self.assertIn("This session: 4,100 tokens · $0.0017", figures)
        self.assertIn("Today: 4,100 tokens · $0.0017", figures)
        self.assertEqual(app.session_state["saved"], [("form", 2)])

        # A second request adds to the session and the day.
        app.button[0].click().run()
        figures = self._figures(app)
        self.assertIn("Last request (Form assistant): 4,100 tokens", figures)
        self.assertIn("This session: 8,200 tokens · $0.0034", figures)
        self.assertEqual(app.session_state["saved"], [("form", 4)])

    def test_a_missing_cost_is_pointed_out(self) -> None:
        app = self._app([("openai/gpt-4o-mini", 100, 10, None)])

        app.button[0].click().run()

        self.assertIn(
            "The cost of 1 call(s) was not reported and is missing from the sum.",
            self._figures(app),
        )


def _answer_message(message: dict) -> None:
    from document_assistant.chat_message_ui import render_message
    from document_assistant.pii_masking import PiiMasker

    render_message(message, PiiMasker())


class AnswerUsageTests(unittest.TestCase):
    def setUp(self) -> None:
        # Tokens and cost under an answer are shown in developer mode.
        developer_mode.switch_on(self)

    def _caption(self, **usage) -> str:
        message = {
            "role": "assistant",
            "content": "It is due on 30.11.2026.",
            "model": "openai/gpt-4o-mini",
            **usage,
        }
        app = AppTest.from_function(_answer_message, args=(message,), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app.caption[0].value.replace(chr(92) + "$", "$")

    def test_an_answer_shows_its_tokens_and_cost(self) -> None:
        self.assertEqual(
            self._caption(input_tokens=1900, output_tokens=50, cost=0.0009),
            "Answered by GPT-4o mini (OpenAI) · 1,900 tokens in, 50 out · $0.0009",
        )

    def test_an_answer_without_a_reported_cost_shows_its_tokens(self) -> None:
        self.assertEqual(
            self._caption(input_tokens=1900, output_tokens=50, cost=None),
            "Answered by GPT-4o mini (OpenAI) · 1,900 tokens in, 50 out",
        )

    def test_an_older_answer_without_tokens_shows_only_the_model(self) -> None:
        self.assertEqual(self._caption(), "Answered by GPT-4o mini (OpenAI)")


if __name__ == "__main__":
    unittest.main()
