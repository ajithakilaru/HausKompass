import logging
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from test_chat_tools import ScriptedChatModel

from document_assistant.ai_events import (
    ALERT_MINIMUM_ERRORS,
    ALERT_VARIABLE,
    ANSWER_FAILED,
    GRADER_FALLBACK,
    LIMIT_HIT,
    TOOL_FAILED,
    alert_due,
    alert_rate,
    counting_events,
    error_rates,
    errors_today,
    event_counts,
    note_event,
    record_event,
)
from document_assistant.app_log import logger
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.usage_limit import record_requests

TODAY = date(2026, 11, 29)


class LoggedEvents(logging.Handler):
    """Collects what is logged, as the fields of each entry."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.entries.append({"level": record.levelname, **record.fields})


class EventTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"
        self.logged = LoggedEvents()
        logger.addHandler(self.logged)
        self.addCleanup(logger.removeHandler, self.logged)
        level = logger.level
        logger.setLevel(logging.INFO)
        self.addCleanup(logger.setLevel, level)

    def _events(self, name: str) -> list[dict]:
        return [entry for entry in self.logged.entries if entry["event"] == name]

    def test_events_are_counted_per_day_next_to_the_days_requests(self) -> None:
        record_requests("question", 10, self.database_path, TODAY)
        for event in (TOOL_FAILED, TOOL_FAILED, GRADER_FALLBACK, LIMIT_HIT):
            record_event(event, self.database_path, TODAY)
        record_event(ANSWER_FAILED, self.database_path, date(2026, 11, 1))

        counts = event_counts(self.database_path, start=date(2026, 11, 20))

        self.assertEqual(
            [tuple(row) for row in counts.itertuples(index=False)],
            [
                ("2026-11-29", GRADER_FALLBACK, 1, 10),
                ("2026-11-29", LIMIT_HIT, 1, 10),
                ("2026-11-29", TOOL_FAILED, 2, 10),
            ],
        )
        rates = error_rates(counts)
        # A request stopped by the limit is counted, but is not an error.
        self.assertEqual(
            dict(zip(rates["Event"], rates["Rate"], strict=True)),
            {GRADER_FALLBACK: 0.1, TOOL_FAILED: 0.2},
        )
        self.assertEqual(errors_today(self.database_path, TODAY), (3, 10))
        self.assertEqual(len(event_counts(self.database_path)), 4)

    def test_an_alert_is_logged_once_when_the_error_rate_passes_the_threshold(self) -> None:
        record_requests("question", 20, self.database_path, TODAY)
        with mock.patch.dict(os.environ, {ALERT_VARIABLE: "0.25"}):
            for _ in range(ALERT_MINIMUM_ERRORS + 2):
                record_event(TOOL_FAILED, self.database_path, TODAY)
            # A request stopped by the limit raises no alert.
            record_event(LIMIT_HIT, self.database_path, TODAY)

        # The fifth error of twenty requests reaches 25 %.
        [alert] = self._events("alert")
        self.assertEqual(
            (alert["level"], alert["errors"], alert["requests"], alert["rate"], alert["threshold"]),
            ("ERROR", 5, 20, 0.25, 0.25),
        )

    def test_the_threshold_comes_from_the_settings(self) -> None:
        with mock.patch.dict(os.environ, {ALERT_VARIABLE: "0.5"}):
            self.assertEqual(alert_rate(), 0.5)
            self.assertTrue(alert_due(5, 10))
            self.assertFalse(alert_due(4, 10))
            # A few failures on a quiet day are no alert.
            self.assertFalse(alert_due(ALERT_MINIMUM_ERRORS - 1, 1))
        with mock.patch.dict(os.environ, {ALERT_VARIABLE: "0"}):
            self.assertIsNone(alert_rate())
            self.assertFalse(alert_due(50, 50))
        with mock.patch.dict(os.environ, {ALERT_VARIABLE: "often"}):
            self.assertEqual(alert_rate(), 0.2)

    def test_an_event_is_only_counted_for_an_account(self) -> None:
        note_event(TOOL_FAILED, node="tools", tool="calculate_date")
        self.assertFalse(self.database_path.exists())

        with counting_events(self.database_path):
            note_event(TOOL_FAILED, node="tools", tool="calculate_date")

        self.assertEqual(event_counts(self.database_path)["Count"].tolist(), [1])
        # Both are in the log, with what a monitoring tool filters by.
        self.assertEqual(
            self._events(TOOL_FAILED),
            [
                {
                    "level": "WARNING",
                    "event": TOOL_FAILED,
                    "node": "tools",
                    "tool": "calculate_date",
                }
            ]
            * 2,
        )

    def test_the_answer_graph_reports_a_failed_tool_and_a_skipped_grading(self) -> None:
        @tool
        def list_due_dates(from_date: str) -> str:
            """List due dates."""
            return {}["due_dates"]

        def failing_grader(request):
            raise ValueError("The grader's reply could not be read.")

        model = ScriptedChatModel(
            AIMessage(
                content="",
                tool_calls=[{"name": "list_due_dates", "args": {"from_date": "2026-11-01"}, "id": "c1"}],
            ),
            AIMessage(content="I could not read the saved dates."),
        )
        context = ChatContext(
            model,
            [list_due_dates],
            lambda: Retrieved(["[Page 1]\nBrief"]),
            TODAY,
            grader=failing_grader,
        )

        with counting_events(self.database_path):
            answer = answer_question(context, [HumanMessage(content="What is due?")])

        self.assertEqual(answer.text, "I could not read the saved dates.")
        counts = event_counts(self.database_path)
        self.assertEqual(
            dict(zip(counts["Event"], counts["Count"], strict=True)),
            {GRADER_FALLBACK: 1, TOOL_FAILED: 1},
        )
        [fallback] = self._events(GRADER_FALLBACK)
        self.assertEqual((fallback["node"], fallback["error_type"]), ("grade", "ValueError"))
        # The grader's message is not logged: it may quote a letter.
        self.assertNotIn("could not be read", str(self.logged.entries))


if __name__ == "__main__":
    unittest.main()
