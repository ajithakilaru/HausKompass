import unittest
from datetime import UTC, date, datetime
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import pandas as pd
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant.analytics import (
    answer_records,
    answers_per_day,
    answers_since,
    check_rates,
    deadlines_by_month,
    since,
    token_usage,
    tool_usage,
)
from document_assistant.chat_records import ToolCallRecord
from document_assistant.conversation_store import Conversation
from document_assistant.rag_trace import RetrievalTrace, RetrievedPassage


def _answer(day: str, tools: list[str], **checks) -> dict:
    return {
        "role": "assistant",
        "content": "answer",
        "tool_calls": [ToolCallRecord(name, {}, "{}", name == "calculate_date") for name in tools],
        "retrieval": RetrievalTrace(
            "q", "m", 3, "x", [RetrievedPassage("#1", 0.6, True), RetrievedPassage("#2", 0.2, False)]
        ),
        "model": "anthropic/claude-haiku-5.5",
        "language": "tr",
        "answered_at": f"{day}T10:00:00+00:00",
        **checks,
    }


CONVERSATIONS = [
    Conversation(
        "c1",
        "library",
        "Question",
        "All saved documents",
        "2026-10-20T09:00:00+00:00",
        "2026-10-28T09:00:00+00:00",
        [
            {"role": "user", "content": "q"},
            _answer("2026-10-20", ["calculate_date", "look_up_household_rules"]),
            {"role": "user", "content": "q"},
            _answer("2026-10-28", ["calculate_date"], unverified_dates=["1.1.2027"], withheld=True),
        ],
    ),
    # Saved before answers had a time, model, or language.
    Conversation(
        "c2",
        "document",
        "Old",
        "brief.pdf",
        "2026-09-01T09:00:00+00:00",
        "2026-09-01T09:00:00+00:00",
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
    ),
]


class AnswerRecordTests(unittest.TestCase):
    def test_one_row_per_answer_with_tools_and_checks(self) -> None:
        answers = answer_records(CONVERSATIONS)

        self.assertEqual(len(answers), 3)
        first = answers.iloc[0]
        self.assertEqual(first["best_similarity"], 0.6)
        self.assertEqual(first["failed_tools"], 1)
        old = answers.iloc[2]
        self.assertEqual((old["model"], old["language"]), ("unknown", "unknown"))
        self.assertEqual(old["answered_at"], datetime(2026, 9, 1, 9, tzinfo=UTC))

    def test_period_counts_tools_and_rates(self) -> None:
        answers = answer_records(CONVERSATIONS)
        recent = answers_since(answers, since(10, datetime(2026, 10, 29, tzinfo=UTC)))

        self.assertEqual(len(recent), 2)
        self.assertEqual(answers_per_day(recent)["Answers"].tolist(), [1, 1])
        usage = tool_usage(recent)
        self.assertEqual(usage.iloc[0].to_dict(), {"Tool": "calculate_date", "Calls": 2})
        rates = check_rates(recent)
        self.assertEqual(rates["unverified_dates"], 0.5)
        self.assertEqual(rates["withheld"], 0.5)
        self.assertEqual(rates["missing_citation"], 0.0)
        self.assertIsNone(since(None))


class DeadlineTests(unittest.TestCase):
    def test_deadlines_are_grouped_by_month_and_status(self) -> None:
        class Event:
            def __init__(self, due: date, done: bool) -> None:
                self.due_date, self.done = due, done

        grouped = deadlines_by_month(
            [Event(date(2026, 11, 15), False), Event(date(2026, 11, 30), True), Event(date(2026, 11, 20), False)]
        )

        self.assertEqual(
            grouped.to_dict("records"),
            [
                {"Month": date(2026, 11, 1), "Status": "Done", "Deadlines": 1},
                {"Month": date(2026, 11, 1), "Status": "Open", "Deadlines": 2},
            ],
        )
        self.assertTrue(deadlines_by_month([]).empty)


class TokenUsageTests(unittest.TestCase):
    def test_tokens_and_cost_are_added_up_per_model(self) -> None:
        def answer(model: str, **usage) -> dict:
            return {"role": "assistant", "content": "a", "model": model, **usage}

        conversation = Conversation(
            "c",
            "library",
            "Question",
            "All saved documents",
            "2026-10-20T09:00:00+00:00",
            "2026-10-20T09:00:00+00:00",
            [
                answer("openai/gpt-4o-mini", input_tokens=1000, output_tokens=100, cost=0.001),
                answer("openai/gpt-4o-mini", input_tokens=500, output_tokens=50, cost=0.0005),
                # OpenRouter reported no cost for this answer.
                answer("anthropic/claude-haiku-5.5", input_tokens=2000, output_tokens=10, cost=None),
                # Saved before tokens were recorded.
                answer("google/gemini-2.5-flash"),
            ],
        )

        usage = token_usage(answer_records([conversation]))

        self.assertEqual(usage["Model"].tolist(), ["anthropic/claude-haiku-5.5", "openai/gpt-4o-mini"])
        mini = usage[usage["Model"] == "openai/gpt-4o-mini"].iloc[0]
        self.assertEqual((mini["Answers"], mini["Input tokens"], mini["Output tokens"]), (2, 1500, 150))
        self.assertAlmostEqual(mini["Cost"], 0.0015)
        self.assertTrue(pd.isna(usage.iloc[0]["Cost"]))
        self.assertTrue(token_usage(answer_records(CONVERSATIONS)).empty)


def _analytics_page() -> None:
    from unittest import mock

    from test_analytics import CONVERSATIONS

    from document_assistant import analytics_ui, evaluation_ui
    from document_assistant.evaluation_cases import CaseResult, EvaluationRun

    runs = [
        EvaluationRun(
            "new",
            "2026-10-29T10:00:00+00:00",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-mini",
            "e",
            [
                CaseResult("a", "q?", "tr", answer="ok", hit_rate=0.0, faithfulness=0.9),
                CaseResult("b", "q?", "en", answer="ok", hit_rate=1.0, faithfulness=1.0),
            ],
        ),
        EvaluationRun(
            "old",
            "2026-10-28T10:00:00+00:00",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-mini",
            "e",
            [CaseResult("a", "q?", "tr", hit_rate=0.0, faithfulness=0.5)],
        ),
    ]
    with (
        mock.patch.object(analytics_ui, "list_conversations", lambda: CONVERSATIONS),
        mock.patch.object(analytics_ui, "list_documents", list),
        mock.patch.object(analytics_ui, "list_calendar_events", list),
        mock.patch.object(evaluation_ui, "list_evaluation_runs", lambda: runs),
    ):
        analytics_ui.render_analytics_page(None, "e", "openai/gpt-4o-mini")


@slow
class AnalyticsPageTests(unittest.TestCase):
    def test_page_shows_usage_and_evaluation(self) -> None:
        app = AppTest.from_function(_analytics_page, default_timeout=30)
        app.session_state["analytics_period"] = "All time"
        app.run()

        self.assertEqual(len(app.exception), 0, app.exception)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Questions answered"], "3")
        self.assertEqual(metrics["Date warnings"], "33%")
        self.assertEqual(metrics["Faithfulness"], "0.95")
        # Questions per day, tools, models, languages, similarity.
        self.assertEqual(len(app.get("vega_lite_chart")), 5)
        # The weakest question is selected for a closer look.
        self.assertEqual(app.selectbox[1].value, "a")
        self.assertEqual(len(app.dataframe), 2)


def _stability_page() -> None:
    from unittest import mock

    from document_assistant import analytics_ui, evaluation_ui
    from document_assistant.evaluation_cases import CaseResult, EvaluationRun

    def run(run_id: str, created: str, flaky: float) -> EvaluationRun:
        return EvaluationRun(
            run_id,
            created,
            "openai/gpt-4o-mini",
            "anthropic/claude-haiku-5.5",
            "e",
            [
                CaseResult("steady", "q?", "en", answer="ok", answer_correctness=0.9),
                CaseResult("flaky", "q?", "en", answer="ok", answer_correctness=flaky),
            ],
        )

    runs = [
        run("3", "2026-11-23T12:00:00+00:00", 0.9),
        run("2", "2026-11-23T11:00:00+00:00", 0.1),
        run("1", "2026-11-23T10:00:00+00:00", 0.95),
    ]
    with (
        mock.patch.object(analytics_ui, "list_conversations", list),
        mock.patch.object(analytics_ui, "list_documents", list),
        mock.patch.object(analytics_ui, "list_calendar_events", list),
        mock.patch.object(evaluation_ui, "list_evaluation_runs", lambda: runs),
    ):
        analytics_ui.render_analytics_page(None, "e", "openai/gpt-4o-mini")


@slow
class StabilitySectionTests(unittest.TestCase):
    def test_repeated_runs_show_the_spread_and_the_questions_that_change(self) -> None:
        app = AppTest.from_function(_stability_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("Stability across runs", [header.value for header in app.subheader])
        captions = " ".join(caption.value for caption in app.caption)
        self.assertIn("3 runs of GPT-4o mini (OpenAI) on the same 2 questions", captions)
        self.assertIn("Right in every run: 1", captions)
        tables = [frame.value for frame in app.dataframe]
        changing = next(table for table in tables if "Question" in table.columns and "Right" in table.columns)
        self.assertEqual(changing["Question"].tolist(), ["flaky"])
        self.assertEqual(changing["Right"].tolist(), ["2 of 3"])


def _deletable_runs_page(directory: str, developer: bool) -> None:
    import os
    from pathlib import Path
    from unittest import mock

    import streamlit as st

    from document_assistant import analytics_ui, evaluation_ui
    from document_assistant.developer_access import MODE_KEY
    from document_assistant.evaluation_cases import CaseResult, EvaluationRun
    from document_assistant.evaluation_store import list_evaluation_runs, save_evaluation_run

    database_path = Path(directory) / "documents.db"
    if not st.session_state.get("seeded"):
        st.session_state.seeded = True
        for run_id, created in (("new", "2026-11-23T12:00:00+00:00"), ("old", "2026-11-22T12:00:00+00:00")):
            save_evaluation_run(
                EvaluationRun(
                    run_id,
                    created,
                    "openai/gpt-4o-mini",
                    "j",
                    "e",
                    [CaseResult("a", "q?", "en", answer="ok", faithfulness=0.9)],
                ),
                database_path,
            )
    st.session_state.setdefault(MODE_KEY, True)
    with (
        mock.patch.dict(os.environ, {} if developer else {"HAUSKOMPASS_DEVELOPER_EMAILS": ""}),
        mock.patch.object(analytics_ui, "list_conversations", list),
        mock.patch.object(analytics_ui, "list_documents", list),
        mock.patch.object(analytics_ui, "list_calendar_events", list),
        mock.patch.object(evaluation_ui, "list_evaluation_runs", lambda: list_evaluation_runs(database_path)),
    ):
        analytics_ui.render_analytics_page(None, "e", "openai/gpt-4o-mini")
    st.text("runs: " + ",".join(run.run_id for run in list_evaluation_runs(database_path)))


@slow
class DeleteRunTests(unittest.TestCase):
    def setUp(self) -> None:
        import os
        import tempfile
        from pathlib import Path

        from document_assistant import evaluation_ui
        from document_assistant.evaluation_store import delete_evaluation_run

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        database_path = Path(directory.name) / "documents.db"
        # Set for the whole test: a button's callback runs before the page.
        for patcher in (
            mock.patch.object(
                evaluation_ui,
                "delete_evaluation_run",
                lambda run_id: delete_evaluation_run(run_id, database_path),
            ),
            mock.patch.dict(os.environ, {"HAUSKOMPASS_DEVELOPER_EMAILS": "demo"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_developer_can_delete_a_run(self) -> None:
        app = AppTest.from_function(_deletable_runs_page, args=(self.directory, True), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.text[-1].value, "runs: new,old")

        next(button for button in app.button if button.label == "Delete this run").click().run()

        self.assertEqual(app.text[-1].value, "runs: old")

    def test_without_developer_rights_there_is_no_delete_button(self) -> None:
        app = AppTest.from_function(_deletable_runs_page, args=(self.directory, False), default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertNotIn("Delete this run", [button.label for button in app.button])


if __name__ == "__main__":
    unittest.main()
