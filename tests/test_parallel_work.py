import contextvars
import threading
import unittest

from speed import slow
from streamlit.testing.v1 import AppTest

# Loaded here, so that the first page run below does not spend its time on it.
import document_assistant.documents_ui  # noqa: F401
from document_assistant.parallel_work import run_together

ACCOUNT = contextvars.ContextVar("account", default="nobody")


class RunTogetherTests(unittest.TestCase):
    def test_the_tasks_run_at_the_same_time(self) -> None:
        # Each task waits until all three have started: one after another,
        # none of them would ever get past the barrier.
        barrier = threading.Barrier(3, timeout=10)

        def task(value: int):
            def run() -> int:
                barrier.wait()
                return value

            return run

        results, errors = run_together({"a": task(1), "b": task(2), "c": task(3)})

        self.assertEqual(results, {"a": 1, "b": 2, "c": 3})
        self.assertEqual(errors, {})

    def test_a_failing_task_does_not_stop_the_others(self) -> None:
        def fail() -> None:
            raise KeyError("missing")

        results, errors = run_together({"good": lambda: "done", "bad": fail})

        self.assertEqual(results, {"good": "done"})
        self.assertEqual(list(errors), ["bad"])
        self.assertIsInstance(errors["bad"], KeyError)

    def test_a_task_that_returns_nothing_still_counts_as_done(self) -> None:
        results, errors = run_together({"a": lambda: None, "b": lambda: None})

        self.assertEqual(results, {"a": None, "b": None})
        self.assertEqual(errors, {})

    def test_every_task_sees_the_callers_context_and_cannot_change_it(self) -> None:
        def task() -> str:
            seen = ACCOUNT.get()
            ACCOUNT.set("changed by the task")
            return seen

        token = ACCOUNT.set("account-1")
        try:
            results, _ = run_together({"a": task, "b": task})
            self.assertEqual(results, {"a": "account-1", "b": "account-1"})
            self.assertEqual(ACCOUNT.get(), "account-1")
        finally:
            ACCOUNT.reset(token)

    def test_a_single_task_runs_where_it_was_called(self) -> None:
        results, _ = run_together({"only": threading.get_ident})

        self.assertEqual(results, {"only": threading.get_ident()})

    def test_nothing_to_do(self) -> None:
        self.assertEqual(run_together({}), ({}, {}))


def _analysis_app(failing: str) -> None:
    """Analyse an upload with stand-ins for the three model requests."""
    import threading
    from types import SimpleNamespace
    from unittest import mock

    import httpx
    import streamlit as st
    from openai import APIConnectionError

    from document_assistant import documents_ui
    from document_assistant.pii_masking import PiiMasker

    state = st.session_state
    state.setdefault("document_text", "[Page 1]\nRechnung")
    state.setdefault("pii_masker", PiiMasker())
    state.setdefault("document_summary", None)
    state.setdefault("calls", [])
    # Passed only if the three requests are on their way at the same time.
    barrier = threading.Barrier(1 if state["calls"] else 3, timeout=10)
    calls: list[str] = []

    def stand_in(name: str, value):
        def run(*_args):
            calls.append(name)
            barrier.wait()
            if name == failing:
                raise APIConnectionError(request=httpx.Request("POST", "https://example.org"))
            return value

        return run

    details = SimpleNamespace(recipient_name="[NAME_1]")
    with (
        mock.patch.object(documents_ui, "summarize_document", stand_in("summary", "A bill.")),
        mock.patch.object(documents_ui, "extract_document_details", stand_in("details", details)),
        mock.patch.object(documents_ui, "verify_extraction", lambda extraction, _text: (extraction, 2)),
        mock.patch.object(documents_ui, "unmask_extraction", lambda extraction, _masker: extraction),
        mock.patch.object(documents_ui, "suggest_document_category", stand_in("category", "Invoice")),
    ):
        try:
            documents_ui._analyze_document(None, "en")
        finally:
            state["calls"] = state["calls"] + [sorted(calls)]


@slow
class AnalyzeDocumentTests(unittest.TestCase):
    def _app(self, failing: str = "") -> AppTest:
        return AppTest.from_function(_analysis_app, args=(failing,), default_timeout=30).run()

    def test_summary_details_and_category_are_made_together_and_once(self) -> None:
        app = self._app()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.session_state["document_summary"], "A bill.")
        self.assertEqual(app.session_state["document_category"], "Invoice")
        self.assertEqual(app.session_state["document_extraction"].recipient_name, "[NAME_1]")
        self.assertEqual(app.session_state["document_removed_quotes"], 2)
        # A rerun has nothing left to ask the model.
        app.run()
        self.assertEqual(app.session_state["calls"], [["category", "details", "summary"], []])

    def test_a_failed_summary_keeps_what_the_other_requests_found(self) -> None:
        app = self._app("summary")

        self.assertIsNone(app.session_state["document_summary"])
        self.assertEqual(app.session_state["document_category"], "Invoice")
        self.assertEqual(app.session_state["document_extraction"].recipient_name, "[NAME_1]")
        self.assertEqual(len(app.error), 1)

    def test_failed_details_are_remembered_and_not_asked_for_again(self) -> None:
        app = self._app("details")

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.session_state["document_summary"], "A bill.")
        self.assertIsNone(app.session_state["document_extraction"])
        self.assertTrue(app.session_state["document_extraction_error"])
        app.run()
        self.assertEqual(app.session_state["calls"][1], [])

    def test_a_failed_category_falls_back_to_uncategorized(self) -> None:
        app = self._app("category")

        self.assertEqual(app.session_state["document_category"], "Uncategorized")
        self.assertEqual(app.session_state["document_summary"], "A bill.")
        self.assertEqual(len(app.error), 1)


if __name__ == "__main__":
    unittest.main()
