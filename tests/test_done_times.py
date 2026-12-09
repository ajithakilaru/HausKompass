"""Done on an invoice or a deadline, wherever it is shown, and when it was done."""

import tempfile
import unittest
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_dashboard import ANNA, _dashboard_app, _DashboardTestCase
from test_business_events import TODAY, _actions_app, _EventTestCase

from document_assistant import shown_time
from document_assistant.business_events import (
    COMPLETED,
    INVOICE_PAYMENT,
    PAID_NOTE,
    TO_DO,
    complete_event,
    complete_payment_events,
    completions,
    get_event,
    list_events,
    reopen_payment_events,
)
from document_assistant.business_profile import save_profile
from document_assistant.calendar_store import (
    NewCalendarEvent,
    add_calendar_events,
    list_calendar_events,
    set_calendar_event_done,
    set_repetition_done,
)
from document_assistant.document_store import _connect
from document_assistant.invoice_cash_ui import mark_invoice_done
from document_assistant.invoice_payments import PAYMENT, list_settlements
from document_assistant.invoices import PAID, get_invoice
from document_assistant.schema_rollback import rollback_database


def _seconds_ago(saved: str) -> float:
    return (datetime.now(UTC) - datetime.fromisoformat(saved)).total_seconds()


class InvoiceDoneTests(_EventTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self.invoice_id = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)

    def test_done_records_the_payment_today_and_completes_its_event_at_once(self) -> None:
        event = self._of(INVOICE_PAYMENT)

        paid = mark_invoice_done(self.invoice_id, TODAY)

        self.assertEqual(paid.document_id, self.invoice_id)
        self.assertEqual(get_invoice(self.invoice_id).payment_status, PAID)
        [payment] = [found for found in list_settlements(self.invoice_id) if found.kind == PAYMENT]
        self.assertEqual(payment.settled_on, TODAY)
        # Completed now, without waiting for a page that syncs the events.
        self.assertEqual(get_event(event.event_id).status, COMPLETED)
        done = completions()[event.event_id]
        self.assertEqual(done.note, PAID_NOTE)
        self.assertLess(_seconds_ago(done.changed_at), 60)

    def test_a_reminder_stands_for_the_invoice_it_is_about(self) -> None:
        reminder_id = self._put("mahnung.pdf", invoices_of.REMINDER_LINES)
        # The payment event of the invoice, now with the reminder's date.
        self.assertTrue(any(event.event_type == INVOICE_PAYMENT for event in self._events()))

        paid = mark_invoice_done(reminder_id, TODAY)

        self.assertEqual(paid.document_id, self.invoice_id)
        self.assertEqual(get_invoice(self.invoice_id).payment_status, PAID)
        payments = [event for event in list_events() if event.event_type == INVOICE_PAYMENT]
        self.assertTrue(payments)
        # Completed at once, also when the event shows the reminder.
        self.assertTrue(all(event.status == COMPLETED for event in payments))

    def test_undoing_the_payment_opens_only_the_events_closed_because_it_was_paid(self) -> None:
        event = self._of(INVOICE_PAYMENT)
        complete_payment_events({self.invoice_id})
        self.assertEqual(reopen_payment_events({self.invoice_id}, "Not paid after all"), 1)
        self.assertEqual(get_event(event.event_id).status, TO_DO)

        # One a person completed without paying stays completed.
        complete_event(event.event_id)
        self.assertEqual(reopen_payment_events({self.invoice_id}, "Not paid after all"), 0)
        self.assertEqual(get_event(event.event_id).status, COMPLETED)

    def test_a_document_that_is_no_invoice_to_pay_is_left_alone(self) -> None:
        self.assertIsNone(mark_invoice_done("not-saved", TODAY))


class CalendarDoneTimeTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "documents.db"

    def _add(self, repeats: str = "") -> int:
        add_calendar_events(
            [NewCalendarEvent("doc", "brief.pdf", date(2026, 12, 15), "Pay the rent", 1, 3, repeats=repeats)],
            self.path,
        )
        return list_calendar_events(self.path)[-1].event_id

    def test_when_a_deadline_was_marked_done_is_kept_and_cleared_when_reopened(self) -> None:
        event_id = self._add()

        set_calendar_event_done(event_id, True, self.path)
        [done] = list_calendar_events(self.path)
        self.assertTrue(done.done)
        self.assertLess(_seconds_ago(done.done_at), 60)

        set_calendar_event_done(event_id, False, self.path)
        self.assertIsNone(list_calendar_events(self.path)[0].done_at)

    def test_a_repeating_deadline_keeps_when_its_latest_date_was_done(self) -> None:
        event_id = self._add("monthly")

        set_repetition_done(event_id, date(2026, 12, 15), self.path)

        [event] = list_calendar_events(self.path, today=date(2026, 12, 1))
        self.assertEqual(event.due_date, date(2027, 1, 15))
        self.assertIsNotNone(event.done_at)

    def test_going_back_gives_up_only_the_times(self) -> None:
        event_id = self._add()
        set_calendar_event_done(event_id, True, self.path)

        self.assertEqual(rollback_database(self.path, 17), 18)

        with closing(_connect(self.path)) as connection:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(calendar_events)")}
            done = connection.execute("SELECT done FROM calendar_events").fetchone()[0]
        self.assertNotIn("done_at", columns)
        self.assertEqual(done, 1)


class ShownTimeTests(unittest.TestCase):
    def test_a_saved_time_is_shown_where_the_user_is(self) -> None:
        with mock.patch.object(shown_time, "_browser_zone", return_value=ZoneInfo("Europe/Berlin")):
            self.assertEqual(shown_time.date_and_time("2026-12-08T21:15:00+00:00"), ("08.12.2026", "22:15"))
            # Past midnight there: the next day.
            self.assertEqual(shown_time.date_and_time("2026-12-08T23:30:00+00:00"), ("09.12.2026", "00:30"))


def _invoices_app() -> None:
    from datetime import date

    from document_assistant.invoices_ui import render_invoices_page

    render_invoices_page(date(2026, 12, 1))


@slow
class DonePageTests(_EventTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        self.invoice_id = self._put("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_done_in_the_action_center_pays_the_invoice_and_shows_when(self) -> None:
        event = self._of(INVOICE_PAYMENT)
        app = self._run(AppTest.from_function(_actions_app, default_timeout=60))

        app.button(key=f"action_done_{event.event_id}").click()
        app = self._run(app)

        self.assertEqual(get_invoice(self.invoice_id).payment_status, PAID)
        [notice] = [found.value for found in app.success]
        self.assertIn("Completed on ", notice)
        self.assertIn("The invoice was marked as paid.", notice)
        self.assertIn("Completed (1)", [expander.label for expander in app.expander])
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn("✅ Completed on ", captions)

    def test_done_next_to_a_due_date_pays_the_invoice_and_lists_it_as_paid(self) -> None:
        event = self._of(INVOICE_PAYMENT)
        app = self._run(AppTest.from_function(_invoices_app, default_timeout=60))

        app.button(key=f"invoice_due_done_{self.invoice_id}").click()
        app = self._run(app)

        self.assertEqual(get_invoice(self.invoice_id).payment_status, PAID)
        self.assertIn("Paid (1)", [expander.label for expander in app.expander])
        text = " | ".join(element.value for element in app.markdown)
        # Paid on the page's day; marked paid now.
        self.assertIn("✅ Paid on 01.12.2026, marked paid on ", text)
        self.assertEqual(get_event(event.event_id).status, COMPLETED)


@slow
class DashboardDoneTests(_DashboardTestCase):
    def test_done_on_the_dashboard_moves_a_deadline_to_completed_with_its_time(self) -> None:
        app = AppTest.from_function(_dashboard_app, args=(ANNA, self.business.workspace_id), default_timeout=90).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        buttons = [button for button in app.button if (button.key or "").startswith("dashboard_due_done_")]
        self.assertTrue(buttons)
        event_id = int(buttons[0].key.rsplit("_", 1)[1])

        buttons[0].click()
        app.run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(get_event(event_id).status, COMPLETED)
        self.assertTrue(any(expander.label.startswith("Completed (") for expander in app.expander))
        self.assertIn("✅ Completed on ", " | ".join(element.value for element in app.markdown))


if __name__ == "__main__":
    unittest.main()
