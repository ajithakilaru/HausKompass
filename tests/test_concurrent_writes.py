"""Two sessions writing at once: no correction undone, no request beyond the day's limit, no invoice paid twice."""

import tempfile
import threading
import time
import unittest
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest import mock

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
from test_invoice_payments import FIVE_HUNDRED_LINES
from test_invoices import _InvoiceTestCase

from document_assistant import invoice_payments
from document_assistant.business_profile import save_profile
from document_assistant.cash_flow import CashFlowError
from document_assistant.document_store import initialize_database
from document_assistant.invoice_payments import (
    ALREADY_REVERSED,
    REVERSED,
    balance_of,
    record_payment,
    reverse_settlement,
)
from document_assistant.invoices import (
    CHANGED_MEANWHILE,
    InvoiceError,
    correct_invoice,
    get_invoice,
    invoice_history,
    invoice_version,
)
from document_assistant.usage_limit import claim_requests, requests_in

TODAY = date(2026, 12, 1)


def _at_once(*actions: Callable[[], object]) -> list[object]:
    """Run the actions in threads started together; what each returned or raised."""
    outcomes: list[object] = [None] * len(actions)
    start = threading.Barrier(len(actions), timeout=10)

    def run(index: int) -> None:
        start.wait()
        try:
            outcomes[index] = actions[index]()
        except Exception as error:  # noqa: BLE001 (the outcome to check)
            outcomes[index] = error

    threads = [threading.Thread(target=run, args=(index,)) for index in range(len(actions))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return outcomes


def _slowed(function: Callable) -> Callable:
    """function, then a pause: the time in which another session would act on the same state."""

    def slow(*arguments, **keywords):
        result = function(*arguments, **keywords)
        time.sleep(0.3)
        return result

    return slow


class InvoiceCorrectionTests(_InvoiceTestCase):
    def test_a_correction_made_for_an_older_version_is_refused(self) -> None:
        invoice = self._one("rechnung.pdf", samples.SUPPLIER_INVOICE_LINES)
        opened = invoice_version(invoice)
        # Meanwhile, in another session:
        correct_invoice(invoice.document_id, {"number": "RT-1"})

        with self.assertRaises(InvoiceError) as raised:
            correct_invoice(invoice.document_id, {"number": "RT-2"}, expected_version=opened)

        self.assertEqual(raised.exception.problems, {"": CHANGED_MEANWHILE})
        self.assertEqual(get_invoice(invoice.document_id).value("number"), "RT-1")

    def test_corrections_of_different_fields_are_both_kept(self) -> None:
        invoice = self._one("rechnung.pdf", samples.SUPPLIER_INVOICE_LINES)
        # Each session sends only what it changed, as the form does.
        correct_invoice(invoice.document_id, {"number": "RT-1"})
        correct_invoice(invoice.document_id, {"order_reference": "B-7"})

        saved = get_invoice(invoice.document_id)
        self.assertEqual((saved.value("number"), saved.value("order_reference")), ("RT-1", "B-7"))


class PaymentTests(_InvoiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)

    def test_two_tabs_paying_the_same_invoice_at_once_pay_it_once(self) -> None:
        invoice = self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)

        def pay() -> object:
            return record_payment(invoice.document_id, "500", "20.11.2026", True)

        # Each payment reads what is still open, then waits before it saves.
        with mock.patch.object(invoice_payments, "_sums", _slowed(invoice_payments._sums)):
            outcomes = _at_once(pay, pay)

        refused = [outcome for outcome in outcomes if isinstance(outcome, CashFlowError)]
        self.assertEqual(len(refused), 1, outcomes)
        self.assertEqual(balance_of(invoice).paid, Decimal("500.00"))

    def test_two_tabs_reversing_the_same_payment_reverse_it_once(self) -> None:
        invoice = self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)
        paid = record_payment(invoice.document_id, "200", "20.11.2026", True)

        def reverse() -> object:
            return reverse_settlement(paid.settlement_id, "Falsche Rechnung")

        # Both find the payment not reversed yet, then wait before they save.
        with mock.patch.object(invoice_payments, "get_invoice", _slowed(invoice_payments.get_invoice)):
            outcomes = _at_once(reverse, reverse)

        refused = [outcome.problems for outcome in outcomes if isinstance(outcome, CashFlowError)]
        self.assertEqual(refused, [{"": ALREADY_REVERSED}], outcomes)
        self.assertEqual([change.field for change in invoice_history(invoice.document_id)].count(REVERSED), 1)
        self.assertEqual(balance_of(invoice).outstanding, Decimal("500.00"))


class DailyLimitTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "documents.db"
        # The database exists, as an account's does before its first request.
        initialize_database(self.path)

    def test_sessions_asking_at_once_never_go_over_the_limit(self) -> None:
        granted: list[bool] = []
        lock = threading.Lock()

        def ask() -> None:
            allowed = claim_requests("chat", 1, 5, self.path, TODAY)
            with lock:
                granted.append(allowed)

        threads = [threading.Thread(target=ask) for _ in range(12)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(granted.count(True), 5)
        self.assertEqual(requests_in(self.path, TODAY), 5)

    def test_nothing_is_counted_when_the_limit_would_be_passed(self) -> None:
        self.assertTrue(claim_requests("upload", 3, 4, self.path, TODAY))
        self.assertFalse(claim_requests("upload", 2, 4, self.path, TODAY))
        self.assertEqual(requests_in(self.path, TODAY), 3)
        # No limit: always counted.
        self.assertTrue(claim_requests("upload", 10, None, self.path, TODAY))
        self.assertEqual(requests_in(self.path, TODAY), 13)


if __name__ == "__main__":
    unittest.main()
