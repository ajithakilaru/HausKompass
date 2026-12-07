"""Transactions of the cash flow, such as imported bank bookings, offered as the payments of open invoices."""

import unittest
from decimal import Decimal

import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from business_samples import US, letter
from speed import slow
from streamlit.testing.v1 import AppTest
from test_invoice_payments import FIVE_HUNDRED_LINES, _PaymentTestCase

from document_assistant.cash_flow import OPERATING_EXPENSE, OPERATING_INCOME, add_transaction
from document_assistant.cash_flow_queries import find_transactions
from document_assistant.invoice_cash_ui import MATCH_NOTE, payment_suggestions, record_matches
from document_assistant.invoice_matching import NAMED, SAME_PARTY
from document_assistant.invoice_payments import balance_of, list_settlements, record_payment
from document_assistant.invoices import PAID, PARTLY_PAID, get_invoice

D = Decimal
# An invoice laid out as a table: the number on the line below its label.
NUMBER_BELOW_LINES = letter(
    *invoices_of.SUPPLIER,
    US,
    [
        "Rechnung",
        "Rechnungsnummer:",
        "RT-2026-0950",
        "Rechnungsdatum:",
        "05.11.2026",
        "Gesamtbetrag: 119,00 EUR",
    ],
)


def _paid(day: str, amount: str, text: str = "", who: str = "Musterbank Lastschrift", kind: str = OPERATING_EXPENSE):
    category = "materials" if kind == OPERATING_EXPENSE else "services"
    return add_transaction(
        {
            "transaction_date": day,
            "transaction_type": kind,
            "amount": amount,
            "category": category,
            "counterparty": who,
            "description": text,
        }
    )


class MatchTests(_PaymentTestCase):
    def test_a_booking_that_names_the_invoice_number_is_offered_and_recorded_as_its_payment(self) -> None:
        invoice = self._five_hundred()
        # Written without its hyphens, as banks often pass a reference on.
        booking = _paid("20.11.2026", "500,00", "SEPA Überweisung RE RT20260900 Kd-Nr. K-4471")

        [match] = payment_suggestions()

        self.assertEqual(
            (match.invoice.document_id, match.transaction.transaction_id), (invoice.document_id, booking.transaction_id)
        )
        self.assertEqual((match.amount, match.reason), (D("500.00"), NAMED))
        # Nothing is recorded until a person confirms.
        self.assertEqual(list_settlements(), [])

        self.assertEqual(record_matches([match]), [])

        [paid] = list_settlements(invoice.document_id)
        self.assertEqual(
            (paid.transaction_id, paid.amount, paid.note), (booking.transaction_id, D("500.00"), MATCH_NOTE)
        )
        self.assertEqual(str(paid.settled_on), "2026-11-20")
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        # The booking is the payment: no second transaction was entered.
        self.assertEqual(len(find_transactions()), 1)
        self.assertEqual(payment_suggestions(), [])

    def test_a_smaller_booking_pays_a_part_and_the_rest_stays_open(self) -> None:
        invoice = self._five_hundred()
        _paid("20.11.2026", "200,00", "Teilzahlung zu Rechnung RT-2026-0900")

        [match] = payment_suggestions()
        record_matches([match])

        self.assertEqual(match.amount, D("200.00"))
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PARTLY_PAID)
        self.assertEqual(balance_of(get_invoice(invoice.document_id)).outstanding, D("300.00"))

    def test_a_booking_that_goes_the_other_way_or_pays_already_is_not_offered(self) -> None:
        invoice = self._five_hundred()
        # Money that came in does not pay what the business owes.
        _paid("20.11.2026", "500,00", "RT-2026-0900", "Radteile Muster GmbH", OPERATING_INCOME)
        self.assertEqual(payment_suggestions(), [])

        linked = _paid("21.11.2026", "500,00", "RT-2026-0900")
        record_payment(invoice.document_id, "500,00", "21.11.2026", True, transaction_id=linked.transaction_id)

        self.assertEqual(payment_suggestions(), [])

    def test_without_a_number_the_party_and_the_exact_open_amount_must_fit_one_booking(self) -> None:
        invoice = self._five_hundred()
        _paid("01.10.2026", "500,00", "Kettenlieferung", "Radteile Muster GmbH")  # before the invoice
        _paid("18.11.2026", "499,00", "Kettenlieferung", "Radteile Muster GmbH")  # not the open amount
        _paid("19.11.2026", "500,00", "Miete", "Immobilien Muster KG")  # another party
        booking = _paid("20.11.2026", "500,00", "Kettenlieferung", "RADTEILE MUSTER")

        [match] = payment_suggestions()

        self.assertEqual((match.transaction.transaction_id, match.reason), (booking.transaction_id, SAME_PARTY))
        self.assertEqual(match.invoice.document_id, invoice.document_id)
        # A second booking that fits the same way: which one paid is not known, so neither is offered.
        _paid("22.11.2026", "500,00", "Kettenlieferung", "Radteile Muster GmbH")
        self.assertEqual(payment_suggestions(), [])

    def test_an_invoice_number_below_its_label_is_read_and_found_in_a_booking(self) -> None:
        invoice = self._one("rechnung-tabelle.pdf", NUMBER_BELOW_LINES)
        self.assertEqual(invoice.value("number"), "RT-2026-0950")
        _paid("20.11.2026", "119,00", "RE RT-2026-0950")

        [match] = payment_suggestions()

        self.assertEqual(match.invoice.document_id, invoice.document_id)


def _invoices_app() -> None:
    from datetime import date

    from document_assistant.invoices_ui import render_invoices_page

    render_invoices_page(date(2026, 12, 1))


@slow
class MatchPageTests(_PaymentTestCase):
    def test_the_payments_found_are_recorded_when_the_person_confirms_them(self) -> None:
        invoice = self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)
        _paid("20.11.2026", "500,00", "RE RT-2026-0900")

        app = AppTest.from_function(_invoices_app, default_timeout=60).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        text = "\n".join(element.value for element in app.markdown)
        self.assertIn("**Payments found in the cash flow** · 1", text)
        app = app.button(key="invoice_cash_record_matches").click().run()

        self.assertEqual([found.value for found in app.success], ["1 payment(s) recorded."])
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Cash to go out"], "0,00 EUR")
        self.assertNotIn("Payments found in the cash flow", "\n".join(element.value for element in app.markdown))


if __name__ == "__main__":
    unittest.main()
