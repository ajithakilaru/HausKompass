"""The section "Cash in and out" of the Invoices page: every invoice is open until it is marked done.

The invoices go through the inbox as a person uploads them, so their
values, directions, and totals are read by the app itself.
"""

import json
import unittest
from contextlib import closing
from datetime import date
from decimal import Decimal

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from business_samples import US, letter
from speed import slow
from streamlit.testing.v1 import AppTest
from test_invoice_payments import FIVE_HUNDRED_LINES, _PaymentTestCase

from document_assistant.business_classifier import (
    FROM_FILE_NAME_IN,
    FROM_FILE_PREFIX_IN,
    FROM_RELATED_FILE,
    direction_of_filename,
    file_references,
)
from document_assistant.business_documents import (
    CONFIRMED,
    CUSTOMER_INVOICE,
    INCOMING,
    OTHER,
    OUTGOING,
    PAYMENT_RECORD,
    SUPPLIER_INVOICE,
    UNKNOWN_DIRECTION,
    get_business_document,
)
from document_assistant.cash_flow import CashFlowError
from document_assistant.cash_flow_queries import find_transactions
from document_assistant.document_store import _connect
from document_assistant.invoice_cash_ui import (
    DONE_NOTE,
    FILE_ICON,
    NOT_DONE_NOTE,
    OPEN_SOURCE_KEY,
    REMOVE,
    UNKNOWN_CHOICES,
    CashRow,
    cash_rows,
    difference,
    later_copies,
    mark_done,
    mark_not_done,
    open_totals,
    remove_from_invoices,
    row_fields,
    row_marks,
    set_direction,
    suggested_direction,
)
from document_assistant.invoice_payments import NO_DIRECTION, balances, list_settlements, record_payment
from document_assistant.invoice_reading import (
    directions_from_file_names,
    reread_incomplete_invoices,
    sync_invoices,
    values_below_labels,
)
from document_assistant.invoices import (
    DIRECTION,
    OPEN,
    PAID,
    PARTLY_PAID,
    PAYABLE,
    READ_AGAIN,
    RECEIVABLE,
    UNKNOWN_STATUS,
    Invoice,
    correct_invoice,
    get_invoice,
    invoice_history,
    list_invoices,
    set_payment_status,
)
from document_assistant.sync_guard import forget_syncs

D = Decimal
TODAY = date(2026, 12, 1)
# An invoice laid out as a table: each value on the line below its label.
VALUES_BELOW_LINES = letter(
    *invoices_of.SUPPLIER,
    US,
    [
        "Rechnung RT-2026-0950",
        "Rechnungsdatum:",
        "16.10.2026",
        "Rechnungsbetrag",
        "Summe netto:",
        "294,12 EUR",
        "Umsatzsteuer 19 %:",
        "55,88 EUR",
        "Rechnungsbetrag brutto:",
        "350,00 EUR",
        "Zahlbar bis:",
        "15.11.2026",
    ],
)


def _rows() -> dict[str, list[CashRow]]:
    invoices = list_invoices()
    return cash_rows(invoices, balances(invoices))


def _row(invoice: Invoice) -> CashRow:
    return next(row for rows in _rows().values() for row in rows if row.invoice.document_id == invoice.document_id)


class CashRowsTests(_PaymentTestCase):
    def test_invoices_without_payments_are_open_by_their_whole_amount_on_their_side(self) -> None:
        self._five()
        self._one("mahnung.pdf", invoices_of.REMINDER_LINES)

        sides = _rows()

        names = {side: sorted(row.invoice.filename for row in rows) for side, rows in sides.items()}
        # A file that looks like the same invoice is counted once, not twice: the one added first.
        [kept] = names[PAYABLE]
        self.assertIn(kept, ("lieferantenrechnung.pdf", "lieferantenrechnung-kopie.pdf"))
        self.assertEqual(
            names,
            {
                # What the business wrote, and the supplier's credit note, bring money in.
                RECEIVABLE: ["gutschrift.pdf", "kundenrechnung.pdf", "xrechnung-2026-032.xml"],
                PAYABLE: [kept],
                # The reminder is in no side: it asks for an invoice listed already.
                "": [],
            },
        )
        for rows in sides.values():
            for row in rows:
                self.assertEqual(row.invoice.payment_status, UNKNOWN_STATUS)
                self.assertEqual((row.settled, row.open, row.done), (D(0), row.total, False))
        [supplier] = sides[PAYABLE]
        self.assertEqual((supplier.total, supplier.party), (D("476.00"), "Radteile Muster GmbH"))
        copies = {invoice_id: original.filename for invoice_id, original in later_copies(list_invoices()).items()}
        [left_out] = [
            invoice
            for invoice in list_invoices()
            if invoice.filename.startswith("lieferantenrechnung") and invoice.filename != kept
        ]
        self.assertEqual(copies, {left_out.document_id: kept})
        going_out = open_totals(sides[PAYABLE])
        self.assertEqual(going_out, {"EUR": D("476.00")})
        coming_in = open_totals(sides[RECEIVABLE])
        self.assertEqual(coming_in, {"EUR": sum((row.total for row in sides[RECEIVABLE]), D(0))})
        self.assertEqual(difference(coming_in, going_out), {"EUR": coming_in["EUR"] - D("476.00")})
        # Each side is in the order of the due dates.
        days = [row.invoice.day("due_date") or date.max for row in sides[RECEIVABLE]]
        self.assertEqual(days, sorted(days))

    def test_amounts_in_different_currencies_are_not_added(self) -> None:
        self.assertEqual(
            difference({"EUR": D("10.00")}, {"EUR": D("4.00"), "USD": D("3.00")}),
            {"EUR": D("6.00"), "USD": D("-3.00")},
        )

    def test_a_partial_payment_or_a_status_set_by_hand_leaves_only_the_rest_open(self) -> None:
        invoice = self._five_hundred()
        record_payment(invoice.document_id, "200,00", "20.11.2026", True)
        self.assertEqual((_row(invoice).settled, _row(invoice).open), (D("200.00"), D("300.00")))

        other = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        set_payment_status(other.document_id, PARTLY_PAID, True, "100,00")
        self.assertEqual((_row(other).settled, _row(other).open), (D("100.00"), D("376.00")))
        set_payment_status(other.document_id, PAID, True)
        self.assertEqual((_row(other).open, _row(other).done), (D(0), True))
        # A status set to open, disputed, or left unset settles nothing.
        set_payment_status(other.document_id, OPEN)
        self.assertEqual(_row(other).open, D("476.00"))


class DoneAndNotDoneTests(_PaymentTestCase):
    def test_done_records_what_is_open_in_the_cash_flow_and_not_done_reverses_it(self) -> None:
        invoice = self._five_hundred()

        mark_done(_row(invoice), TODAY)

        after = get_invoice(invoice.document_id)
        assert after is not None
        self.assertEqual(after.payment_status, PAID)
        self.assertTrue(_row(invoice).done)
        [paid] = list_settlements(invoice.document_id)
        self.assertEqual((paid.amount, paid.settled_on, paid.note), (D("500.00"), TODAY, DONE_NOTE))
        [transaction] = find_transactions()
        self.assertEqual(transaction.amount, D("500.00"))
        # Ticking again changes nothing: nothing is open.
        mark_done(_row(invoice), TODAY)
        self.assertEqual(len(find_transactions()), 1)

        mark_not_done(_row(invoice))

        after = get_invoice(invoice.document_id)
        assert after is not None
        self.assertEqual(after.payment_status, OPEN)
        self.assertEqual((_row(invoice).open, _row(invoice).done), (D("500.00"), False))
        [reversed_payment] = list_settlements(invoice.document_id)
        self.assertEqual(reversed_payment.reversal_note, NOT_DONE_NOTE)
        # The transaction entered for the tick is gone from the cash flow again.
        self.assertEqual(find_transactions(), [])

    def test_done_after_a_partial_payment_pays_the_rest(self) -> None:
        invoice = self._five_hundred()
        record_payment(invoice.document_id, "200,00", "20.11.2026", True)

        mark_done(_row(invoice), TODAY)

        self.assertEqual(sorted(found.amount for found in list_settlements(invoice.document_id)), [200, 300])
        self.assertEqual(sum(found.amount for found in find_transactions()), D("500.00"))
        self.assertTrue(_row(invoice).done)

    def test_a_status_set_by_hand_is_changed_without_entering_money(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        set_payment_status(invoice.document_id, PARTLY_PAID, True, "100,00")

        mark_done(_row(invoice), TODAY, "Erledigt")

        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        self.assertEqual((find_transactions(), list_settlements()), ([], []))
        self.assertEqual(invoice_history(invoice.document_id)[0].note, "Erledigt")

        mark_not_done(_row(invoice))

        self.assertEqual(get_invoice(invoice.document_id).payment_status, OPEN)
        self.assertEqual(find_transactions(), [])

    def test_an_invoice_without_a_direction_cannot_be_done_until_one_is_set(self) -> None:
        invoice = self._five_hundred()
        correct_invoice(invoice.document_id, {DIRECTION: UNKNOWN_DIRECTION})
        [row] = _rows()[""]

        with self.assertRaises(CashFlowError) as refused:
            mark_done(row, TODAY)

        self.assertEqual(refused.exception.problems, {"invoice_id": NO_DIRECTION})
        self.assertEqual(find_transactions(), [])
        # The business of the profile is the customer: the invoice came in.
        self.assertEqual(suggested_direction(row.invoice, samples.PROFILE), INCOMING)
        self.assertEqual(suggested_direction(row.invoice, None), "")

        set_direction(row.invoice, INCOMING)

        self.assertEqual([found.invoice.document_id for found in _rows()[PAYABLE]], [invoice.document_id])
        self.assertEqual(_rows()[""], [])

    def test_without_a_direction_an_invoice_can_be_outgoing_incoming_or_removed(self) -> None:
        self.assertEqual(list(UNKNOWN_CHOICES), [OUTGOING, INCOMING, REMOVE])
        invoice = self._five_hundred()
        correct_invoice(invoice.document_id, {DIRECTION: UNKNOWN_DIRECTION})

        remove_from_invoices(_rows()[""][0].invoice)

        self.assertEqual(list_invoices(), [])
        # Still in the inbox, as a person decided: the rules and the sync leave it there.
        document = get_business_document(invoice.document_id)
        self.assertEqual((document.category, document.review_status), (OTHER, CONFIRMED))
        forget_syncs()
        self.assertEqual(sync_invoices(), 0)
        self.assertEqual(list_invoices(), [])

    def test_an_invoice_the_business_wrote_is_suggested_as_outgoing(self) -> None:
        ids = self._five()
        correct_invoice(ids["kundenrechnung.pdf"], {DIRECTION: UNKNOWN_DIRECTION})
        [row] = _rows()[""]

        self.assertEqual(suggested_direction(row.invoice, samples.PROFILE), OUTGOING)
        # A known direction is never suggested again.
        self.assertEqual(suggested_direction(_rows()[PAYABLE][0].invoice, samples.PROFILE), "")


class ValuesBelowLabelsTests(_PaymentTestCase):
    def test_a_value_on_the_line_below_its_label_is_read(self) -> None:
        invoice = self._one("tabelle.pdf", VALUES_BELOW_LINES)

        self.assertEqual(
            {name: invoice.value(name) for name in ("invoice_date", "net", "vat_amount", "gross", "due_date")},
            {
                "invoice_date": "2026-10-16",
                "net": "294.12",
                "vat_amount": "55.88",
                "gross": "350.00",
                "due_date": "2026-11-15",
            },
        )
        self.assertEqual(invoice.sources["gross"].quote, "Rechnungsbetrag brutto: 350,00 EUR")
        self.assertEqual(_row(invoice).open, D("350.00"))

    def test_only_a_label_with_a_colon_takes_the_line_below_and_never_another_label(self) -> None:
        lines = [(1, "Rechnungsbetrag"), (1, "Summe netto:"), (1, "Zahlbar bis:"), (1, "15.11.2026"), (2, "Total:")]
        self.assertEqual(
            values_below_labels([*lines, (3, "1,00 EUR")]),
            [
                (1, "Rechnungsbetrag"),
                (1, "Summe netto:"),
                (1, "Zahlbar bis: 15.11.2026"),
                (2, "Total:"),
                (3, "1,00 EUR"),
            ],
        )

    def _forget_amounts(self, invoice: Invoice) -> None:
        """What an earlier version saved: no amounts."""
        with closing(_connect(self._database())) as connection, connection:
            [saved] = connection.execute("SELECT data_json FROM invoices WHERE document_id = ?", (invoice.document_id,))
            data = json.loads(saved[0])
            for name in ("net", "vat_amount", "vat_rate", "gross", "currency"):
                data["values"].pop(name, None)
                data["sources"].pop(name, None)
            data["vat_treatment"] = "not_stated"
            connection.execute(
                "UPDATE invoices SET data_json = ? WHERE document_id = ?", (json.dumps(data), invoice.document_id)
            )

    def _database(self):
        from document_assistant.document_store import workspace_database_path

        return workspace_database_path(self.user, self.workspace_id)

    def test_invoices_read_before_are_read_again_and_only_their_empty_fields_filled(self) -> None:
        invoice = self._one("tabelle.pdf", VALUES_BELOW_LINES)
        complete = self._five_hundred()
        self._forget_amounts(invoice)
        correct_invoice(invoice.document_id, {"net": "290,00"}, "Von Hand")
        self.assertIsNone(get_invoice(invoice.document_id).total)

        self.assertEqual(reread_incomplete_invoices(), 1)

        after = get_invoice(invoice.document_id)
        assert after is not None
        # What a person corrected stays; what was empty is filled from the saved document.
        self.assertEqual((after.value("net"), after.value("gross"), after.total), ("290.00", "350.00", D("350.00")))
        notes = {change.field: change.note for change in invoice_history(invoice.document_id)}
        self.assertEqual((notes["gross"], notes["net"]), (READ_AGAIN, "Von Hand"))
        # An invoice with a total is not read again, and nothing is read twice.
        self.assertEqual(get_invoice(complete.document_id).updated_at, complete.updated_at)
        self.assertEqual(reread_incomplete_invoices(), 0)


class FileNameDirectionTests(_PaymentTestCase):
    def test_the_words_of_a_file_name_say_which_way_an_invoice_went(self) -> None:
        cases = {
            "INV-001_Lieferantenrechnung_Hennamaterial.pdf": INCOMING,
            "eingangsrechnung-2026-11.pdf": INCOMING,
            "Supplier_Invoice_7.pdf": INCOMING,
            "REV-001_Ausgangsrechnung_Henna_Event.pdf": OUTGOING,
            "Kundenrechnung 12.pdf": OUTGOING,
            # The prefix of the number: INV- and ER- received, REV- and AR- issued.
            "INV-004_ZUGFeRD_Bueromaterial.pdf": INCOMING,
            "ER-0012.pdf": INCOMING,
            "REV-002_Schneiderei.pdf": OUTGOING,
            "ar-2026-0004.pdf": OUTGOING,
            # "Rechnung" alone, another prefix, and both words say nothing about the direction.
            "FIN-005_Rechnung_Internet_Telefon.pdf": UNKNOWN_DIRECTION,
            "RE-1.pdf": UNKNOWN_DIRECTION,
            "Ausgangsrechnung_zu_Lieferantenrechnung.pdf": UNKNOWN_DIRECTION,
            # A payment advice, a receipt or a statement is no second invoice, whatever its prefix or words.
            "REV-003_Zahlungsavis_REV-001.pdf": UNKNOWN_DIRECTION,
            "REV-004_Quittung_Teilzahlung_REV-002.pdf": UNKNOWN_DIRECTION,
            "INV-009_Zahlungsbestaetigung.pdf": UNKNOWN_DIRECTION,
            "Zahlungsavis_Kundenrechnung_12.pdf": UNKNOWN_DIRECTION,
            # A name that names another document goes the way of that one, which the name alone does not tell.
            "INV-006_Gutschrift_zu_INV-002.pdf": UNKNOWN_DIRECTION,
        }
        self.assertEqual({name: direction_of_filename(name)[0] for name in cases}, cases)
        self.assertEqual(file_references("INV-006_Gutschrift_zu_INV-002_SYNTHETISCH.pdf"), ["INV-002"])
        self.assertEqual(file_references("gutschrift.pdf"), [])

    def test_without_a_profile_the_file_name_decides_when_a_document_is_added(self) -> None:
        invoice = self._one("INV-001_Lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES, profile=None)

        self.assertEqual((invoice.direction, invoice.category, invoice.role), (INCOMING, SUPPLIER_INVOICE, PAYABLE))
        document = get_business_document(invoice.document_id)
        assert document is not None
        self.assertIn(FROM_FILE_NAME_IN, document.metadata.reasons)

    def test_saved_invoices_get_their_direction_from_their_names_and_the_invoices_they_name(self) -> None:
        supplier = self._one("INV-002_Lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES, profile=None)
        own = self._one("REV-001_Rechnung.pdf", invoices_of.CUSTOMER_LINES, profile=None)
        credit = self._one("INV-006_Gutschrift_zu_INV-002.pdf", invoices_of.CREDIT_NOTE_LINES, profile=None)
        advice = self._add("REV-003_Zahlungsavis_REV-001.pdf", samples.pdf(FIVE_HUNDRED_LINES), profile=None).document
        self.assertEqual((credit.direction, own.direction), (UNKNOWN_DIRECTION, OUTGOING))
        # Saved by an earlier version, that did not read file names.
        with closing(_connect(self._database())) as connection, connection:
            connection.execute(
                "UPDATE business_documents SET direction = ? WHERE document_id = ?",
                (UNKNOWN_DIRECTION, supplier.document_id),
            )
        # A person decided that this one stays without a direction.
        correct_invoice(own.document_id, {DIRECTION: UNKNOWN_DIRECTION, "number": "RE-1"})
        renamed = self._one("REV-007_Ausgangsrechnung.pdf", invoices_of.CUSTOMER_LINES, profile=None)
        self.assertEqual(renamed.direction, OUTGOING)

        self.assertEqual(directions_from_file_names(), 2)

        after = {invoice.document_id: invoice for invoice in list_invoices()}
        self.assertEqual(after[supplier.document_id].direction, INCOMING)
        # The supplier's credit note goes the way of the invoice it names, and is owed to the business.
        self.assertEqual((after[credit.document_id].direction, after[credit.document_id].role), (INCOMING, RECEIVABLE))
        self.assertEqual(invoice_history(credit.document_id)[0].note, FROM_RELATED_FILE)
        # A payment advice that names an invoice is no invoice at all: it stays out of the cash.
        self.assertEqual(advice.category, PAYMENT_RECORD)
        self.assertNotIn(advice.document_id, after)
        self.assertEqual(after[own.document_id].direction, UNKNOWN_DIRECTION)
        self.assertEqual(after[renamed.document_id].category, CUSTOMER_INVOICE)
        self.assertEqual(directions_from_file_names(), 0)

    def test_the_prefix_decides_last_and_never_for_a_payment_advice_or_receipt(self) -> None:
        plain = self._one("INV-004_ZUGFeRD_Bueromaterial.pdf", invoices_of.SUPPLIER_LINES, profile=None)
        credit = self._one("INV-008_Gutschrift_zu_XY-99.pdf", invoices_of.CREDIT_NOTE_LINES, profile=None)
        receipt = self._add("REV-004_Quittung_Teilzahlung_REV-002.pdf", samples.pdf(FIVE_HUNDRED_LINES), profile=None)
        document = get_business_document(plain.document_id)
        assert document is not None
        self.assertEqual(plain.direction, INCOMING)
        self.assertIn(FROM_FILE_PREFIX_IN, document.metadata.reasons)
        self.assertEqual((credit.direction, receipt.document.category), (UNKNOWN_DIRECTION, PAYMENT_RECORD))

        self.assertEqual(directions_from_file_names(), 1)

        after = {invoice.document_id: invoice for invoice in list_invoices()}
        # The document the credit note names is not saved: its own prefix decides.
        self.assertEqual(after[credit.document_id].direction, INCOMING)
        self.assertEqual(invoice_history(credit.document_id)[0].note, FROM_FILE_PREFIX_IN)
        self.assertNotIn(receipt.document.document_id, after)

    def _database(self):
        from document_assistant.document_store import workspace_database_path

        return workspace_database_path(self.user, self.workspace_id)


def _invoices_app() -> None:
    from datetime import date

    from document_assistant.invoices_ui import render_invoices_page

    render_invoices_page(date(2026, 12, 1))


def _tick_app() -> None:
    """The callback of the table, as a tick of "Done" in its first row calls it."""
    from datetime import date

    import streamlit as st

    from document_assistant.invoice_cash_ui import _apply, cash_rows, render_cash_table
    from document_assistant.invoice_payments import balances
    from document_assistant.invoices import PAYABLE, list_invoices

    invoices = list_invoices()
    rows = cash_rows(invoices, balances(invoices))[PAYABLE]
    if st.button("Tick", key="tick"):
        st.session_state["edits"] = {"edited_rows": {0: {"done": st.session_state.get("done", True)}}}
        _apply("edits", rows, date(2026, 12, 1))
    render_cash_table(list_invoices(), None, date(2026, 12, 1))


def _choose_app() -> None:
    """The callback of the table of invoices without a direction, as a choice in its first row calls it."""
    from datetime import date

    import streamlit as st

    from document_assistant.i18n import t
    from document_assistant.invoice_cash_ui import _apply, cash_rows, render_cash_table
    from document_assistant.invoice_payments import balances
    from document_assistant.invoices import list_invoices

    invoices = list_invoices()
    rows = cash_rows(invoices, balances(invoices))[""]
    if st.button("Choose", key="choose"):
        st.session_state["edits"] = {"edited_rows": {0: {"direction": t(st.session_state["choice"])}}}
        _apply("edits", rows, date(2026, 12, 1))
    render_cash_table(list_invoices(), None, date(2026, 12, 1))


@slow
class PageTests(_PaymentTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _metrics(self, app: AppTest) -> dict[str, str]:
        return {metric.label: metric.value for metric in app.metric}

    def test_the_page_shows_the_cash_to_come_in_and_to_go_out(self) -> None:
        self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)

        app = self._run(AppTest.from_function(_invoices_app, default_timeout=60))

        self.assertIn("Cash in and out", [header.value for header in app.subheader])
        metrics = self._metrics(app)
        self.assertEqual(
            (metrics["Cash to come in"], metrics["Cash to go out"], metrics["Difference"]),
            ("0,00 EUR", "976,00 EUR", "-976,00 EUR"),
        )
        text = "\n".join(element.value for element in [*app.markdown, *app.caption])
        self.assertIn("**Outgoing cash: owed by the business** · open 976,00 EUR", text)
        self.assertIn("No invoice owes the business money.", text)
        self.assertEqual(len(app.warning), 0)

    def test_a_tick_records_the_payment_and_unticking_reverses_it(self) -> None:
        invoice = self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)
        app = self._run(AppTest.from_function(_tick_app, default_timeout=60))

        app = self._run(app.button(key="tick").click())

        self.assertEqual([found.value for found in app.success], ["Invoice RT-2026-0900: marked done."])
        self.assertEqual(self._metrics(app)["Cash to go out"], "0,00 EUR")
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        self.assertEqual(len(find_transactions()), 1)

        app.session_state["done"] = False
        app = self._run(app.button(key="tick").click())

        self.assertEqual([found.value for found in app.success], ["Invoice RT-2026-0900: marked not done."])
        self.assertEqual(self._metrics(app)["Cash to go out"], "500,00 EUR")
        self.assertEqual(find_transactions(), [])

    def test_the_directions_found_with_the_profile_are_used_when_asked_for(self) -> None:
        invoice = self._five_hundred()
        correct_invoice(invoice.document_id, {DIRECTION: UNKNOWN_DIRECTION})

        app = self._run(AppTest.from_function(_invoices_app, default_timeout=60))
        self.assertEqual(self._metrics(app)["Cash to go out"], "0,00 EUR")
        text = "\n".join(element.value for element in app.markdown)
        self.assertIn("**Direction not known** · 1 invoice(s), 500,00 EUR", text)

        app = self._run(app.button(key="invoice_cash_suggestions").click())

        self.assertEqual([found.value for found in app.success], ["1 direction(s) saved."])
        self.assertEqual(get_invoice(invoice.document_id).direction, INCOMING)
        self.assertEqual(self._metrics(app)["Cash to go out"], "500,00 EUR")


    def test_a_choice_in_the_table_sets_the_direction_or_removes_the_invoice(self) -> None:
        invoice = self._five_hundred()
        correct_invoice(invoice.document_id, {DIRECTION: UNKNOWN_DIRECTION})
        app = self._run(AppTest.from_function(_choose_app, default_timeout=60))

        app.session_state["choice"] = "Outgoing"
        app = self._run(app.button(key="choose").click())

        self.assertEqual([found.value for found in app.success], ["Invoice RT-2026-0900: direction saved."])
        self.assertEqual(get_invoice(invoice.document_id).direction, OUTGOING)

        correct_invoice(invoice.document_id, {DIRECTION: UNKNOWN_DIRECTION})
        app.session_state["choice"] = "Remove"
        app = self._run(app.button(key="choose").click())

        self.assertEqual(
            [found.value for found in app.success],
            [
                "Invoice RT-2026-0900: removed from the invoices. It stays in the inbox as "
                "“Other business document”, where its category can be changed back."
            ],
        )
        self.assertEqual(list_invoices(), [])
        self.assertEqual(get_business_document(invoice.document_id).category, OTHER)


class RowMarksTests(_PaymentTestCase):
    def test_the_lines_of_the_values_in_the_row_are_marked(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self.assertEqual(invoice.direction, INCOMING)

        self.assertEqual(row_fields(invoice)[:3], ["number", "supplier", "due_date"])
        marks = row_marks(invoice)

        quotes = [quote for lines in marks.values() for quote in lines]
        for name in row_fields(invoice):
            source = invoice.sources.get(name)
            if source is not None and source.page:
                self.assertIn(source.quote, marks[source.page], name)
        self.assertGreaterEqual(len(quotes), 3)
        self.assertEqual(len(quotes), len(set(quotes)))

    def test_a_corrected_value_is_not_marked(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        number = invoice.sources["number"].quote

        correct_invoice(invoice.document_id, {"number": "RT-0000"})

        quotes = [quote for lines in row_marks(get_invoice(invoice.document_id)).values() for quote in lines]
        self.assertNotIn(number, quotes)


def _file_click_app() -> None:
    """The callback of the File column, as a click on the file name in the first row calls it."""
    from datetime import date

    import streamlit as st

    from document_assistant.invoice_cash_ui import _request_source, cash_rows
    from document_assistant.invoice_payments import balances
    from document_assistant.invoices import PAYABLE, list_invoices
    from document_assistant.invoices_ui import render_invoices_page

    if st.button("Click the file name", key="click"):
        invoices = list_invoices()
        st.session_state["file_click"] = {"row": 0, "label": "the file name"}
        _request_source("file_click", cash_rows(invoices, balances(invoices))[PAYABLE])
    render_invoices_page(date(2026, 12, 1))


@slow
class FileButtonPageTests(_PaymentTestCase):
    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _headings(self, app: AppTest) -> list[str]:
        return [header.value for header in app.subheader]

    def test_the_file_column_shows_each_file_name_as_a_button(self) -> None:
        self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)

        app = self._run(AppTest.from_function(_file_click_app, default_timeout=60))

        table = app.get("dataframe")[0].value
        self.assertEqual(list(table["file"]), [f"{FILE_ICON} lieferantenrechnung.pdf"])
        self.assertNotIn("lieferantenrechnung.pdf", self._headings(app))

    def test_a_click_opens_the_document_with_the_values_of_its_row_marked_once(self) -> None:
        self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        app = self._run(AppTest.from_function(_file_click_app, default_timeout=60))

        app.button(key="click").click()
        app = self._run(app)

        self.assertIn("lieferantenrechnung.pdf", self._headings(app))
        captions = [caption.value for caption in app.caption]
        self.assertIn(
            "Highlighted are the lines its values in the cash table were read from: "
            "Invoice number, Supplier, Due date, Total amount.",
            captions,
        )
        # The lines were found on the page and marked.
        self.assertEqual(len(app.info), 0)
        pages = [found.caption for image in app.get("image") for found in image.proto.imgs]
        self.assertIn("▶ page 1", pages)
        self.assertNotIn(OPEN_SOURCE_KEY, app.session_state)

        app = self._run(app)
        self.assertNotIn("lieferantenrechnung.pdf", self._headings(app))


if __name__ == "__main__":
    unittest.main()
