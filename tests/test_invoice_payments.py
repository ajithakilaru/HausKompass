"""Invoices and the cash flow, end to end: from an uploaded invoice to a confirmed payment and back.

Every invoice here goes through the inbox as a person uploads it
(add_to_inbox), so its values are read by the app itself.
"""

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
from test_business_documents import ANNA, BEN
from test_invoices import _InvoiceTestCase

from document_assistant import database
from document_assistant.business_documents import INCOMING, OUTGOING
from document_assistant.business_profile import save_profile
from document_assistant.cash_flow import (
    DELETED,
    INVOICE_PAYMENT,
    LINKED,
    MANUAL,
    NOT_BUSINESS,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    PAYS_INVOICE,
    UNLINKED,
    CashFlowError,
    add_transaction,
    delete_transaction,
    get_transaction,
    transaction_history,
    update_transaction,
)
from document_assistant.cash_flow_queries import find_transactions, totals
from document_assistant.document_store import (
    SCHEMA_VERSION,
    WorkspaceAccessError,
    _connect,
    workspace_database_path,
)
from document_assistant.invoice_checks import totals as invoice_totals
from document_assistant.invoice_payments import (
    ALREADY_LINKED,
    ALREADY_REVERSED,
    ALREADY_SET_OFF,
    CREDIT,
    CREDIT_EXCEEDS,
    MATCH_FIRST,
    MIXED_INVOICES,
    MORE_THAN_OPEN,
    NO_DIRECTION,
    NO_SUCH_SETTLEMENT,
    NOT_ENOUGH_LEFT,
    NOTHING_OPEN,
    OTHER_DIRECTION,
    REASON_NEEDED,
    REVERSED,
    SAME_PAYMENT,
    SET_OFF,
    SETTLED,
    TWICE_IN_SPLIT,
    WRONG_WAY,
    balance_of,
    linkable_transactions,
    list_settlements,
    matching_transactions,
    record_payment,
    record_split_payment,
    reverse_settlement,
    set_off_credit_note,
)
from document_assistant.invoices import (
    DIRECTION,
    HAS_PAYMENTS,
    NEEDS_CONFIRMATION,
    OPEN,
    PAID,
    PARTLY_PAID,
    PAYABLE,
    RECEIVABLE,
    UNKNOWN_STATUS,
    Invoice,
    InvoiceError,
    correct_invoice,
    get_invoice,
    invoice_history,
    set_payment_status,
)
from document_assistant.schema_rollback import rollback_database, schema_version
from document_assistant.workspaces import create_business_workspace

# The example of the task: a supplier invoice of 500 EUR.
FIVE_HUNDRED_LINES = letter(
    *invoices_of.SUPPLIER,
    US,
    [
        "Rechnung",
        "Rechnungsnummer: RT-2026-0900",
        "Rechnungsdatum: 03.11.2026",
        "Lieferdatum: 02.11.2026",
        "Nettobetrag: 420,17 EUR",
        "Umsatzsteuer 19 %: 79,83 EUR",
        "Gesamtbetrag: 500,00 EUR",
        "Zahlbar bis 17.11.2026",
        "USt-IdNr.: DE136695976",
    ],
)
D = Decimal


def _expense(day: str, amount: str, **more) -> dict:
    return {
        "transaction_date": day,
        "transaction_type": OPERATING_EXPENSE,
        "amount": amount,
        "category": "materials",
        "counterparty": "Radteile Muster GmbH",
        **more,
    }


class _PaymentTestCase(_InvoiceTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)

    def _five_hundred(self) -> Invoice:
        return self._one("rechnung-500.pdf", FIVE_HUNDRED_LINES)

    def _refused(self, action) -> dict[str, str]:
        with self.assertRaises(CashFlowError) as refused:
            action()
        return refused.exception.problems

    def _euro(self):
        return totals(find_transactions()).get("EUR")

    def _open_to_pay(self) -> dict[str, Decimal]:
        from document_assistant.invoices import list_invoices

        return invoice_totals(list_invoices(), INCOMING).open


class ReceivablesAndPayablesTests(_PaymentTestCase):
    def test_an_unpaid_invoice_is_a_payable_or_receivable_and_does_not_touch_the_cash_flow(self) -> None:
        ids = self._five()
        invoice = self._five_hundred()

        self.assertEqual((invoice.direction, invoice.role, str(invoice.total)), (INCOMING, PAYABLE, "500.00"))
        self.assertEqual(get_invoice(ids["kundenrechnung.pdf"]).role, RECEIVABLE)
        self.assertEqual(get_invoice(ids["xrechnung-2026-032.xml"]).role, RECEIVABLE)
        # The supplier's credit note is money owed to the business.
        self.assertEqual(get_invoice(ids["gutschrift.pdf"]).role, RECEIVABLE)
        balance = balance_of(invoice)
        self.assertEqual(
            (balance.total, balance.paid, balance.credited, balance.outstanding), (D("500.00"), 0, 0, D("500.00"))
        )
        self.assertEqual(invoice.payment_status, UNKNOWN_STATUS)
        # Reading six invoices entered nothing, and nothing was paid.
        self.assertEqual((find_transactions(), totals(find_transactions()), list_settlements()), ([], {}, []))

    def test_a_payment_needs_the_persons_confirmation_and_a_known_direction(self) -> None:
        invoice = self._five_hundred()
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "200", "20.11.2026")), {"": NEEDS_CONFIRMATION}
        )
        reminder = self._one("mahnung.pdf", invoices_of.REMINDER_LINES)
        self.assertIn(
            "invoice_id", self._refused(lambda: record_payment(reminder.document_id, "5", "20.11.2026", True))
        )
        correct_invoice(invoice.document_id, {DIRECTION: "unknown"})
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "200", "20.11.2026", True)),
            {"invoice_id": NO_DIRECTION},
        )
        self.assertEqual(find_transactions(), [])


class PartialAndFullPaymentTests(_PaymentTestCase):
    def test_the_example_a_payment_of_200_leaves_300_open_and_200_of_expenses(self) -> None:
        invoice = self._five_hundred()

        paid = record_payment(invoice.document_id, "200,00", "20.11.2026", True, payment_method="bank_transfer")

        self.assertEqual(
            (paid.amount, paid.settled_on, paid.kind, paid.created_transaction),
            (D("200.00"), date(2026, 11, 20), "payment", True),
        )
        balance = balance_of(invoice)
        self.assertEqual((balance.paid, balance.outstanding), (D("200.00"), D("300.00")))
        after = get_invoice(invoice.document_id)
        self.assertEqual((after.payment_status, after.paid_amount), (PARTLY_PAID, "200.00"))
        # The dashboard of the invoices shows what is still open.
        self.assertEqual(self._open_to_pay(), {"EUR": D("300.00")})
        [made] = find_transactions()
        self.assertEqual(
            (made.transaction_id, made.transaction_type, made.amount, made.transaction_date, made.source),
            (paid.transaction_id, OPERATING_EXPENSE, D("200.00"), date(2026, 11, 20), INVOICE_PAYMENT),
        )
        self.assertEqual(
            (made.invoice_id, made.counterparty, made.description),
            (invoice.document_id, "Radteile Muster GmbH", "RT-2026-0900"),
        )
        self.assertEqual((made.category, made.payment_method), ("other_expense", "bank_transfer"))
        self.assertEqual((self._euro().operating_expense, self._euro().operating_income), (D("200.00"), 0))
        # Every step is in both histories.
        fields = [change.field for change in invoice_history(invoice.document_id)]
        self.assertEqual(fields[:3], ["paid_amount", "payment_status", SETTLED])
        self.assertEqual([change.change for change in transaction_history(made.transaction_id)], [LINKED, "created"])

    def test_a_fully_paid_invoice_is_in_the_cash_flow_once(self) -> None:
        invoice = self._five_hundred()
        first = record_payment(invoice.document_id, "200", "20.11.2026", True)

        second = record_payment(invoice.document_id, "300", "27.11.2026", True)

        self.assertNotEqual(first.transaction_id, second.transaction_id)
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        self.assertEqual(balance_of(invoice).outstanding, 0)
        self.assertEqual(self._open_to_pay(), {})
        self.assertEqual(sorted(str(found.amount) for found in find_transactions()), ["200.00", "300.00"])
        self.assertEqual(self._euro().operating_expense, D("500.00"))
        for amount in ("0,01", "500"):
            self.assertEqual(
                self._refused(lambda amount=amount: record_payment(invoice.document_id, amount, "28.11.2026", True)),
                {"amount": NOTHING_OPEN},
            )
        self.assertEqual(self._euro().operating_expense, D("500.00"))

    def test_one_payment_of_the_whole_is_one_transaction(self) -> None:
        invoice = self._five_hundred()
        record_payment(invoice.document_id, "500,00", "20.11.2026", True)
        self.assertEqual(len(find_transactions()), 1)
        self.assertEqual((self._euro().operating_expense, self._euro().count), (D("500.00"), 1))
        self.assertEqual(
            (get_invoice(invoice.document_id).payment_status, get_invoice(invoice.document_id).paid_amount), (PAID, "")
        )

    def test_more_than_is_open_and_the_same_payment_twice_are_refused(self) -> None:
        invoice = self._five_hundred()
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "500,01", "20.11.2026", True)),
            {"amount": MORE_THAN_OPEN},
        )
        record_payment(invoice.document_id, "100", "20.11.2026", True)
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "400,01", "21.11.2026", True)),
            {"amount": MORE_THAN_OPEN},
        )
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "100", "20.11.2026", True, create_new=True)),
            {"": SAME_PAYMENT},
        )
        for wrong in ("-5", "0", "1,234", 12.5):
            self.assertIn(
                "amount",
                self._refused(lambda wrong=wrong: record_payment(invoice.document_id, wrong, "20.11.2026", True)),
            )
        self.assertIn("paid_on", self._refused(lambda: record_payment(invoice.document_id, "1", "irgendwann", True)))
        self.assertEqual(len(find_transactions()), 1)
        self.assertEqual(balance_of(invoice).outstanding, D("400.00"))

    def test_a_status_set_by_hand_gives_way_to_recorded_payments(self) -> None:
        invoice = self._five_hundred()
        set_payment_status(invoice.document_id, OPEN)
        self.assertEqual(self._open_to_pay(), {"EUR": D("500.00")})
        record_payment(invoice.document_id, "200", "20.11.2026", True)
        with self.assertRaises(InvoiceError) as refused:
            set_payment_status(invoice.document_id, PAID, confirmed_by_user=True)
        self.assertEqual(refused.exception.problems, {"payment_status": HAS_PAYMENTS})
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PARTLY_PAID)


class MatchingTests(_PaymentTestCase):
    def test_a_transaction_entered_by_hand_is_linked_and_not_entered_again(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        manual = add_transaction(_expense("16.11.2026", "476,00"))

        # Without a choice, the app does not enter a second transaction for the same money.
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "476", "17.11.2026", True)), {"": MATCH_FIRST}
        )
        self.assertEqual(
            [found.transaction_id for found in matching_transactions(invoice, "476", "17.11.2026")],
            [manual.transaction_id],
        )

        paid = record_payment(invoice.document_id, "476", "17.11.2026", True, transaction_id=manual.transaction_id)

        self.assertEqual((paid.transaction_id, paid.created_transaction), (manual.transaction_id, False))
        self.assertEqual([found.transaction_id for found in find_transactions()], [manual.transaction_id])
        self.assertEqual(self._euro().operating_expense, D("476.00"))
        self.assertEqual(get_transaction(manual.transaction_id).source, MANUAL)
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)
        self.assertEqual(matching_transactions(invoice, "1", "17.11.2026"), [])

    def test_matching_looks_at_way_currency_amount_day_and_what_is_left(self) -> None:
        invoice = self._five_hundred()
        named = add_transaction(_expense("01.10.2026", "500", invoice_id=invoice.document_id))
        near = add_transaction(_expense("25.11.2026", "500"))
        for other in (
            _expense("10.12.2026", "500"),  # too late
            _expense("20.11.2026", "499,99"),  # another amount
            _expense("20.11.2026", "500", currency="USD"),
            {**_expense("20.11.2026", "500"), "transaction_type": OPERATING_INCOME, "category": "services"},
        ):
            add_transaction(other)
        deleted = add_transaction(_expense("20.11.2026", "500"))
        delete_transaction(deleted.transaction_id)

        found = [transaction.transaction_id for transaction in matching_transactions(invoice, "500", "20.11.2026")]

        self.assertEqual(found, [near.transaction_id, named.transaction_id])
        # A transaction larger than the part, linked on purpose, can pay it.
        self.assertIn(near.transaction_id, [found.transaction_id for found in linkable_transactions(invoice, "200")])
        self.assertEqual(len(linkable_transactions(invoice, "200")), 4)

    def test_a_transaction_is_linked_to_an_invoice_once_and_must_fit_it(self) -> None:
        invoice = self._five_hundred()
        manual = add_transaction(_expense("20.11.2026", "500"))
        record_payment(invoice.document_id, "200", "20.11.2026", True, transaction_id=manual.transaction_id)

        self.assertEqual(
            self._refused(
                lambda: record_payment(
                    invoice.document_id, "100", "21.11.2026", True, transaction_id=manual.transaction_id
                )
            ),
            {"transaction_id": ALREADY_LINKED},
        )
        income = add_transaction(
            {**_expense("20.11.2026", "500"), "transaction_type": OPERATING_INCOME, "category": "services"}
        )
        self.assertEqual(
            self._refused(
                lambda: record_payment(
                    invoice.document_id, "100", "20.11.2026", True, transaction_id=income.transaction_id
                )
            ),
            {"transaction_id": WRONG_WAY},
        )
        self.assertEqual(len(list_settlements(invoice.document_id)), 1)
        # The database itself refuses a second link.
        path = workspace_database_path(ANNA, self.business.workspace_id)
        with closing(_connect(path)) as connection, self.assertRaises(database.Error):
            connection.execute(
                "INSERT INTO invoice_settlements "
                "(invoice_id, kind, transaction_id, amount, currency, settled_on, created_at) "
                "VALUES (?, 'payment', ?, '1.00', 'EUR', '2026-11-20', '')",
                (invoice.document_id, manual.transaction_id),
            )

    def test_a_transaction_that_pays_an_invoice_keeps_what_it_pays(self) -> None:
        invoice = self._five_hundred()
        manual = add_transaction(_expense("20.11.2026", "500"))
        record_payment(invoice.document_id, "300", "20.11.2026", True, transaction_id=manual.transaction_id)

        for action in (
            lambda: delete_transaction(manual.transaction_id),
            lambda: update_transaction(manual.transaction_id, {"amount": "299,99"}),
            lambda: update_transaction(manual.transaction_id, {"currency": "USD"}),
            lambda: update_transaction(
                manual.transaction_id, {"transaction_type": OPERATING_INCOME, "category": "services"}
            ),
        ):
            self.assertEqual(self._refused(action), {"": PAYS_INVOICE})
        self.assertEqual(
            update_transaction(manual.transaction_id, {"amount": "300", "description": "Teilzahlung"}),
            ["amount", "description"],
        )
        self.assertFalse(get_transaction(manual.transaction_id).deleted)


class SplitPaymentTests(_PaymentTestCase):
    def test_one_transaction_pays_two_invoices_and_counts_once(self) -> None:
        chains = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        five_hundred = self._five_hundred()
        manual = add_transaction(_expense("20.11.2026", "976,00", description="Sammelüberweisung"))

        parts = record_split_payment(
            [(chains.document_id, "476"), (five_hundred.document_id, "500")],
            "20.11.2026",
            True,
            transaction_id=manual.transaction_id,
        )

        self.assertEqual(
            [(part.invoice_id, str(part.amount)) for part in parts],
            [(chains.document_id, "476.00"), (five_hundred.document_id, "500.00")],
        )
        self.assertEqual({part.transaction_id for part in parts}, {manual.transaction_id})
        self.assertEqual(
            {get_invoice(found).payment_status for found in (chains.document_id, five_hundred.document_id)}, {PAID}
        )
        self.assertEqual((len(find_transactions()), self._euro().operating_expense), (1, D("976.00")))

    def test_a_split_must_fit_the_transaction_and_be_of_one_kind(self) -> None:
        chains = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        five_hundred = self._five_hundred()
        outgoing = self._one("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES)
        manual = add_transaction(_expense("20.11.2026", "900"))

        self.assertEqual(
            self._refused(
                lambda: record_split_payment(
                    [(chains.document_id, "476"), (five_hundred.document_id, "500")],
                    "20.11.2026",
                    True,
                    transaction_id=manual.transaction_id,
                )
            ),
            {"amount": NOT_ENOUGH_LEFT},
        )
        self.assertEqual(
            self._refused(
                lambda: record_split_payment(
                    [(chains.document_id, "1"), (outgoing.document_id, "1")], "20.11.2026", True
                )
            ),
            {"": MIXED_INVOICES},
        )
        self.assertEqual(
            self._refused(
                lambda: record_split_payment([(chains.document_id, "1"), (chains.document_id, "2")], "20.11.2026", True)
            ),
            {"": TWICE_IN_SPLIT},
        )
        # Nothing of a refused split was saved.
        self.assertEqual((list_settlements(), len(find_transactions())), ([], 1))
        # A new transaction for the whole split is one transaction.
        record_split_payment([(chains.document_id, "476"), (five_hundred.document_id, "100")], "21.11.2026", True)
        made = [found for found in find_transactions() if found.source == INVOICE_PAYMENT]
        self.assertEqual(
            [(str(found.amount), found.description) for found in made], [("576.00", "RT-2026-0815, RT-2026-0900")]
        )


class ReversalTests(_PaymentTestCase):
    def test_reversing_a_payment_takes_its_transaction_out_of_every_sum(self) -> None:
        invoice = self._five_hundred()
        paid = record_payment(invoice.document_id, "200", "20.11.2026", True)
        self.assertEqual(self._euro().operating_expense, D("200.00"))

        self.assertEqual(self._refused(lambda: reverse_settlement(paid.settlement_id, "  ")), {"note": REASON_NEEDED})
        reversed_payment = reverse_settlement(paid.settlement_id, "Falsche Rechnung gewählt")

        self.assertTrue(reversed_payment.reversed)
        self.assertEqual(reversed_payment.reversal_note, "Falsche Rechnung gewählt")
        self.assertEqual((find_transactions(), totals(find_transactions())), ([], {}))
        self.assertTrue(get_transaction(paid.transaction_id).deleted)
        self.assertEqual(
            [change.change for change in transaction_history(paid.transaction_id)][:2], [DELETED, UNLINKED]
        )
        after = get_invoice(invoice.document_id)
        self.assertEqual(
            (after.payment_status, after.paid_amount, balance_of(invoice).outstanding), (OPEN, "", D("500.00"))
        )
        self.assertEqual(self._open_to_pay(), {"EUR": D("500.00")})
        self.assertEqual(invoice_history(invoice.document_id)[2].field, REVERSED)
        self.assertEqual(
            self._refused(lambda: reverse_settlement(paid.settlement_id, "nochmal")), {"": ALREADY_REVERSED}
        )
        self.assertEqual(self._refused(lambda: reverse_settlement(9999, "x")), {"": NO_SUCH_SETTLEMENT})
        # The row of the reversed payment stays, and the right payment can be recorded.
        corrected = record_payment(invoice.document_id, "250", "20.11.2026", True)
        self.assertEqual(
            [found.settlement_id for found in list_settlements(invoice.document_id)],
            [corrected.settlement_id, paid.settlement_id],
        )
        self.assertEqual((self._euro().operating_expense, balance_of(invoice).outstanding), (D("250.00"), D("250.00")))

    def test_reversing_a_link_to_a_transaction_entered_by_hand_keeps_the_transaction(self) -> None:
        invoice = self._five_hundred()
        manual = add_transaction(_expense("20.11.2026", "500"))
        paid = record_payment(invoice.document_id, "500", "20.11.2026", True, transaction_id=manual.transaction_id)
        self.assertEqual(get_invoice(invoice.document_id).payment_status, PAID)

        reverse_settlement(paid.settlement_id, "Gehört zu einer anderen Rechnung")

        self.assertFalse(get_transaction(manual.transaction_id).deleted)
        self.assertEqual(self._euro().operating_expense, D("500.00"))
        self.assertEqual(
            (get_invoice(invoice.document_id).payment_status, balance_of(invoice).outstanding), (OPEN, D("500.00"))
        )
        # Not linked any more, it can be deleted, or linked again.
        self.assertEqual(matching_transactions(invoice, "500", "20.11.2026")[0].transaction_id, manual.transaction_id)
        record_payment(invoice.document_id, "500", "20.11.2026", True, transaction_id=manual.transaction_id)
        self.assertEqual(len(list_settlements(invoice.document_id, include_reversed=False)), 1)

    def test_reversing_one_part_of_a_split_keeps_the_transaction_for_the_other(self) -> None:
        chains = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        five_hundred = self._five_hundred()
        first, second = record_split_payment(
            [(chains.document_id, "476"), (five_hundred.document_id, "500")], "20.11.2026", True
        )

        reverse_settlement(second.settlement_id, "Doch nicht bezahlt")

        self.assertFalse(get_transaction(first.transaction_id).deleted)
        self.assertEqual(
            (get_invoice(chains.document_id).payment_status, get_invoice(five_hundred.document_id).payment_status),
            (PAID, OPEN),
        )


class CreditNoteAndRefundTests(_PaymentTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        self.credit_note = self._one("gutschrift.pdf", invoices_of.CREDIT_NOTE_LINES)

    def test_a_credit_note_set_off_against_its_invoice_moves_no_money(self) -> None:
        self.assertEqual((self.credit_note.role, abs(self.credit_note.total)), (RECEIVABLE, D("47.60")))
        self.assertEqual(self._open_to_pay(), {})
        set_payment_status(self.invoice.document_id, OPEN)
        set_payment_status(self.credit_note.document_id, OPEN)
        self.assertEqual(self._open_to_pay(), {"EUR": D("428.40")})

        offset = set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "47,60", True, "Rückgabe")

        self.assertEqual(
            (offset.kind, offset.transaction_id, offset.credit_note_id), (CREDIT, None, self.credit_note.document_id)
        )
        self.assertEqual(find_transactions(), [])
        self.assertEqual(
            (balance_of(self.invoice).credited, balance_of(self.invoice).outstanding), (D("47.60"), D("428.40"))
        )
        self.assertEqual(
            (
                get_invoice(self.invoice.document_id).payment_status,
                get_invoice(self.credit_note.document_id).payment_status,
            ),
            (PARTLY_PAID, PAID),
        )
        # What is open to pay stays 428.40: the credit note is used, and the invoice is that much less open.
        self.assertEqual(self._open_to_pay(), {"EUR": D("428.40")})
        self.assertIn(SET_OFF, [change.field for change in invoice_history(self.credit_note.document_id)])

        record_payment(self.invoice.document_id, "428,40", "20.11.2026", True)

        self.assertEqual(get_invoice(self.invoice.document_id).payment_status, PAID)
        self.assertEqual((self._euro().operating_expense, self._open_to_pay()), (D("428.40"), {}))

    def test_setting_off_is_checked_and_can_be_reversed(self) -> None:
        outgoing = self._one("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES)
        for action, problems in (
            (
                lambda: set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "47,60"),
                {"": NEEDS_CONFIRMATION},
            ),
            (
                lambda: set_off_credit_note(self.credit_note.document_id, outgoing.document_id, "1", True),
                {"invoice_id": OTHER_DIRECTION},
            ),
            (
                lambda: set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "47,61", True),
                {"amount": CREDIT_EXCEEDS},
            ),
            (
                lambda: set_off_credit_note(self.invoice.document_id, self.credit_note.document_id, "1", True),
                {"credit_note_id": "Choose a credit note to set off."},
            ),
        ):
            self.assertEqual(self._refused(action), problems)
        offset = set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "20", True)
        self.assertEqual(
            self._refused(
                lambda: set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "1", True)
            ),
            {"": ALREADY_SET_OFF},
        )

        reverse_settlement(offset.settlement_id, "Gutschrift falsch zugeordnet")

        self.assertEqual(
            (balance_of(self.invoice).outstanding, balance_of(self.credit_note).outstanding), (D("476.00"), D("47.60"))
        )
        self.assertEqual(
            set_off_credit_note(self.credit_note.document_id, self.invoice.document_id, "47,60", True).amount,
            D("47.60"),
        )

    def test_a_refund_for_a_credit_note_is_money_that_comes_in(self) -> None:
        record_payment(self.invoice.document_id, "476", "16.11.2026", True)

        refund = record_payment(self.credit_note.document_id, "47,60", "25.11.2026", True)

        made = get_transaction(refund.transaction_id)
        self.assertEqual(
            (made.transaction_type, made.amount, made.category, made.counterparty),
            (OPERATING_INCOME, D("47.60"), "other_income", "Radteile Muster GmbH"),
        )
        self.assertEqual(get_invoice(self.credit_note.document_id).payment_status, PAID)
        euro = self._euro()
        self.assertEqual(
            (euro.operating_expense, euro.operating_income, euro.operating_result),
            (D("476.00"), D("47.60"), D("-428.40")),
        )
        self.assertEqual(
            self._refused(lambda: record_payment(self.credit_note.document_id, "1", "26.11.2026", True)),
            {"amount": NOTHING_OPEN},
        )

    def test_a_customer_pays_an_outgoing_invoice(self) -> None:
        outgoing = self._one("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES)
        self.assertEqual((outgoing.direction, outgoing.role), (OUTGOING, RECEIVABLE))

        received = record_payment(outgoing.document_id, "642,60", "26.11.2026", True)

        made = get_transaction(received.transaction_id)
        self.assertEqual(
            (made.transaction_type, made.category, made.counterparty),
            (OPERATING_INCOME, "services", "Kurierdienst Flink GmbH"),
        )
        self.assertEqual(self._euro().operating_income, D("642.60"))


class IsolationTests(_PaymentTestCase):
    def test_payments_stay_in_their_workspace(self) -> None:
        invoice = self._five_hundred()
        paid = record_payment(invoice.document_id, "200", "20.11.2026", True)
        first = self.workspace_id

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertEqual((list_settlements(), find_transactions()), ([], []))
        self.assertIn(
            "invoice_id", self._refused(lambda: record_payment(invoice.document_id, "100", "20.11.2026", True))
        )
        self.assertEqual(
            self._refused(lambda: reverse_settlement(paid.settlement_id, "fremd")), {"": NO_SUCH_SETTLEMENT}
        )

        self.user = BEN
        self.workspace_id = first
        for action in (
            list_settlements,
            lambda: record_payment(invoice.document_id, "100", "20.11.2026", True),
            lambda: reverse_settlement(paid.settlement_id, "fremd"),
            lambda: set_off_credit_note(invoice.document_id, invoice.document_id, "1", True),
        ):
            with self.assertRaises(WorkspaceAccessError):
                action()

        self.user = ANNA
        self.workspace_id = None
        self.assertEqual(
            self._refused(lambda: record_payment(invoice.document_id, "100", "20.11.2026", True)), {"": NOT_BUSINESS}
        )
        self.workspace_id = first
        self.assertEqual((balance_of(invoice).outstanding, len(find_transactions())), (D("300.00"), 1))


class StorageTests(_PaymentTestCase):
    def test_version_10_holds_the_payments_and_going_back_refuses_a_database_with_any(self) -> None:
        self.assertGreaterEqual(SCHEMA_VERSION, 10)
        business = workspace_database_path(ANNA, self.business.workspace_id)
        invoice = self._five_hundred()
        self.assertEqual(rollback_database(business, 9), SCHEMA_VERSION)
        self.assertEqual(balance_of(invoice).outstanding, D("500.00"))
        self.assertEqual(schema_version(business), SCHEMA_VERSION)

        paid = record_payment(invoice.document_id, "200", "20.11.2026", True)
        reverse_settlement(paid.settlement_id, "Test")

        # Also a reversed payment is history that an earlier version cannot keep.
        with self.assertRaises(database.Error):
            rollback_database(business, 9)
        self.assertEqual(schema_version(business), SCHEMA_VERSION)


def _invoices_app() -> None:
    from datetime import date

    from document_assistant.invoices_ui import render_invoices_page

    render_invoices_page(date(2026, 12, 1))


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 1))


@slow
class PageTests(_PaymentTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _opened(self, invoice: Invoice) -> AppTest:
        app = self._run(AppTest.from_function(_invoices_app, default_timeout=60))
        return self._run(app.button(key=f"invoice_open_list_{invoice.document_id}").click())

    def _text(self, app: AppTest) -> str:
        return "\n".join(element.value for element in [*app.markdown, *app.caption])

    def test_a_payment_is_confirmed_on_the_invoice_page_and_shows_in_the_cash_flow(self) -> None:
        invoice = self._five_hundred()
        app = self._opened(invoice)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(
            (metrics["Total"], metrics["Paid"], metrics["Outstanding"]), ("500,00 EUR", "0,00 EUR", "500,00 EUR")
        )
        self.assertIn("Payable · money the business owes", self._text(app))

        identifier = invoice.document_id
        app.text_input(key=f"pay_amount_{identifier}").set_value("200,00")
        app.date_input(key=f"pay_date_{identifier}").set_value(date(2026, 11, 20))
        app = self._run(app.button(key=f"pay_save_{identifier}").click())
        # Without the tick nothing is saved.
        self.assertEqual([error.value for error in app.error], [NEEDS_CONFIRMATION])
        self.assertEqual(find_transactions(), [])

        app.checkbox(key=f"pay_confirm_{identifier}").check()
        app = self._run(app.button(key=f"pay_save_{identifier}").click())

        self.assertEqual(app.success[0].value, "The payment was recorded and is in the cash flow once.")
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Paid"], metrics["Outstanding"]), ("200,00 EUR", "300,00 EUR"))
        self.assertEqual(self._euro().operating_expense, D("200.00"))
        [paid] = list_settlements(identifier)

        # The list of invoices shows what is open.
        app = self._run(AppTest.from_function(_invoices_app, default_timeout=60))
        self.assertIn("settled 200,00 EUR, outstanding 300,00 EUR", self._text(app))
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Open, to pay"], "300,00 EUR")
        cash = self._run(AppTest.from_function(_cash_app, default_timeout=60))
        self.assertIn("− 200,00 EUR", self._text(cash))

        app = self._opened(invoice)
        app.text_input(key=f"pay_reason_{paid.settlement_id}").set_value("Falscher Betrag")
        app = self._run(app.button(key=f"pay_reverse_{paid.settlement_id}").click())
        self.assertEqual(app.success[0].value, "The payment was reversed. The invoice is open again by this amount.")
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Outstanding"], "500,00 EUR")
        self.assertEqual(find_transactions(), [])
        self.assertIn("Reversed: Falscher Betrag", self._text(app))

    def test_the_page_links_a_transaction_entered_by_hand_instead_of_entering_it_twice(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        manual = add_transaction(_expense("30.11.2026", "476,00"))
        identifier = invoice.document_id

        app = self._opened(invoice)

        self.assertEqual(app.selectbox(key=f"pay_link_{identifier}").value, manual.transaction_id)
        self.assertIn("A transaction you entered may already be this payment.", self._text(app))
        app.checkbox(key=f"pay_confirm_{identifier}").check()
        app = self._run(app.button(key=f"pay_save_{identifier}").click())

        self.assertEqual([found.transaction_id for found in find_transactions()], [manual.transaction_id])
        self.assertEqual(get_invoice(identifier).payment_status, PAID)
        self.assertIn("Paid with a transaction you entered before", self._text(app))

    def test_a_credit_note_is_set_off_on_the_page(self) -> None:
        invoice = self._one("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES)
        credit_note = self._one("gutschrift.pdf", invoices_of.CREDIT_NOTE_LINES)
        identifier = invoice.document_id
        app = self._opened(invoice)

        self.assertEqual(app.selectbox(key=f"credit_with_{identifier}").value, credit_note.document_id)
        self.assertEqual(app.text_input(key=f"credit_amount_{identifier}").value, "47,60")
        app.checkbox(key=f"credit_confirm_{identifier}").check()
        app = self._run(app.button(key=f"credit_save_{identifier}").click())

        self.assertEqual(
            app.success[0].value, "The credit note was set off. No money moved, so the cash flow is unchanged."
        )
        self.assertEqual({metric.label: metric.value for metric in app.metric}["Outstanding"], "428,40 EUR")
        self.assertEqual(find_transactions(), [])


if __name__ == "__main__":
    unittest.main()
