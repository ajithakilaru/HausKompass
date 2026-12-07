"""A payment advice, a receipt, or a cash report names the invoice it pays, but is no invoice."""

import unittest
from contextlib import closing

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from test_business_documents import ANNA
from test_cash_flow_documents import CASH_REPORT_LINES
from test_invoice_payments import _PaymentTestCase

from document_assistant.business_classifier import INVOICE, classify_text, record_category
from document_assistant.business_documents import (
    BANK,
    CONFIRMED,
    PAYMENT_RECORD,
    SUPPLIER_INVOICE,
    get_business_document,
    review_business_document,
)
from document_assistant.document_store import _connect
from document_assistant.invoice_checks import is_bank_record
from document_assistant.invoice_reading import records_out_of_invoices, sync_invoices
from document_assistant.invoices import list_invoices
from document_assistant.workspaces import workspace_database_path

# A customer's payment advice: it names the invoice it pays, its date and amount.
ADVICE_LINES = samples.letter(
    *invoices_of.SUPPLIER,
    samples.US,
    [
        "Zahlungsavis",
        "Wir haben heute folgende Rechnung überwiesen:",
        "Rechnungsnummer: 2026-031",
        "Rechnungsdatum: 12.11.2026",
        "Betrag: 642,60 EUR",
    ],
)
RECEIPT_LINES = samples.letter(
    *invoices_of.OURS,
    invoices_of.CUSTOMER,
    ["Quittung Q-2026-018", "Teilzahlung bar zu Rechnung 2026-031", "Betrag: 100,00 EUR"],
)
# A small cash sale: the invoice is the receipt too, and stays an invoice.
CASH_SALE_LINES = samples.letter(
    *invoices_of.OURS,
    invoices_of.CUSTOMER,
    ["Rechnung / Quittung", "Rechnungsnummer: 2026-050", "Gesamtbetrag: 35,00 EUR", "Bar erhalten."],
)


def _text(lines: list[str]) -> str:
    return "\n".join(lines)


class ClassifyTests(unittest.TestCase):
    def test_the_title_tells_a_payment_record_from_the_invoice_it_names(self) -> None:
        self.assertEqual(classify_text(_text(ADVICE_LINES)).category, PAYMENT_RECORD)
        self.assertEqual(classify_text(_text(RECEIPT_LINES)).category, PAYMENT_RECORD)
        self.assertEqual(classify_text(_text(CASH_REPORT_LINES)).category, PAYMENT_RECORD)
        self.assertEqual(classify_text(_text(invoices_of.BANK_LINES)).category, BANK)
        # Invoices stay invoices, also one that is the receipt of a cash sale.
        self.assertEqual(classify_text(_text(CASH_SALE_LINES)).category, INVOICE)
        self.assertEqual(classify_text(_text(invoices_of.SUPPLIER_LINES)).category, INVOICE)

    def test_the_file_name_names_it_too(self) -> None:
        self.assertEqual(record_category("", "REV-003_Zahlungsavis_REV-001.pdf"), PAYMENT_RECORD)
        self.assertEqual(record_category("", "FIN-001_Kontoauszug_November_2026.pdf"), BANK)
        self.assertEqual(record_category("", "Rechnung_Quittung_Barverkauf.pdf"), "")
        self.assertEqual(record_category("", "INV-001_Lieferantenrechnung.pdf"), "")


class InboxTests(_PaymentTestCase):
    def test_a_payment_advice_and_a_receipt_are_payment_records_not_invoices(self) -> None:
        self._add("REV-003_Zahlungsavis_REV-001.pdf", samples.pdf(ADVICE_LINES))
        receipt = self._add("REV-004_Quittung_Teilzahlung_REV-002.pdf", samples.pdf(RECEIPT_LINES)).document
        self._add("kundenrechnung.pdf", samples.pdf(invoices_of.CUSTOMER_LINES))

        self.assertEqual([invoice.filename for invoice in list_invoices()], ["kundenrechnung.pdf"])
        self.assertEqual(receipt.category, PAYMENT_RECORD)
        # Kept as evidence that an invoice was paid, as a bank record is.
        self.assertTrue(is_bank_record(receipt))

    def test_documents_read_as_invoices_before_are_moved_unless_a_person_decided_or_payments_are_recorded(
        self,
    ) -> None:
        advice = self._add("zahlungsavis.pdf", samples.pdf(ADVICE_LINES)).document.document_id
        receipt = self._add("quittung.pdf", samples.pdf(RECEIPT_LINES)).document.document_id
        invoice = self._add("kundenrechnung.pdf", samples.pdf(invoices_of.CUSTOMER_LINES)).document.document_id
        # As an earlier version of the app saved them: in the invoices.
        with closing(_connect(workspace_database_path(ANNA, self.business.workspace_id))) as connection, connection:
            connection.execute(
                "UPDATE business_documents SET category = ? WHERE document_id IN (?, ?)",
                (SUPPLIER_INVOICE, advice, receipt),
            )
        sync_invoices()
        review_business_document(receipt, SUPPLIER_INVOICE, get_business_document(receipt).direction)
        self.assertEqual(len(list_invoices()), 3)

        self.assertEqual(records_out_of_invoices(), 1)

        self.assertEqual(get_business_document(advice).category, PAYMENT_RECORD)
        self.assertEqual(sorted(invoice.document_id for invoice in list_invoices()), sorted([receipt, invoice]))
        self.assertEqual(get_business_document(receipt).review_status, CONFIRMED)
        self.assertEqual(records_out_of_invoices(), 0)


if __name__ == "__main__":
    unittest.main()
