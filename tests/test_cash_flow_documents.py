"""Transactions imported from the bank statements and cash reports in the documents of a workspace."""

import unittest
from datetime import date
from decimal import Decimal

import business_samples as samples
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_cash_flow_import import _ImportTestCase

from document_assistant.cash_flow import INTERNAL_TRANSFER, OPERATING_EXPENSE, OPERATING_INCOME, PRIVATE_WITHDRAWAL
from document_assistant.cash_flow_documents import (
    MAPPING,
    Booking,
    read_bookings,
    statement_csv,
    statements_in_documents,
)
from document_assistant.cash_flow_import import READY, ImportOptions, commit_import, list_imports, preview_import
from document_assistant.cash_flow_import import Choices as ImportChoices
from document_assistant.cash_flow_queries import find_transactions

D = Decimal

# A bank statement as its table is read: one cell to a line, over two pages.
STATEMENT_LINES = [
    "Kontoauszug Nr. 11/2026",
    "Alter Kontostand am 31.10.2026:",
    "1.487,01 EUR",
    "Summe Gutschriften:",
    "345,00 EUR",
    "Buchung",
    "Wert",
    "Vorgang / Verwendungszweck",
    "Betrag",
    "02.11.2026",
    "02.11.2026",
    "Miete 11/2026 GMV-2025-023",
    "Gartenhof Verwaltung Muster",
    "GmbH",
    "-450,00",
    "06.11.2026",
    "06.11.2026",
    "Maßanfertigung",
    "Privatkundin",
    "+285,00",
    "SYNTHETISCH - kein echtes Dokument",
    # The letterhead at the foot of the page has a date, but no booking.
    "Datum",
    "01.12.2026",
    "Telefon",
    "030 23125 779",
    "E-Mail",
    "service@testbank.example",
    "Marktplatz 3",
    "00761 Musterbach",
    "Vorstand: Jonas Probe",
    "Seite 1 von 2",
    "[Page 2]",
    "Buchung",
    "20.11.2026",
    "20.11.2026",
    "Rechnung MKS-2026-041 Henna",
    "Herbstfest 31.10.2026",
    "Festsaal Rosengarten Muster GmbH",
    "+650,00",
    "27.11.2026",
    "27.11.2026",
    "Bareinzahlung Kasse (Geldtransit)",
    "+300,00",
    "30.11.2026",
    "30.11.2026",
    "Privatentnahme Lebenshaltung",
    "-1.100,00",
]
# A cash report: amounts without a sign, each followed by the balance after it.
CASH_REPORT_LINES = [
    "Kassenbericht November 2026",
    "Anfangsbestand am 01.11.2026:",
    "298,66 EUR",
    "Datum",
    "Beleg",
    "Einnahme",
    "Ausgabe",
    "Bestand",
    "07.11.2026",
    "KB-2026-N01",
    "Verkauf Henna-Kegel-Sets",
    "45,00",
    "343,66",
    "21.11.2026",
    "KB-2026-N04",
    "Standgebühr Lichterfest-Markt",
    "21.11.2026",
    "35,00",
    "308,66",
    "27.11.2026",
    "TR-202611-A",
    "Bareinzahlung auf Geschäftskonto (Geldtransit)",
    "300,00",
    "8,66",
]


class ReadingTests(unittest.TestCase):
    def test_a_statement_read_cell_by_cell_gives_each_booking_with_its_sign_and_text(self) -> None:
        statement = read_bookings("\n".join(STATEMENT_LINES))

        self.assertEqual(
            [(booking.day, booking.amount, booking.type_word) for booking in statement.bookings],
            [
                (date(2026, 11, 2), D("-450.00"), "Ausgabe"),
                (date(2026, 11, 6), D("285.00"), "Einnahme"),
                (date(2026, 11, 20), D("650.00"), "Einnahme"),
                # Words of the text name the type: a transfer of its own money, a private withdrawal.
                (date(2026, 11, 27), D("300.00"), "Umbuchung"),
                (date(2026, 11, 30), D("-1100.00"), "Privatentnahme"),
            ],
        )
        self.assertEqual(statement.bookings[0].text, "Miete 11/2026 GMV-2025-023 Gartenhof Verwaltung Muster GmbH")
        # A date in the text stays in the text.
        self.assertIn("Herbstfest 31.10.2026", statement.bookings[2].text)
        self.assertEqual(statement.left_out, 0)

    def test_amounts_without_a_sign_are_told_by_the_balance_after_them(self) -> None:
        statement = read_bookings("\n".join(CASH_REPORT_LINES))

        self.assertEqual(
            [(booking.amount, booking.type_word) for booking in statement.bookings],
            [(D("45.00"), "Einnahme"), (D("-35.00"), "Ausgabe"), (D("-300.00"), "Umbuchung")],
        )
        self.assertEqual(statement.bookings[1].text, "KB-2026-N04 Standgebühr Lichterfest-Markt 21.11.2026")

    def test_a_booking_on_one_line_is_read_too(self) -> None:
        statement = read_bookings("\n".join(invoices_of.BANK_LINES))

        self.assertEqual(
            statement.bookings,
            (
                Booking(date(2026, 11, 16), D("-476.00"), "Radteile Muster GmbH"),
                Booking(date(2026, 11, 18), D("-1476.00"), "Miete November"),
            ),
        )

    def test_a_deposit_is_paid_or_returned_by_its_sign(self) -> None:
        self.assertEqual(Booking(date(2026, 3, 1), D("-1140.00"), "Mietkaution Atelier").type_word, "Kaution")
        self.assertEqual(
            Booking(date(2027, 3, 1), D("1140.00"), "Rückzahlung Mietkaution").type_word, "Kautionsrückzahlung"
        )

    def test_an_amount_whose_direction_is_not_shown_is_left_out_and_counted(self) -> None:
        # No sign and no balance: whether it came in or went out is not known.
        statement = read_bookings("\n".join(["Datum", "03.11.2026", "Materialeinkauf", "89,90", "Ende"]))

        self.assertEqual((statement.bookings, statement.left_out), ((), 1))
        # Letters and invoices list no bookings.
        self.assertEqual(read_bookings("\n".join(invoices_of.SUPPLIER_LINES)).bookings, ())

    def test_the_bookings_are_written_as_a_csv_file_the_import_reads(self) -> None:
        file = statement_csv("kontoauszug-11.pdf", read_bookings("\n".join(STATEMENT_LINES)))

        self.assertEqual(file.filename, "kontoauszug-11.pdf.csv")
        self.assertEqual(file.headers(1), tuple(MAPPING.values()))
        self.assertEqual(
            [cells for _, cells in file.rows(1)][-1],
            ("30.11.2026", "-1.100,00", "Privatentnahme", "Privatentnahme Lebenshaltung"),
        )


class DocumentImportTests(_ImportTestCase):
    def test_a_bank_statement_in_the_inbox_is_imported_after_the_preview_and_can_be_rolled_back(self) -> None:
        self._add("kontoauszug-11-2026.pdf", samples.pdf(STATEMENT_LINES[:20]))
        self._add("lieferantenrechnung.pdf", samples.pdf(invoices_of.SUPPLIER_LINES))

        [(document, statement)] = statements_in_documents()
        self.assertEqual(document.filename, "kontoauszug-11-2026.pdf")
        file = statement_csv(document.filename, statement)
        preview = preview_import(file, MAPPING, ImportOptions())
        self.assertEqual([row.status for row in preview.rows], [READY, READY])
        self.assertEqual(find_transactions(), [])

        batch = commit_import(file, MAPPING, ImportOptions(), ImportChoices(), preview.token, True)

        saved = sorted(find_transactions(), key=lambda found: found.transaction_date)
        self.assertEqual(
            [(found.transaction_type, found.amount) for found in saved],
            [(OPERATING_EXPENSE, D("450.00")), (OPERATING_INCOME, D("285.00"))],
        )
        self.assertEqual(list_imports()[0].filename, "kontoauszug-11-2026.pdf.csv")
        # Read the same document again: the rows are found as possible duplicates.
        again = preview_import(file, MAPPING, ImportOptions())
        self.assertNotIn(READY, [row.status for row in again.rows])
        self.assertEqual(batch.imported, 2)

    def test_types_from_the_words_are_saved(self) -> None:
        self._add("kontoauszug.pdf", samples.pdf(STATEMENT_LINES[32:]))
        [(document, statement)] = statements_in_documents()
        file = statement_csv(document.filename, statement)
        preview = preview_import(file, MAPPING, ImportOptions())

        commit_import(file, MAPPING, ImportOptions(), ImportChoices(), preview.token, True)

        self.assertEqual(
            sorted(found.transaction_type for found in find_transactions()),
            sorted([OPERATING_INCOME, INTERNAL_TRANSFER, PRIVATE_WITHDRAWAL]),
        )


def _import_app() -> None:
    from document_assistant.cash_flow_import_ui import render_import

    render_import()


@slow
class DocumentPageTests(_ImportTestCase):
    def test_the_import_tab_offers_the_documents_and_imports_after_confirmation(self) -> None:
        app = AppTest.from_function(_import_app, default_timeout=60).run()
        app = app.radio(key="cfi_source").set_value("documents").run()
        self.assertIn("No document in this workspace lists bookings to import.", app.info[0].value)

        self._add("kontoauszug-11-2026.pdf", samples.pdf(STATEMENT_LINES[:20]))
        app = app.run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.selectbox(key="cfi_document").options, ["kontoauszug-11-2026.pdf · 2 booking(s)"])
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual((metrics["Ready"], metrics["Will be imported"]), ("2", "2"))
        confirm = next(box for box in app.checkbox if box.key and box.key.startswith("cfi_confirm_"))
        app = confirm.check().run()
        app = app.button(key="cfi_commit").click().run()

        self.assertEqual(len(find_transactions()), 2)
        self.assertIn("Imported 2 transaction(s)", app.success[0].value)


if __name__ == "__main__":
    unittest.main()
