"""Management cash-flow reports: monthly CSV, annual report, category summary, manifest, PDF, ZIP, label, access."""

import csv
import io
import json
import unittest
import zipfile
from datetime import date
from decimal import Decimal

import business_samples as samples
import invoice_samples as invoices_of
import pymupdf
from cash_flow_history import AS_OF, history, load_history, operating
from test_business_documents import ANNA, BEN
from test_cash_flow import _CashFlowTestCase, _entry

from document_assistant.cash_flow import (
    NOT_BUSINESS,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    PRIVATE_WITHDRAWAL,
    SIGNS,
    CashFlowError,
    add_transaction,
)
from document_assistant.cash_flow_comparison import YEAR_TO_DATE, compare_years
from document_assistant.cash_flow_comparison_report import REPORT_LABEL, comparison_csv, comparison_pdf
from document_assistant.cash_flow_csv import AMOUNT, COUNTERPARTY, DATE, DESCRIPTION, read_csv
from document_assistant.cash_flow_dashboard import IN_PROGRESS, NOT_RECORDED, NOT_YET
from document_assistant.cash_flow_import import Choices, ImportOptions, commit_import, preview_import
from document_assistant.cash_flow_reports import (
    ANNUAL_COLUMNS,
    CATEGORY_COLUMNS,
    HAS_DOCUMENT,
    IMPORTED_ONLY,
    MONTHLY_COLUMNS,
    NOTHING,
    ReportPeriod,
    annual_csv,
    build_report,
    category_csv,
    fingerprint,
    manifest,
    report_bundle,
    report_pdf,
    year_period,
)
from document_assistant.cash_flow_reports import monthly_csv as monthly
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.workspaces import create_business_workspace

YEAR_2026 = year_period(2026, AS_OF)


def _rows(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def _flow(start: date, end: date, sign: int) -> Decimal:
    return sum(
        (amount for day, kind, amount, _, _ in history() if start <= day <= end and SIGNS[kind] == sign), Decimal(0)
    )


class _ReportTestCase(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loaded = load_history()


class LabelTests(_ReportTestCase):
    def test_every_report_says_it_is_a_management_report_and_not_an_anlage_eur(self) -> None:
        report = build_report(YEAR_2026)
        comparison = compare_years(2025, 2026, AS_OF, YEAR_TO_DATE)
        for name, text in (
            ("monthly", monthly(report)),
            ("annual", annual_csv(report)),
            ("categories", category_csv(report)),
            ("comparison", comparison_csv(comparison)),
        ):
            with self.subTest(report=name):
                first = _rows(text)[0]
                self.assertEqual(first["section"], "label")
                self.assertEqual(first["note"], REPORT_LABEL)
        self.assertIn("not an official Anlage EÜR", REPORT_LABEL)
        self.assertIn("not a certified accounting statement", REPORT_LABEL)
        self.assertEqual(manifest(report)["label"], REPORT_LABEL)
        for data in (report_pdf(report), comparison_pdf(comparison)):
            with pymupdf.open("pdf", data) as document:
                first_page = document[0].get_text()
                every_page = [page.get_text() for page in document]
            self.assertIn("MANAGEMENT CASH-FLOW REPORT", first_page)
            self.assertIn("Anlage EÜR", first_page)
            self.assertTrue(all("Not a certified accounting statement" in text for text in every_page))


class MonthlyTests(_ReportTestCase):
    def test_every_month_has_the_figures_of_the_history_and_the_states_of_the_months(self) -> None:
        rows = _rows(monthly(build_report(YEAR_2026)))

        self.assertEqual(list(rows[0]), MONTHLY_COLUMNS)
        months = {row["month"]: row for row in rows if row["section"] == "month"}
        self.assertEqual(len(months), 12)
        november = months["2026-11"]
        received = _flow(date(2026, 11, 1), date(2026, 11, 30), 1)
        paid = _flow(date(2026, 11, 1), date(2026, 11, 30), -1)
        self.assertEqual((november["received"], november["paid"]), (str(received), str(paid)))
        self.assertEqual(november["net"], str(received - paid))
        self.assertEqual(november["internal_transfers"], "500.00")
        self.assertEqual(
            november["operating_expense"], str(operating(OPERATING_EXPENSE, date(2026, 11, 1), date(2026, 11, 30)))
        )
        self.assertEqual(months["2026-12"]["status"], IN_PROGRESS)
        total = next(row for row in rows if row["section"] == "total")
        self.assertEqual(total["received"], str(_flow(date(2026, 1, 1), AS_OF, 1)))
        self.assertEqual(
            total["operating_income"], str(operating(OPERATING_INCOME, date(2026, 1, 1), date(2026, 12, 31)))
        )
        self.assertEqual(
            months["2026-11"]["cumulative_net"],
            str(_flow(date(2026, 1, 1), date(2026, 11, 30), 1) - _flow(date(2026, 1, 1), date(2026, 11, 30), -1)),
        )
        source = rows[-1]
        self.assertEqual(source["section"], "source")
        self.assertIn(fingerprint(build_report(YEAR_2026).transactions), source["note"])
        self.assertTrue(any(row["section"] == "gap" for row in rows))
        # The same data gives the same file.
        self.assertEqual(monthly(build_report(YEAR_2026)), monthly(build_report(YEAR_2026)))

    def test_a_month_without_records_has_no_figures_not_zero(self) -> None:
        rows = _rows(monthly(build_report(ReportPeriod(date(2023, 11, 1), date(2024, 1, 31), AS_OF))))
        months = {row["month"]: row for row in rows if row["section"] == "month"}

        self.assertEqual((months["2023-11"]["status"], months["2023-11"]["received"]), (NOT_RECORDED, ""))
        self.assertEqual(months["2024-01"]["received"], str(_flow(date(2024, 1, 1), date(2024, 1, 31), 1)))
        later = _rows(monthly(build_report(ReportPeriod(date(2027, 1, 1), date(2027, 1, 31), AS_OF))))
        self.assertEqual([(row["status"], row["paid"]) for row in later if row["section"] == "month"], [(NOT_YET, "")])

    def test_a_bad_period_is_refused(self) -> None:
        for start, end in ((date(2026, 2, 1), date(2026, 1, 1)), (date(2000, 1, 1), date(2026, 1, 1))):
            with self.subTest(start=start), self.assertRaises(CashFlowError):
                build_report(ReportPeriod(start, end, AS_OF))


class AnnualTests(_ReportTestCase):
    def test_the_annual_report_has_categories_by_month_the_operating_result_and_the_other_movements(self) -> None:
        rows = _rows(annual_csv(build_report(year_period(2025, AS_OF))))
        start, end = date(2025, 1, 1), date(2025, 12, 31)

        self.assertEqual(list(rows[0]), ANNUAL_COLUMNS)
        by_item = {(row["section"], row["kind"], row["category_id"] or row["item"]): row for row in rows}
        materials = by_item[("category", "expense", "materials")]
        self.assertEqual(
            materials["03"],
            str(sum(a for d, _, a, c, _ in history() if c == "materials" and d.year == 2025 and d.month == 3)),
        )
        self.assertEqual(
            Decimal(materials["total"]),
            sum(a for d, _, a, c, _ in history() if c == "materials" and d.year == 2025),
        )
        income = by_item[("subtotal", "income", "total income")]
        expense = by_item[("subtotal", "expense", "total expense")]
        self.assertEqual(income["total"], str(operating(OPERATING_INCOME, start, end)))
        self.assertEqual(expense["total"], str(operating(OPERATING_EXPENSE, start, end)))
        result = next(row for row in rows if row["section"] == "result")
        self.assertEqual(
            Decimal(result["total"]), operating(OPERATING_INCOME, start, end) - operating(OPERATING_EXPENSE, start, end)
        )
        # March 2025: the repair of 5.000 makes the operating result negative.
        self.assertLess(Decimal(result["03"]), 0)
        withdrawals = by_item[("other", PRIVATE_WITHDRAWAL, "Private withdrawal")]
        self.assertEqual(withdrawals["total"], "12000.00")
        self.assertEqual(sum(Decimal(withdrawals[m]) for m in ANNUAL_COLUMNS[4:16]), Decimal("12000.00"))

    def test_an_annual_report_is_of_one_calendar_year(self) -> None:
        with self.assertRaises(ValueError):
            annual_csv(build_report(ReportPeriod(date(2025, 2, 1), date(2025, 12, 31), AS_OF)))


class CategoryTests(_ReportTestCase):
    def test_the_category_summary_has_totals_shares_and_monthly_averages(self) -> None:
        rows = _rows(category_csv(build_report(year_period(2025, AS_OF))))

        self.assertEqual(list(rows[0]), CATEGORY_COLUMNS)
        categories = {row["category_id"]: row for row in rows if row["section"] == "category"}
        rent = categories["rent"]
        self.assertEqual((rent["total"], rent["transactions"], rent["monthly_average"]), ("10800.00", "12", "900.00"))
        total = next(row for row in rows if row["section"] == "total")
        expenses = operating(OPERATING_EXPENSE, date(2025, 1, 1), date(2025, 12, 31))
        self.assertEqual(total["total"], str(expenses))
        self.assertEqual(sum(Decimal(row["total"]) for row in categories.values()), expenses)
        self.assertAlmostEqual(
            float(sum(Decimal(row["share_percent"]) for row in categories.values())), 100.0, delta=0.5
        )
        # The largest first.
        totals = [Decimal(row["total"]) for row in categories.values()]
        self.assertEqual(totals, sorted(totals, reverse=True))


class ManifestTests(_CashFlowTestCase):
    def test_the_manifest_names_what_each_transaction_rests_on_and_no_document_text(self) -> None:
        record = self._add("kontoauszug.pdf", samples.pdf(invoices_of.BANK_LINES)).document.document_id
        with_document = add_transaction(_entry("2026-11-03", OPERATING_EXPENSE, "10", "materials", document_id=record))
        without = add_transaction(_entry("2026-11-04", OPERATING_EXPENSE, "20", "materials"))
        text = "Datum;Betrag;Verwendungszweck;Empfänger\n05.11.2026;-30,00;Ketten;Radteile Muster GmbH\n"
        mapping = {DATE: "Datum", AMOUNT: "Betrag", DESCRIPTION: "Verwendungszweck", COUNTERPARTY: "Empfänger"}
        file = read_csv(text.encode("utf-8"), "bank.csv")
        batch = commit_import(file, mapping, ImportOptions(), Choices(), preview_import(file, mapping).token, True)

        found = manifest(build_report(ReportPeriod(date(2026, 11, 1), date(2026, 11, 30), AS_OF)))

        by_id = {entry["transaction_id"]: entry for entry in found["transactions"]}
        self.assertEqual(by_id[with_document.transaction_id]["evidence"], HAS_DOCUMENT)
        self.assertEqual(by_id[with_document.transaction_id]["document"], {"id": record, "file": "kontoauszug.pdf"})
        self.assertEqual(by_id[without.transaction_id]["evidence"], NOTHING)
        imported = next(entry for entry in found["transactions"] if entry["import"])
        self.assertEqual(imported["evidence"], IMPORTED_ONLY)
        self.assertEqual(imported["import"], {"batch_id": batch.batch_id, "file": "bank.csv", "line": 2})
        self.assertEqual(found["evidence_counts"][NOTHING], 1)
        self.assertEqual((found["period"], found["currency"]), ({"from": "2026-11-01", "to": "2026-11-30"}, "EUR"))
        dumped = json.dumps(found, ensure_ascii=False)
        for line in [line for line in invoices_of.BANK_LINES if len(line) > 12]:
            self.assertNotIn(line, dumped)


class PdfAndBundleTests(_ReportTestCase):
    def test_the_pdf_has_tables_and_a_page_of_charts(self) -> None:
        data = report_pdf(build_report(YEAR_2026))

        self.assertTrue(data.startswith(b"%PDF"))
        with pymupdf.open("pdf", data) as document:
            text = "\n".join(
                page.get_text(flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) for page in document
            )
            last = document[-1]
            charts = (last.get_text(), len(last.get_drawings()))
        self.assertIn("Cash flow report", text)
        self.assertIn("01.01.2026 – 31.12.2026", text)
        self.assertIn("Expenses by category", charts[0])
        self.assertIn("Cash received and paid by month", charts[0])
        self.assertGreater(charts[1], 20)

    def test_the_bundle_of_a_year_has_every_report_and_a_readme(self) -> None:
        data = report_bundle(YEAR_2026)

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            readme = archive.read("README.txt").decode("utf-8")
            annual = archive.read("cash-flow-annual-2026.csv").decode("utf-8")
        self.assertEqual(
            sorted(names),
            sorted(
                [
                    "README.txt",
                    "cash-flow-monthly-20260101-20261231.csv",
                    "cash-flow-expense-categories-20260101-20261231.csv",
                    "cash-flow-documents-manifest-20260101-20261231.json",
                    "cash-flow-report-20260101-20261231.pdf",
                    "cash-flow-annual-2026.csv",
                    "cash-flow-2025-vs-2026-ytd.csv",
                    "cash-flow-2025-vs-2026-ytd.pdf",
                ]
            ),
        )
        self.assertIn(REPORT_LABEL, readme)
        self.assertEqual(_rows(annual)[0]["note"], REPORT_LABEL)
        # The same data gives the same file.
        self.assertEqual(report_bundle(YEAR_2026, with_pdf=False), report_bundle(YEAR_2026, with_pdf=False))
        part = ReportPeriod(date(2026, 3, 1), date(2026, 5, 31), AS_OF)
        with zipfile.ZipFile(io.BytesIO(report_bundle(part, with_pdf=False))) as archive:
            self.assertEqual(len(archive.namelist()), 4)

    def test_text_a_spreadsheet_would_run_is_written_as_text(self) -> None:
        add_transaction(
            _entry("2026-11-30", OPERATING_EXPENSE, "1", "materials", '=HYPERLINK("http://example.invalid")')
        )
        from document_assistant.cash_flow_categories import rename_category

        rename_category("materials", "=1+1 Material")
        rows = _rows(category_csv(build_report(YEAR_2026)))
        self.assertIn("'=1+1 Material", [row["category"] for row in rows])


class AccessTests(_ReportTestCase):
    def test_personal_another_workspace_and_another_account_get_no_report_of_this_one(self) -> None:
        first = self.business.workspace_id

        self.workspace_id = None
        for action in (lambda: build_report(YEAR_2026), lambda: report_bundle(YEAR_2026)):
            with self.assertRaises(CashFlowError) as refused:
                action()
            self.assertEqual(refused.exception.problems, {"": NOT_BUSINESS})

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        other = build_report(YEAR_2026)
        self.assertEqual((other.transactions, other.received), ((), Decimal(0)))
        self.assertEqual(manifest(other)["transactions"], [])

        self.workspace_id = first
        self.user = BEN
        with self.assertRaises(WorkspaceAccessError):
            build_report(YEAR_2026)
        self.user = ANNA
        self.assertEqual(
            len(build_report(YEAR_2026).transactions), len([row for row in history() if row[0].year == 2026])
        )


if __name__ == "__main__":
    unittest.main()
