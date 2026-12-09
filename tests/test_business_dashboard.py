"""The business dashboard: its figures, filters, and comparisons, and the export for the tax adviser."""

import csv
import hashlib
import io
import json
import unittest
import zipfile
from datetime import date
from decimal import Decimal

import business_samples as samples
import contract_samples as contracts_of
import database_key  # noqa: F401  (a key for the temporary test databases)
import invoice_samples as invoices_of
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_chat import DOCUMENTS
from test_business_documents import ANNA, BEN, _InboxTestCase

from document_assistant.business_dashboard_ui import NOT_ACCOUNTING, QUESTION_KEY
from document_assistant.business_documents import (
    COMMERCIAL_RENT,
    E_INVOICE,
    LIABILITY_INSURANCE,
    REMINDER_OR_CREDIT,
    SUPPLIER_INVOICE,
    TAX_OFFICE,
)
from document_assistant.business_events import SNOOZED, TO_DO, list_events
from document_assistant.business_export import (
    CSV_COLUMNS,
    DEFAULT_CATEGORIES,
    _text,
    build_export,
    invoices_csv,
    selected,
)
from document_assistant.business_insights import (
    ALL_TIME,
    LAST_MONTH,
    LAST_YEAR,
    THIS_MONTH,
    THIS_YEAR,
    build_dashboard,
    month_end,
    month_start,
    range_of,
)
from document_assistant.business_profile import save_profile
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.invoices import OPEN, PAID, PARTLY_PAID, list_invoices, set_payment_status

TODAY = date(2026, 12, 1)
NOVEMBER = (date(2026, 11, 1), date(2026, 11, 30))


class _DashboardTestCase(_InboxTestCase):
    def setUp(self) -> None:
        super().setUp()
        save_profile(samples.PROFILE)
        # The files as they are uploaded: a PDF made twice from the same lines differs in its ID.
        self.files = {name: samples.pdf(lines) for name, lines in DOCUMENTS.items()}
        self.ids = {name: self._add(name, data).document.document_id for name, data in self.files.items()}


class PeriodTests(unittest.TestCase):
    def test_presets_give_whole_months_and_years(self) -> None:
        self.assertEqual(range_of(THIS_MONTH, TODAY), (date(2026, 12, 1), date(2026, 12, 31)))
        self.assertEqual(range_of(LAST_MONTH, TODAY), NOVEMBER)
        self.assertEqual(range_of(LAST_MONTH, date(2027, 1, 15)), (date(2026, 12, 1), date(2026, 12, 31)))
        self.assertEqual(range_of(THIS_YEAR, TODAY), (date(2026, 1, 1), date(2026, 12, 31)))
        self.assertEqual(range_of(LAST_YEAR, TODAY), (date(2025, 1, 1), date(2025, 12, 31)))
        self.assertEqual(range_of(ALL_TIME, TODAY), (None, None))
        self.assertEqual(month_start(date(2026, 1, 20), 2), date(2025, 11, 1))
        self.assertEqual(month_end(date(2028, 2, 3)), date(2028, 2, 29))


class FigureTests(_DashboardTestCase):
    def test_invoices_are_counted_once_with_credit_notes_and_without_reminders(self) -> None:
        dashboard = build_dashboard(TODAY)

        self.assertEqual(dashboard.all_documents, len(DOCUMENTS))
        incoming, outgoing = dashboard.incoming, dashboard.outgoing
        # 476,00 - 47,60 + 238,00: the second file of the first invoice is not counted again.
        self.assertEqual(
            (incoming.count, incoming.net, incoming.vat, incoming.gross),
            (3, Decimal("560.00"), Decimal("106.40"), Decimal("666.40")),
        )
        self.assertEqual((outgoing.count, outgoing.gross), (1, Decimal("642.60")))
        # The list of invoices still shows every file.
        self.assertEqual(len(dashboard.invoices), 5)

    def test_what_the_person_confirmed_is_kept_apart_from_what_nobody_said(self) -> None:
        before = build_dashboard(TODAY)
        # Nobody has given any invoice a status: everything is an estimate, nothing is confirmed.
        self.assertEqual(
            (before.outgoing.marked_paid, before.outgoing.confirmed_open, before.outgoing.without_status),
            (Decimal(0), Decimal(0), Decimal("642.60")),
        )
        self.assertEqual((before.incoming.without_status, before.incoming.without_status_count), (Decimal("666.40"), 3))

        set_payment_status(self.ids["kundenrechnung.pdf"], PAID, confirmed_by_user=True)
        set_payment_status(self.ids["buerobedarf.pdf"], OPEN)
        after = build_dashboard(TODAY)

        # Revenue invoiced stays what it was; what was received is what the person confirmed.
        self.assertEqual((after.outgoing.gross, after.outgoing.marked_paid), (Decimal("642.60"), Decimal("642.60")))
        self.assertEqual(after.outgoing.without_status, Decimal(0))
        self.assertEqual((after.incoming.confirmed_open, after.incoming.marked_paid), (Decimal("238.00"), Decimal(0)))
        self.assertEqual(after.incoming.without_status, Decimal("428.40"))

    def test_a_partial_payment_is_split_into_what_is_paid_and_what_is_open(self) -> None:
        set_payment_status(self.ids["kundenrechnung.pdf"], PARTLY_PAID, confirmed_by_user=True, paid_amount="200,00")

        outgoing = build_dashboard(TODAY).outgoing
        self.assertEqual((outgoing.marked_paid, outgoing.confirmed_open), (Decimal("200.00"), Decimal("442.60")))

    def test_the_period_selects_invoices_by_their_invoice_date(self) -> None:
        november = build_dashboard(TODAY, *NOVEMBER)
        december = build_dashboard(TODAY, *range_of(THIS_MONTH, TODAY))

        self.assertEqual((november.incoming.gross, november.outgoing.gross), (Decimal("666.40"), Decimal("642.60")))
        self.assertEqual((december.incoming.count, december.incoming.gross, december.invoices), (0, Decimal(0), []))
        self.assertEqual(len(november.invoices), 5)
        # Deadlines and recurring costs are about now, whatever the period.
        self.assertEqual(len(december.upcoming), len(november.upcoming))
        self.assertEqual(len(december.recurring), len(november.recurring))

    def test_the_categories_select_documents_and_invoices(self) -> None:
        suppliers = build_dashboard(TODAY, categories=[SUPPLIER_INVOICE])

        self.assertEqual({invoice.category for invoice in suppliers.invoices}, {SUPPLIER_INVOICE})
        # Without the credit note, which is in another category.
        self.assertEqual((suppliers.incoming.count, suppliers.incoming.gross), (2, Decimal("714.00")))
        self.assertEqual(suppliers.outgoing.count, 0)
        self.assertEqual({document.category for document in suppliers.documents}, {SUPPLIER_INVOICE})
        letters = build_dashboard(TODAY, categories=[TAX_OFFICE])
        self.assertEqual(
            {document.filename for document in letters.documents}, {"bescheid.pdf", "belege-anforderung.pdf"}
        )
        self.assertEqual(letters.incoming.count, 0)

    def test_costs_are_given_by_the_vat_treatment_the_invoices_state(self) -> None:
        small = self._add("kleinunternehmer.pdf", samples.pdf(invoices_of.SMALL_BUSINESS_LINES)).document
        invoice = next(found for found in list_invoices() if found.document_id == small.document_id)
        rows = {row.treatment: row for row in build_dashboard(TODAY).vat_rows}

        standard = rows["standard"]
        self.assertEqual(
            (standard.count, standard.net, standard.vat, standard.gross),
            (3, Decimal("560.00"), Decimal("106.40"), Decimal("666.40")),
        )
        if invoice.direction == "incoming":
            # An invoice under the small-business rule states no VAT, and none is added.
            self.assertEqual(rows["small_business"].vat, Decimal(0))
            self.assertEqual(rows["small_business"].count, 1)
        self.assertEqual(sum(row.count for row in rows.values()), build_dashboard(TODAY).incoming.count)

    def test_months_and_years_are_compared_by_invoice_date(self) -> None:
        dashboard = build_dashboard(TODAY)

        # December so far against November; 2026 up to today against the same days of 2025.
        self.assertEqual(
            (dashboard.month_incoming.current, dashboard.month_incoming.previous), (Decimal(0), Decimal("666.40"))
        )
        self.assertEqual(dashboard.month_incoming.change, Decimal("-666.40"))
        self.assertEqual(
            (dashboard.month_outgoing.previous, dashboard.month_outgoing.change),
            (Decimal("642.60"), Decimal("-642.60")),
        )
        self.assertEqual(
            (dashboard.year_incoming.current, dashboard.year_incoming.previous), (Decimal("666.40"), Decimal(0))
        )
        self.assertEqual(len(dashboard.months), 12)
        self.assertEqual(
            dashboard.months[-2:],
            [("2026-11", Decimal("666.40"), Decimal("642.60")), ("2026-12", Decimal(0), Decimal(0))],
        )
        self.assertEqual(dashboard.months[0][0], "2026-01")

    def test_an_invoice_without_a_date_is_named_and_left_out_of_dated_figures(self) -> None:
        undated = [line for line in invoices_of.SUPPLIER_LINES if "Rechnungsdatum" not in line]
        undated = [line.replace("RT-2026-0815", "RT-2026-0999") for line in undated]
        self._add("ohne-datum.pdf", samples.pdf(undated))

        dashboard = build_dashboard(TODAY, *NOVEMBER)
        self.assertEqual([invoice.filename for invoice in dashboard.undated], ["ohne-datum.pdf"])
        self.assertEqual(dashboard.incoming.gross, Decimal("666.40"))


class OverviewTests(_DashboardTestCase):
    def test_deadlines_renewals_reviews_and_recent_documents_are_listed(self) -> None:
        dashboard = build_dashboard(TODAY)

        upcoming = {(event.filename, event.due_date) for event in dashboard.upcoming}
        self.assertIn(("bescheid.pdf", date(2026, 12, 10)), upcoming)
        self.assertIn(("belege-anforderung.pdf", date(2026, 12, 15)), upcoming)
        self.assertIn(("buerobedarf.pdf", date(2026, 12, 15)), upcoming)
        # Overdue is upcoming too; a renewal in January is within 30 days... of December 1? No: 31 days.
        self.assertTrue(all((event.due_date - TODAY).days <= 30 for event in dashboard.upcoming if event.due_date))
        self.assertEqual(
            [(event.filename, event.due_date) for event in dashboard.renewals],
            [("versicherungsschein.pdf", date(2027, 1, 1))],
        )
        # The lease has no address block, so its direction is unknown and it waits for a person.
        self.assertIn("gewerbemietvertrag.pdf", {document.filename for document in dashboard.needs_review})
        self.assertEqual(len(dashboard.recent), 8)

    def test_recurring_expenses_are_what_contracts_state_and_a_years_amount_is_an_estimate(self) -> None:
        costs = {(cost.held.source.filename, cost.held.fact.name): cost for cost in build_dashboard(TODAY).recurring}

        # The premium as the change notice states it; rent and service charges of the lease; no deposit.
        self.assertEqual(
            {key: (cost.held.fact.value, cost.held.fact.period, cost.per_year) for key, cost in costs.items()},
            {
                ("nachtrag.pdf", "premium"): ("540.00", "yearly", Decimal("540.00")),
                ("gewerbemietvertrag.pdf", "rent"): ("1200.00", "monthly", Decimal("14400.00")),
                ("gewerbemietvertrag.pdf", "service_charges"): ("250.00", "monthly", Decimal("3000.00")),
            },
        )
        self.assertFalse(any(cost.income for cost in costs.values()))
        self.assertEqual(costs[("nachtrag.pdf", "premium")].held.fact.quote, "Jahresbeitrag neu: 540,00 EUR")

    def test_a_contract_in_which_the_business_is_paid_is_not_an_expense(self) -> None:
        paid = [
            "SYNTHETISCH - kein echtes Dokument",
            "Rahmenvertrag über Wartungsleistungen",
            "Vertragsnummer: RV-2026-07",
            "zwischen Kurierdienst Flink GmbH (Auftraggeber)",
            "und Beispiel Fahrradwerkstatt (Auftragnehmer)",
            "§ 2 Vergütung: monatlich 300,00 EUR",
        ]
        self._add("rahmenvertrag.pdf", samples.pdf(paid))
        self._add("dienstleistungsvertrag.pdf", samples.pdf(contracts_of.SERVICE_LINES))

        fees = {
            cost.held.source.filename: cost for cost in build_dashboard(TODAY).recurring if cost.held.fact.name == "fee"
        }
        self.assertTrue(fees["rahmenvertrag.pdf"].income)
        self.assertFalse(fees["dienstleistungsvertrag.pdf"].income)
        self.assertEqual(fees["dienstleistungsvertrag.pdf"].per_year, Decimal("2160.00"))


class ExportTests(_DashboardTestCase):
    def _archive(self, *arguments, **options) -> zipfile.ZipFile:
        return zipfile.ZipFile(io.BytesIO(build_export(*arguments, **options)))

    def test_the_csv_has_one_row_for_each_invoice_with_status_and_vat_treatment(self) -> None:
        set_payment_status(self.ids["kundenrechnung.pdf"], PAID, confirmed_by_user=True)
        rows = list(csv.DictReader(io.StringIO(invoices_csv(list_invoices()))))

        self.assertEqual(tuple(rows[0]), CSV_COLUMNS)
        by_file = {row["document"]: row for row in rows}
        self.assertEqual(
            set(by_file),
            {"lieferantenrechnung.pdf", "kopie.pdf", "gutschrift.pdf", "buerobedarf.pdf", "kundenrechnung.pdf"},
        )
        office = by_file["buerobedarf.pdf"]
        self.assertEqual(
            (
                office["number"],
                office["invoice_date"],
                office["due_date"],
                office["net"],
                office["vat_amount"],
                office["gross"],
            ),
            ("BB-2026-0990", "2026-11-20", "2026-12-15", "200.00", "38.00", "238.00"),
        )
        self.assertEqual((office["direction"], office["vat_treatment"]), ("incoming", "VAT is shown"))
        self.assertEqual(
            (office["payment_status"], office["payment_status_set_by_user"]), ("Payment status not known", "no")
        )
        paid = by_file["kundenrechnung.pdf"]
        self.assertEqual((paid["payment_status"], paid["payment_status_set_by_user"]), ("Paid", "yes"))
        self.assertEqual(by_file["gutschrift.pdf"]["kind"], "Credit note")
        self.assertEqual(by_file["kopie.pdf"]["possible_duplicate_of"], "lieferantenrechnung.pdf")

    def test_text_that_a_spreadsheet_would_run_is_made_harmless_and_amounts_stay_numbers(self) -> None:
        self.assertEqual(_text("=HYPERLINK(1)"), "'=HYPERLINK(1)")
        self.assertEqual(_text("+49 30 1234"), "'+49 30 1234")
        self.assertEqual(_text("@cmd"), "'@cmd")
        self.assertEqual(_text("-Muster GmbH"), "'-Muster GmbH")
        self.assertEqual(_text("-47.60"), "-47.60")
        self.assertEqual(_text("Radteile Muster GmbH"), "Radteile Muster GmbH")

    def test_the_zip_holds_the_documents_the_csv_and_a_manifest_with_sources(self) -> None:
        archive = self._archive(*NOVEMBER, [SUPPLIER_INVOICE, REMINDER_OR_CREDIT])
        names = archive.namelist()

        self.assertEqual(
            sorted(name for name in names if "/" not in name), ["README.txt", "invoices.csv", "manifest.json"]
        )
        self.assertEqual(len([name for name in names if name.startswith("documents/")]), 4)
        manifest = json.loads(archive.read("manifest.json"))
        self.assertEqual(manifest["period"], {"from": "2026-11-01", "to": "2026-11-30"})
        self.assertEqual(
            {entry["filename"] for entry in manifest["documents"]},
            {"lieferantenrechnung.pdf", "kopie.pdf", "gutschrift.pdf", "buerobedarf.pdf"},
        )
        # Every file is named with its hash, and the hash is that of the file in the ZIP.
        for entry in manifest["documents"]:
            for held in entry["files"]:
                data = archive.read(held["path"])
                self.assertEqual((hashlib.sha256(data).hexdigest(), len(data)), (held["sha256"], held["bytes"]))
        table = archive.read("invoices.csv")
        self.assertEqual(manifest["invoices_csv"]["sha256"], hashlib.sha256(table).hexdigest())
        self.assertEqual(manifest["invoices_csv"]["rows"], 4)
        # Each value of an invoice comes with the page and line it was read from.
        office = next(entry for entry in manifest["documents"] if entry["filename"] == "buerobedarf.pdf")
        gross = next(value for value in office["invoice_values"] if value["field"] == "gross")
        self.assertEqual((gross["value"], gross["page"], gross["passage"]), ("238.00", 1, "Gesamtbetrag: 238,00 EUR"))
        self.assertFalse(gross["corrected_by_user"])
        rows = list(csv.DictReader(io.StringIO(table.decode("utf-8"))))
        self.assertIn(next(row["file_in_export"] for row in rows if row["document"] == "buerobedarf.pdf"), names)
        readme = archive.read("README.txt").decode("utf-8")
        self.assertIn("keine Buchführung, keine Steuererklärung und keine", readme)
        self.assertIn("not bookkeeping, not a tax return, and not a cash-flow statement", readme)

    def test_the_saved_pdf_is_the_uploaded_one_and_structured_invoices_keep_their_xml(self) -> None:
        self._add("xrechnung.xml", samples.XRECHNUNG)
        archive = self._archive(None, None, [SUPPLIER_INVOICE, E_INVOICE])

        [office] = [name for name in archive.namelist() if name.endswith("buerobedarf.pdf")]
        self.assertEqual(archive.read(office), self.files["buerobedarf.pdf"])
        [xml] = [name for name in archive.namelist() if name.startswith("invoice-xml/")]
        self.assertEqual(archive.read(xml), samples.XRECHNUNG)

    def test_only_the_categories_chosen_are_exported(self) -> None:
        documents, invoices = selected(None, None, DEFAULT_CATEGORIES)
        categories = {document.category for document in documents}

        self.assertNotIn(COMMERCIAL_RENT, categories)
        self.assertNotIn(LIABILITY_INSURANCE, categories)
        self.assertIn("kontoauszug.pdf", {document.filename for document in documents})
        self.assertEqual(len(invoices), 5)
        self.assertEqual(selected(None, None, []), ([], []))
        archive = self._archive(None, None, [COMMERCIAL_RENT])
        self.assertEqual(
            [name for name in archive.namelist() if name.startswith("documents/")][0][-22:], "gewerbemietvertrag.pdf"
        )
        self.assertEqual(archive.read("invoices.csv").decode("utf-8").strip(), ",".join(CSV_COLUMNS))

    def test_the_dashboard_and_the_export_see_only_the_open_workspace(self) -> None:
        self.workspace_id = None
        self.assertEqual(build_dashboard(TODAY).all_documents, 0)
        self.assertEqual(selected(None, None, DEFAULT_CATEGORIES), ([], []))
        self.user, self.workspace_id = BEN, self.business.workspace_id
        with self.assertRaises(WorkspaceAccessError):
            build_dashboard(TODAY)
        with self.assertRaises(WorkspaceAccessError):
            build_export(None, None)
        self.user = ANNA
        self.assertEqual(build_dashboard(TODAY).all_documents, len(DOCUMENTS))


def _dashboard_app(user_id: str, workspace_id: str) -> None:
    from datetime import date

    from document_assistant.business_dashboard_ui import render_business_dashboard
    from document_assistant.workspaces import BUSINESS, Workspace

    render_business_dashboard(
        Workspace(workspace_id, BUSINESS, "Beispiel Fahrradwerkstatt"), user_id, date(2026, 12, 1)
    )


@slow
class DashboardPageTests(_DashboardTestCase):
    def _page(self) -> AppTest:
        app = AppTest.from_function(_dashboard_app, args=(ANNA, self.business.workspace_id), default_timeout=90).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _run(self, app: AppTest) -> AppTest:
        app.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_the_page_shows_every_component_and_says_what_it_is_not(self) -> None:
        app = self._page()

        headers = [header.value for header in app.subheader]
        for title in (
            "Invoices",
            "Invoiced, and what you marked as paid",
            "Costs by VAT treatment",
            "Compared with before",
            "Invoice status",
            "Upcoming deadlines",
            "Contract renewals",
            "Recurring business expenses",
            "Contracts & insurance",
            "Documents requiring review",
            "Recent document activity",
            "Export for your tax adviser",
        ):
            self.assertIn(title, headers)
        # The figures are in tabs, so the page is not one long column; what is due comes first.
        self.assertEqual(
            [tab.label for tab in app.tabs], ["What is due", "Invoices", "Contracts & costs", "Documents"]
        )
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Saved documents"], str(len(DOCUMENTS)))
        # The Action center's open deadlines count; there are none in the calendar, so no list of them.
        still_open = [event for event in list_events() if event.status_on(date(2026, 12, 1)) in (TO_DO, SNOOZED)]
        self.assertTrue(still_open)
        self.assertEqual(metrics["Open deadlines"], str(len(still_open)))
        self.assertNotIn("Next deadlines", headers)
        # The XRechnung and its PDF view are one invoice.
        self.assertEqual((metrics["Incoming invoices"], metrics["Outgoing invoices"]), ("3", "1"))
        self.assertEqual(metrics["Customer invoices (revenue invoiced)"], "642,60 EUR")
        self.assertEqual(metrics["Marked as received by you"], "0,00 EUR")
        self.assertEqual(metrics["Supplier invoices (costs invoiced)"], "666,40 EUR")
        self.assertEqual(metrics["Costs invoiced this year"], "666,40 EUR")
        self.assertEqual(metrics["Per year (estimate)"], "17.940,00 EUR")
        captions = " | ".join(caption.value for caption in app.caption)
        self.assertIn(NOT_ACCOUNTING, captions)
        self.assertIn("An invoiced amount is not a received payment.", captions)
        self.assertIn("Whether VAT can be deducted is not decided here.", captions)
        self.assertIn(f"{len(DOCUMENTS)} of {len(DOCUMENTS)} business document(s) match", captions)
        text = " | ".join(element.value for element in app.markdown)
        self.assertIn("**Rent**: 1.200,00 EUR (per month)", text)
        self.assertIn("**01.01.2027** (due in 31 days) · Insurance renews: Muster Versicherung AG", text)
        # Tables: costs by VAT treatment, and the status of every invoice.
        vat, status = (frame.value for frame in app.dataframe)
        self.assertEqual(list(vat["VAT treatment"]), ["VAT is shown"])
        self.assertEqual(list(vat["Total amount"]), ["666,40 EUR"])
        self.assertEqual(len(status), 5)
        self.assertEqual(set(status["Payment status"]), {"Payment status not known"})
        # Every listed document can be opened.
        self.assertGreaterEqual(len([button for button in app.button if button.label == "Open the document"]), 15)
        for word in ("tax-compliant", "GoBD", "cash flow statement"):
            self.assertNotIn(word.lower(), (captions + text + " ".join(headers)).lower())

    def test_period_and_categories_filter_the_figures(self) -> None:
        app = self._page()
        app.selectbox(key="dashboard_period").set_value(THIS_MONTH)
        self._run(app)

        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Supplier invoices (costs invoiced)"], "0,00 EUR")
        self.assertIn("No invoices in this period.", [caption.value for caption in app.caption])
        # The comparison is about now, not about the period.
        self.assertEqual(metrics["Costs invoiced this year"], "666,40 EUR")

        app.selectbox(key="dashboard_period").set_value(ALL_TIME)
        app.multiselect(key="dashboard_categories").set_value([SUPPLIER_INVOICE])
        self._run(app)
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics["Supplier invoices (costs invoiced)"], "714,00 EUR")
        self.assertEqual(metrics["Customer invoices (revenue invoiced)"], "0,00 EUR")

    def test_a_question_is_handed_to_the_chat_and_the_zip_waits_for_confirmation(self) -> None:
        app = self._page()
        app.text_input(key="dashboard_question_text").set_value("Welche Rechnungen sind offen?")
        next(button for button in app.button if button.label == "Ask").click()
        self._run(app)

        self.assertEqual(app.session_state[QUESTION_KEY], "Welche Rechnungen sind offen?")
        self.assertIn("Open the Documents page", " | ".join(info.value for info in app.info))

        downloads = {button.proto.label: button.proto.disabled for button in app.get("download_button")}
        self.assertEqual(
            downloads, {"Download invoice data (CSV)": False, "Download documents (ZIP with manifest)": True}
        )
        app.checkbox(key="export_confirmed").check()
        self._run(app)
        downloads = {button.proto.label: button.proto.disabled for button in app.get("download_button")}
        self.assertFalse(downloads["Download documents (ZIP with manifest)"])
        self.assertIn(
            "document(s) and 5 invoice row(s) are in this selection.", " | ".join(c.value for c in app.caption)
        )


if __name__ == "__main__":
    unittest.main()
