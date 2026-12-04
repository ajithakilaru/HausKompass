"""Year-over-year comparison of the cash flow: months, same period, complete years, categories, reports, page."""

import csv
import io
import unittest
from datetime import date
from decimal import Decimal

import pymupdf
from cash_flow_history import AS_OF, history, load_history, operating
from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN
from test_cash_flow import _CashFlowTestCase

from document_assistant.cash_flow import (
    EXPENSE,
    INCOME,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    delete_transaction,
    transaction_history,
    update_transaction,
)
from document_assistant.cash_flow_categories import archive_category, rename_category
from document_assistant.cash_flow_comparison import (
    BOTH_INCOMPLETE,
    CHANGED_ENTRIES,
    EMPTY_MONTHS,
    FULL_YEAR,
    IN_PROGRESS_MONTH,
    LEAP_CUTOFF,
    NOT_ENDED,
    NOT_RECORDED_MONTHS,
    NOT_YET_MONTHS,
    STARTS_LATER,
    YEAR_TO_DATE,
    Change,
    available_years,
    compare_years,
    cutoff_day,
)
from document_assistant.cash_flow_comparison_charts import (
    category_change_chart,
    category_change_frame,
    cumulative_chart,
    cumulative_frame,
    monthly_chart,
    monthly_frame,
    percent_text,
)
from document_assistant.cash_flow_comparison_report import (
    CSV_COLUMNS,
    REPORT_LABEL,
    comparison_csv,
    comparison_pdf,
    report_name,
)
from document_assistant.cash_flow_dashboard import ENTERED, NOT_RECORDED, NOTHING_ENTERED
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.workspaces import create_business_workspace

TODAY = AS_OF


def _messages(comparison) -> dict[str, list[dict[str, str]]]:
    found: dict[str, list[dict[str, str]]] = {}
    for note in comparison.notes:
        found.setdefault(note.message, []).append(dict(note.values))
    return found


class ChangeTests(unittest.TestCase):
    def test_differences_and_percentages_are_exact_and_a_zero_or_missing_base_is_none(self) -> None:
        self.assertEqual(
            (Change(Decimal(200), Decimal(250)).absolute, Change(Decimal(200), Decimal(250)).percent),
            (Decimal(50), Decimal("25.0")),
        )
        # One third, rounded half up to one decimal place.
        self.assertEqual(Change(Decimal(3), Decimal(4)).percent, Decimal("33.3"))
        self.assertEqual(Change(Decimal(8), Decimal(9)).percent, Decimal("12.5"))
        self.assertEqual(Change(Decimal(0), Decimal(250)).percent, None)
        self.assertEqual(Change(Decimal(0), Decimal(250)).absolute, Decimal(250))
        self.assertEqual((Change(None, Decimal(1)).absolute, Change(None, Decimal(1)).percent), (None, None))
        self.assertEqual((Change(Decimal(1), None).absolute, Change(Decimal(1), None).percent), (None, None))
        # A negative base: the change is measured against its size, so getting better is a gain.
        self.assertEqual(Change(Decimal(-100), Decimal(50)).percent, Decimal("150.0"))
        self.assertEqual(Change(Decimal(-100), Decimal(-150)).percent, Decimal("-50.0"))
        self.assertEqual(percent_text(Change(Decimal(0), Decimal(1))), "N/A")
        self.assertEqual(percent_text(Change(Decimal(8), Decimal(9))), "+12,5 %")

    def test_a_cutoff_of_29_february_is_28_february_in_a_year_without_it(self) -> None:
        self.assertEqual(cutoff_day(2024, 2, 29), date(2024, 2, 29))
        self.assertEqual(cutoff_day(2025, 2, 29), date(2025, 2, 28))
        self.assertEqual(cutoff_day(2100, 2, 29), date(2100, 2, 28))
        self.assertEqual(cutoff_day(2025, 12, 31), date(2025, 12, 31))


class _ComparisonTestCase(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loaded = load_history()


class GeneratedDataTests(_ComparisonTestCase):
    def test_the_history_is_entered_consistently_for_three_years(self) -> None:
        saved = find_transactions()
        self.assertEqual(len(saved), self.loaded)
        self.assertEqual(len(saved), len(history()))
        self.assertEqual({found.transaction_date.year for found in saved}, {2024, 2025, 2026})
        self.assertEqual(max(found.transaction_date for found in saved), date(2026, 12, 1))
        self.assertEqual(available_years(TODAY), [2026, 2025, 2024])


class SameMonthTests(_ComparisonTestCase):
    def test_march_of_two_years_is_compared_and_a_negative_net_is_shown_as_it_is(self) -> None:
        comparison = compare_years(2024, 2025, TODAY, FULL_YEAR)
        march = comparison.months[2]

        self.assertEqual(march.month, 3)
        # 2024: 3.150 + 430 in; 850 + 660 + 49 + 420 out. 2025: 3.450 + 430 in; 900 + 759 + 59 + 450 + 5.000 out.
        income, expense, net = (march.change(measure) for measure in ("income", "expense", "net"))
        self.assertEqual((income.prior, income.current), (Decimal("3580.00"), Decimal("3880.00")))
        self.assertEqual((income.absolute, income.percent), (Decimal("300.00"), Decimal("8.4")))
        self.assertEqual((expense.prior, expense.current), (Decimal("1979.00"), Decimal("7168.00")))
        self.assertEqual((net.prior, net.current), (Decimal("1601.00"), Decimal("-3288.00")))
        self.assertEqual((net.absolute, net.percent), (Decimal("-4889.00"), Decimal("-305.4")))
        self.assertEqual((march.prior.status, march.current.status), (ENTERED, ENTERED))

    def test_internal_transfers_and_private_withdrawals_are_not_in_the_operating_cash_flow(self) -> None:
        comparison = compare_years(2024, 2025, TODAY, FULL_YEAR)

        year = (date(2024, 1, 1), date(2024, 12, 31))
        self.assertEqual(comparison.prior.income, operating(OPERATING_INCOME, *year))
        self.assertEqual(comparison.prior.expense, operating(OPERATING_EXPENSE, *year))
        self.assertEqual(comparison.prior.net, comparison.prior.income - comparison.prior.expense)
        # 12 transfers of 500 and 12 withdrawals of 1.000 were entered and are in no figure.
        others = [
            found
            for found in comparison.prior.transactions
            if found.transaction_type not in (OPERATING_INCOME, OPERATING_EXPENSE)
        ]
        self.assertEqual(len(others), 24)
        self.assertNotIn("", {row.category_id for row in comparison.categories})


class PeriodTests(_ComparisonTestCase):
    def test_the_same_period_of_both_years_ends_on_the_same_day_and_month(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)

        self.assertEqual(comparison.cutoff, (12, 3))
        self.assertEqual((comparison.prior.end, comparison.current.end), (date(2025, 12, 3), date(2026, 12, 3)))
        self.assertTrue(comparison.comparable)
        self.assertEqual(comparison.warnings, ())
        for period, year in ((comparison.prior, 2025), (comparison.current, 2026)):
            span = (date(year, 1, 1), date(year, 12, 3))
            self.assertEqual(period.income, operating(OPERATING_INCOME, *span))
            self.assertEqual(period.expense, operating(OPERATING_EXPENSE, *span))
        # December counts its first three days in both years: the rent of the 1st.
        december = comparison.months[-1].change("expense")
        self.assertEqual((december.prior, december.current), (Decimal("900.00"), Decimal("950.00")))

    def test_a_chosen_cutoff_works_for_two_past_years_too(self) -> None:
        comparison = compare_years(2024, 2025, TODAY, YEAR_TO_DATE, (6, 30))

        self.assertEqual(len(comparison.months), 6)
        self.assertEqual(comparison.prior.income, operating(OPERATING_INCOME, date(2024, 1, 1), date(2024, 6, 30)))
        self.assertTrue(comparison.comparable)

    def test_a_complete_year_compared_with_one_that_has_not_ended_carries_a_warning(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, FULL_YEAR)

        self.assertFalse(comparison.comparable)
        self.assertTrue(comparison.prior.coverage.complete)
        self.assertEqual(
            _messages(comparison)[NOT_ENDED],
            [{"year": "2026", "other": "2025", "date": "03.12.2026", "end": "31.12.2025"}],
        )
        self.assertEqual([note.message for note in comparison.warnings], [NOT_ENDED])
        self.assertEqual(_messages(comparison)[IN_PROGRESS_MONTH], [{"year": "2026", "month": "12.2026"}])
        # December 2026 is counted up to today: the rent only.
        self.assertEqual(comparison.months[-1].change("expense").current, Decimal("950.00"))

    def test_complete_years_need_no_warning(self) -> None:
        comparison = compare_years(2024, 2025, TODAY, FULL_YEAR)

        self.assertTrue(comparison.comparable)
        self.assertEqual(comparison.warnings, ())
        self.assertEqual(len(comparison.months), 12)

    def test_a_same_period_that_goes_past_today_is_uneven_too(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE, (12, 20))

        self.assertEqual([note.message for note in comparison.warnings], [NOT_ENDED])

    def test_two_different_years_and_a_real_cutoff_are_needed(self) -> None:
        with self.assertRaises(ValueError):
            compare_years(2025, 2025, TODAY)
        with self.assertRaises(ValueError):
            compare_years(2024, 2025, TODAY, YEAR_TO_DATE, (2, 30))
        with self.assertRaises(ValueError):
            compare_years(2024, 2025, TODAY, "quarterly")


class MissingPeriodTests(_ComparisonTestCase):
    def test_a_year_before_the_records_has_no_figures_and_is_named_as_uneven(self) -> None:
        comparison = compare_years(2023, 2024, TODAY, FULL_YEAR)

        self.assertEqual({month.prior.status for month in comparison.months}, {NOT_RECORDED})
        january = comparison.months[0].change("income")
        self.assertEqual((january.prior, january.absolute, january.percent), (None, None, None))
        self.assertEqual(comparison.prior.income, Decimal(0))
        # No month of 2023 has figures: its total is none, not 0, and so is the difference.
        self.assertEqual((comparison.total("income").prior, comparison.total("income").absolute), (None, None))
        messages = _messages(comparison)
        self.assertEqual(messages[STARTS_LATER], [{"year": "2023", "other": "2024", "date": "01.01.2024"}])
        self.assertEqual(messages[NOT_RECORDED_MONTHS][0]["months"].split(", ")[0], "01.2023")
        self.assertEqual(monthly_frame(comparison, "income")["Year"].unique().tolist(), ["2024"])

    def test_a_month_with_nothing_entered_is_zero_named_as_possibly_missing_and_has_no_percentage(self) -> None:
        for found in find_transactions(Filter(date_from=date(2025, 7, 1), date_to=date(2025, 7, 31))):
            delete_transaction(found.transaction_id)

        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)

        july = comparison.months[6]
        self.assertEqual(july.prior.status, NOTHING_ENTERED)
        income = july.change("income")
        self.assertEqual((income.prior, income.percent), (Decimal(0), None))
        self.assertEqual(income.absolute, income.current)
        messages = _messages(comparison)
        self.assertEqual(messages[EMPTY_MONTHS], [{"year": "2025", "months": "07.2025"}])
        # The 7 deleted entries are named; their rows and history stay.
        self.assertEqual(messages[CHANGED_ENTRIES], [{"year": "2025", "changed": "7", "deleted": "7"}])
        self.assertEqual(comparison.prior.deleted, 7)

    def test_both_years_not_whole_is_said_once_and_for_each(self) -> None:
        comparison = compare_years(2026, 2027, TODAY, FULL_YEAR)

        messages = _messages(comparison)
        self.assertIn(BOTH_INCOMPLETE, messages)
        self.assertEqual([found["year"] for found in messages[NOT_ENDED]], ["2026", "2027"])
        self.assertIn(NOT_YET_MONTHS, messages)


class CategoryTests(_ComparisonTestCase):
    def test_a_category_without_a_prior_amount_has_no_percentage_and_the_growth_is_ranked(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)

        marketing = next(row for row in comparison.categories if row.category_id == "marketing")
        self.assertEqual((marketing.prior.total, marketing.current.total), (Decimal(0), Decimal("2750.00")))
        self.assertEqual((marketing.change.absolute, marketing.change.percent), (Decimal("2750.00"), None))
        # Marketing +2.750; materials (600 + 20 × month) × 0,25 over January to November = +1.980; rent +50 × 12.
        self.assertEqual(
            [(row.category_id, row.change.absolute) for row in comparison.growth_leaders()],
            [("marketing", Decimal("2750.00")), ("materials", Decimal("1980.00")), ("rent", Decimal("600.00"))],
        )
        repair = next(row for row in comparison.categories if row.category_id == "professional_services")
        self.assertEqual((repair.change.absolute, repair.change.percent), (Decimal("-5000.00"), Decimal("-100.0")))
        self.assertEqual([row.kind for row in comparison.categories][:2], [INCOME, INCOME])
        self.assertEqual({row.kind for row in comparison.categories[2:]}, {EXPENSE})

    def test_a_category_renamed_or_archived_between_the_years_is_still_one_category(self) -> None:
        rename_category("software", "Cloud-Dienste")
        rename_category("software", "Cloud und Software")
        archive_category("insurance")

        comparison = compare_years(2024, 2025, TODAY, FULL_YEAR)

        software = next(row for row in comparison.categories if row.category_id == "software")
        self.assertEqual(software.name, "Cloud und Software")
        self.assertEqual(software.former_names, ("Software subscriptions", "Cloud-Dienste"))
        self.assertEqual((software.prior.total, software.current.total), (Decimal("588.00"), Decimal("708.00")))
        self.assertEqual((software.prior.count, software.current.count), (12, 12))
        insurance = next(row for row in comparison.categories if row.category_id == "insurance")
        self.assertEqual((insurance.prior.total, insurance.current.total), (Decimal("420.00"), Decimal("450.00")))
        self.assertEqual(len([row for row in comparison.categories if row.category_id == "software"]), 1)

    def test_a_past_entry_moved_to_another_category_keeps_its_history_and_is_named(self) -> None:
        [rent] = find_transactions(Filter(date_from=date(2024, 5, 1), date_to=date(2024, 5, 1)))
        before = compare_years(2024, 2025, TODAY, FULL_YEAR)

        update_transaction(rent.transaction_id, {"category": "utilities"}, "Nebenkosten, nicht Miete")
        after = compare_years(2024, 2025, TODAY, FULL_YEAR)

        rent_before, rent_after = (
            next(row for row in comparison.categories if row.category_id == "rent") for comparison in (before, after)
        )
        self.assertEqual(rent_before.prior.total - rent_after.prior.total, Decimal("850.00"))
        # The totals do not change: the entry is still an expense of May 2024.
        self.assertEqual(before.prior.expense, after.prior.expense)
        self.assertNotEqual(before.fingerprint, after.fingerprint)
        self.assertEqual(_messages(after)[CHANGED_ENTRIES], [{"year": "2024", "changed": "1", "deleted": "0"}])
        changes = transaction_history(rent.transaction_id)
        self.assertIn(
            ("category", "rent", "utilities"),
            [(change.change, change.old_value, change.new_value) for change in changes],
        )


class LeapYearTests(_ComparisonTestCase):
    def test_29_february_is_counted_in_its_year_and_the_cutoff_follows_the_calendar(self) -> None:
        through_29th = compare_years(2024, 2025, TODAY, YEAR_TO_DATE, (2, 29))
        through_28th = compare_years(2024, 2025, TODAY, YEAR_TO_DATE, (2, 28))

        self.assertEqual((through_29th.prior.end, through_29th.current.end), (date(2024, 2, 29), date(2025, 2, 28)))
        self.assertEqual(through_29th.prior.expense - through_28th.prior.expense, Decimal("29.00"))
        self.assertEqual(through_29th.current.expense, through_28th.current.expense)
        self.assertEqual(_messages(through_29th)[LEAP_CUTOFF], [{"year": "2025"}])
        self.assertNotIn(LEAP_CUTOFF, _messages(through_28th))
        full = compare_years(2024, 2025, TODAY, FULL_YEAR)
        # February 2024: rent 850, materials 640 and 29, software 49.
        self.assertEqual(full.months[1].change("expense").prior, Decimal("1568.00"))


class IsolationTests(_ComparisonTestCase):
    def test_another_workspace_or_account_sees_none_of_it(self) -> None:
        first = self.business.workspace_id
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id

        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)
        self.assertEqual(
            (comparison.prior.transactions, comparison.current.transactions, comparison.categories), ((), (), ())
        )
        self.assertEqual(available_years(TODAY), [2026, 2025])

        self.workspace_id = first
        self.user = BEN
        with self.assertRaises(WorkspaceAccessError):
            compare_years(2025, 2026, TODAY)
        self.user = ANNA
        self.assertEqual(
            compare_years(2025, 2026, TODAY).prior.income,
            operating(OPERATING_INCOME, date(2025, 1, 1), date(2025, 12, 3)),
        )


class ReportTests(_ComparisonTestCase):
    def test_the_csv_has_every_figure_and_na_where_there_is_no_percentage(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)

        text = comparison_csv(comparison)
        rows = list(csv.DictReader(io.StringIO(text)))

        self.assertEqual(list(rows[0]), CSV_COLUMNS)
        totals = {row["measure"]: row for row in rows if row["section"] == "total"}
        self.assertEqual(totals["income"]["prior"], str(comparison.prior.income))
        self.assertEqual(totals["net"]["difference"], str(comparison.total("net").absolute))
        march = next(
            row for row in rows if row["section"] == "month" and row["item"] == "03" and row["measure"] == "net"
        )
        self.assertEqual((march["prior"], march["prior_status"]), ("-3288.00", ENTERED))
        marketing = next(row for row in rows if row["section"] == "category" and "id marketing" in row["note"])
        self.assertEqual((marketing["prior"], marketing["percent"]), ("0", "N/A"))
        self.assertIn("highest expense growth", marketing["note"])
        source = rows[-1]
        self.assertEqual(source["section"], "source")
        self.assertIn(comparison.fingerprint, source["note"])
        # The same data gives the same file.
        self.assertEqual(comparison_csv(compare_years(2025, 2026, TODAY, YEAR_TO_DATE)), text)
        self.assertEqual(report_name(comparison, "csv"), "cash-flow-2025-vs-2026-ytd.csv")

    def test_the_pdf_has_the_warning_first_the_tables_and_a_chart_page(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, FULL_YEAR)

        data = comparison_pdf(comparison)

        self.assertTrue(data.startswith(b"%PDF"))
        with pymupdf.open("pdf", data) as document:
            text = "\n".join(
                page.get_text(flags=pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) for page in document
            )
            last = document[-1].get_text()
            pages = len(document)
            drawings = len(document[-1].get_drawings())
        self.assertGreaterEqual(pages, 2)
        self.assertIn("Cash flow: 2026 compared with 2025", text)
        self.assertLess(text.index("Uneven comparison: 2026"), text.index("Totals"))
        self.assertIn("Highest expense growth", text)
        self.assertIn("N/A", text)
        self.assertIn(comparison.fingerprint, text)
        self.assertIn("Operating net cash flow by month", last)
        self.assertGreater(drawings, 20)
        self.assertEqual(report_name(comparison, "pdf"), "cash-flow-2025-vs-2026-full-year.pdf")


class ChartTests(_ComparisonTestCase):
    def test_the_charts_draw_the_counted_figures(self) -> None:
        comparison = compare_years(2025, 2026, TODAY, FULL_YEAR)

        months = monthly_frame(comparison, "net")
        self.assertEqual(len(months), 24)
        march = months[(months["Month"] == "03") & (months["Year"] == "2025")].iloc[0]
        self.assertEqual((march["Amount"], march["Shown"]), (-3288.0, "-3.288,00 EUR"))
        cumulative = cumulative_frame(comparison)
        self.assertEqual(
            cumulative[cumulative["Year"] == "2026"].iloc[-1]["Shown"].replace(".", "").replace(",", "."),
            f"{comparison.current.net} EUR",
        )
        categories = category_change_frame(comparison)
        self.assertEqual(categories.iloc[0]["Category"], "Marketing")
        for chart in (
            monthly_chart(months, comparison, "Net"),
            cumulative_chart(cumulative, comparison),
            category_change_chart(categories, comparison),
        ):
            self.assertIn("$schema", chart.to_dict())


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 3))


@slow
class PageTests(_ComparisonTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    @staticmethod
    def _warnings(app: AppTest) -> list[str]:
        """The warnings of the page but the label the Reports tab always shows."""
        return [element.value for element in app.warning if REPORT_LABEL not in element.value]

    def test_the_tab_compares_two_years_and_offers_both_reports(self) -> None:
        app = self._run(AppTest.from_function(_cash_app, default_timeout=60))

        self.assertEqual(app.selectbox(key="yoy_current").value, 2026)
        self.assertEqual(app.selectbox(key="yoy_prior").value, 2025)
        metrics = {metric.label: metric for metric in app.metric}
        income = metrics["Operating income 2026"]
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE)
        self.assertEqual(
            income.value,
            f"{comparison.current.income:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".") + " EUR",
        )
        self.assertIn("Same period of both years", [header.value for header in app.subheader])
        self.assertEqual(self._warnings(app), [])
        # Two of the comparison, five of the Reports tab.
        self.assertEqual(len(app.get("download_button")), 7)

        app = self._run(app.radio(key="yoy_mode").set_value(FULL_YEAR))

        self.assertIn("Complete years", [header.value for header in app.subheader])
        self.assertIn("Uneven comparison: 2026 is counted only up to today", self._warnings(app)[0])

        app = self._run(app.selectbox(key="yoy_current").set_value(2025))
        app = self._run(app.selectbox(key="yoy_prior").set_value(2024))
        self.assertEqual(self._warnings(app), [])
        shown = "\n".join(element.value for element in app.markdown)
        self.assertIn("Highest expense growth", shown)


if __name__ == "__main__":
    unittest.main()
