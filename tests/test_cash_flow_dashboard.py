"""The cash flow dashboard: periods, figures, incomplete data, categories, drill-down, charts, and the page."""

import ast
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

from speed import slow
from streamlit.testing.v1 import AppTest
from test_business_documents import ANNA, BEN
from test_cash_flow import TODAY, _CashFlowTestCase, _entry
from test_cash_flow_planning import _rule

from document_assistant.analytics_charts import GRAY
from document_assistant.business_insights import CUSTOM, LAST_YEAR, THIS_MONTH, THIS_YEAR
from document_assistant.cash_flow import (
    EXPENSE,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    CashFlowError,
    add_transaction,
    delete_transaction,
)
from document_assistant.cash_flow_categories import CategorySum
from document_assistant.cash_flow_charts import (
    OTHER,
    PICK,
    SERIES,
    category_bars,
    category_donut,
    category_frame,
    cumulative_area,
    monthly_bars,
    monthly_frame,
    net_frame,
    net_line,
)
from document_assistant.cash_flow_dashboard import (
    BAD_PERIOD,
    BAD_RANGE,
    BALANCE_FILTERED,
    BEFORE_RECORDS,
    ENTERED,
    FILTERED,
    IN_PROGRESS,
    LAST_3_MONTHS,
    NO_METHOD,
    NO_OPENING,
    NOT_OVER,
    NOT_RECORDED,
    NOT_YET,
    NOTHING_ENTERED,
    OPENING_LATER,
    OTHER_CURRENCIES,
    RANGE_TOO_LONG,
    UNRECONCILED,
    DashboardFilter,
    build_cash_flow_dashboard,
    category_transactions,
    dashboard_currencies,
    period_range,
    records_start,
    upcoming_planned,
)
from document_assistant.cash_flow_opening import set_opening_balance
from document_assistant.cash_flow_queries import find_transactions
from document_assistant.cash_flow_recurring import add_recurrence
from document_assistant.document_store import WorkspaceAccessError
from document_assistant.workspaces import create_business_workspace

OCTOBER_TO_DECEMBER = (date(2026, 10, 1), date(2026, 12, 31))
ROOT = Path(__file__).resolve().parent.parent


def _wanted(period: tuple[date, date] = OCTOBER_TO_DECEMBER, **more) -> DashboardFilter:
    return DashboardFilter(*period, **more)


class PeriodTests(unittest.TestCase):
    def test_presets_and_a_custom_range_give_whole_days(self) -> None:
        self.assertEqual(period_range(THIS_MONTH, TODAY), (date(2026, 12, 1), date(2026, 12, 31)))
        # This month and the two before it.
        self.assertEqual(period_range(LAST_3_MONTHS, TODAY), OCTOBER_TO_DECEMBER)
        self.assertEqual(period_range(LAST_3_MONTHS, date(2027, 2, 10)), (date(2026, 12, 1), date(2027, 2, 28)))
        self.assertEqual(period_range(THIS_YEAR, TODAY), (date(2026, 1, 1), date(2026, 12, 31)))
        self.assertEqual(period_range(LAST_YEAR, TODAY), (date(2025, 1, 1), date(2025, 12, 31)))
        self.assertEqual(
            period_range(CUSTOM, TODAY, date(2026, 3, 5), date(2026, 3, 5)), (date(2026, 3, 5), date(2026, 3, 5))
        )

    def test_a_wrong_range_is_refused(self) -> None:
        for preset, start, end, problem in (
            (CUSTOM, None, date(2026, 3, 5), BAD_RANGE),
            (CUSTOM, date(2026, 3, 5), date(2026, 3, 4), BAD_RANGE),
            (CUSTOM, "01.01.2026", date(2026, 3, 4), BAD_RANGE),
            (CUSTOM, date(2010, 1, 1), date(2026, 1, 1), RANGE_TOO_LONG),
            ("forever", None, None, BAD_PERIOD),
        ):
            with self.subTest(preset=preset, start=start), self.assertRaises(CashFlowError) as refused:
                period_range(preset, TODAY, start, end)
            self.assertEqual(refused.exception.problems, {"period": problem})


class _DashboardTestCase(_CashFlowTestCase):
    def _gaps(self, dashboard) -> dict[str, dict[str, str]]:
        return {gap.message: dict(gap.values) for gap in dashboard.gaps}


class FigureTests(_DashboardTestCase):
    def test_cash_received_and_paid_count_every_type_once_and_no_transfer(self) -> None:
        self._november()

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        self.assertTrue(dashboard.has_data)
        # 642,60 + 89,90 of income, 2.000,00 put in by the owner, 5.000,00 of a loan.
        self.assertEqual(dashboard.received, Decimal("7732.50"))
        # 476,00 + 850,00 of expenses, 150,00 repaid, 400,00 taken out by the owner.
        self.assertEqual(dashboard.paid, Decimal("1876.00"))
        self.assertEqual(dashboard.net, Decimal("5856.50"))
        self.assertEqual(
            (dashboard.operating_income, dashboard.operating_expense, dashboard.transfers),
            (Decimal("732.50"), Decimal("1326.00"), Decimal("300.00")),
        )
        self.assertIsInstance(dashboard.received, Decimal)

    def test_each_month_says_whether_it_is_zero_or_has_no_figures(self) -> None:
        self._november()

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        october, november, december = dashboard.months
        # Nothing was entered before 02.11.2026: October is not 0, it is not recorded.
        self.assertEqual((october.status, october.has_figures, october.cumulative), (NOT_RECORDED, False, None))
        self.assertEqual(
            (november.status, november.net, november.cumulative), (ENTERED, Decimal("5856.50"), Decimal("5856.50"))
        )
        self.assertEqual((december.status, december.cumulative), (IN_PROGRESS, Decimal("5856.50")))
        # Only November has ended inside the records.
        self.assertEqual(dashboard.complete_months, (november,))
        self.assertEqual((dashboard.average_received, dashboard.average_paid), (Decimal("7732.50"), Decimal("1876.00")))
        gaps = self._gaps(dashboard)
        self.assertEqual(gaps[BEFORE_RECORDS], {"date": "02.11.2026"})
        self.assertEqual(gaps[NOT_OVER], {"date": "01.12.2026"})
        self.assertEqual(gaps[UNRECONCILED], {"count": "9"})
        self.assertEqual(gaps[NO_OPENING], {})

    def test_a_month_inside_the_records_with_nothing_entered_is_zero_and_counts_in_the_average(self) -> None:
        add_transaction(_entry("2026-09-15", OPERATING_EXPENSE, "100,00", "office"))
        self._november()

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        october = dashboard.months[0]
        self.assertEqual(
            (october.status, october.received, october.cumulative), (NOTHING_ENTERED, Decimal(0), Decimal(0))
        )
        self.assertNotIn(BEFORE_RECORDS, self._gaps(dashboard))
        # Two whole months: 7.732,50 / 2 and 1.876,00 / 2. The September expense is outside the period.
        self.assertEqual((dashboard.average_received, dashboard.average_paid), (Decimal("3866.25"), Decimal("938.00")))
        self.assertEqual(records_start(), date(2026, 9, 15))

    def test_averages_are_rounded_to_the_cent_from_the_exact_sum(self) -> None:
        for day in ("2026-08-10", "2026-09-10", "2026-10-10"):
            add_transaction(_entry(day, OPERATING_INCOME, "100,00", "services"))

        dashboard = build_cash_flow_dashboard(_wanted((date(2026, 8, 1), date(2026, 11, 30))), TODAY)

        # 300,00 over August to November: four whole months.
        self.assertEqual(len(dashboard.complete_months), 4)
        self.assertEqual(dashboard.average_received, Decimal("75.00"))
        dashboard = build_cash_flow_dashboard(_wanted((date(2026, 8, 1), date(2026, 10, 31))), TODAY)
        self.assertEqual(dashboard.average_received, Decimal("100.00"))
        add_transaction(_entry("2026-08-11", OPERATING_INCOME, "0,01", "services"))
        dashboard = build_cash_flow_dashboard(_wanted((date(2026, 8, 1), date(2026, 10, 31))), TODAY)
        # 300,01 / 3 = 100,0033…
        self.assertEqual(dashboard.average_received, Decimal("100.00"))

    def test_an_entry_for_a_day_ahead_is_counted_and_its_month_stays_not_yet(self) -> None:
        self._november()
        add_transaction(_entry("2027-01-10", OPERATING_EXPENSE, "56,50", "rent"))

        dashboard = build_cash_flow_dashboard(_wanted((date(2026, 11, 1), date(2027, 2, 28))), TODAY)

        statuses = [(flow.status, flow.has_figures) for flow in dashboard.months]
        self.assertEqual(statuses, [(ENTERED, True), (IN_PROGRESS, True), (NOT_YET, True), (NOT_YET, False)])
        self.assertEqual(dashboard.months[2].cumulative, Decimal("5800.00"))
        self.assertIsNone(dashboard.months[3].cumulative)
        self.assertEqual(dashboard.paid, Decimal("1932.50"))
        self.assertEqual(len(dashboard.complete_months), 1)

    def test_a_period_without_transactions_is_the_no_data_state_not_zero(self) -> None:
        self._november()
        set_opening_balance("01.11.2026", "1.000,00")

        dashboard = build_cash_flow_dashboard(_wanted((date(2025, 1, 1), date(2025, 12, 31))), TODAY)

        self.assertFalse(dashboard.has_data)
        self.assertEqual({flow.status for flow in dashboard.months}, {NOT_RECORDED})
        self.assertEqual((dashboard.average_received, dashboard.average_paid), (None, None))
        self.assertIsNone(dashboard.closing_balance)
        gaps = self._gaps(dashboard)
        self.assertEqual(gaps[BEFORE_RECORDS], {"date": "01.11.2026"})
        self.assertEqual(gaps[OPENING_LATER], {"date": "01.11.2026"})

    def test_an_empty_workspace_has_no_data_and_no_records(self) -> None:
        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        self.assertFalse(dashboard.has_data)
        self.assertIsNone(records_start())
        self.assertEqual({flow.status for flow in dashboard.months}, {NOT_RECORDED})
        self.assertNotIn(BEFORE_RECORDS, self._gaps(dashboard))

    def test_deleted_transactions_are_in_no_figure(self) -> None:
        ids = self._november()
        delete_transaction(ids[5])  # the loan of 5.000,00

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        self.assertEqual(dashboard.received, Decimal("2732.50"))
        self.assertEqual(len(dashboard.transactions), 8)

    def test_the_closing_balance_is_the_opening_balance_with_the_transactions_up_to_the_end(self) -> None:
        self._november()
        set_opening_balance("01.11.2026", "1.000,00")

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        # The period is not over: the balance is the one of today.
        self.assertEqual(dashboard.closing_balance.on, TODAY)
        self.assertEqual(dashboard.closing_balance.amount, Decimal("6856.50"))
        self.assertNotIn(NO_OPENING, self._gaps(dashboard))
        november = build_cash_flow_dashboard(_wanted((date(2026, 11, 1), date(2026, 11, 20))), TODAY)
        # Up to 20.11.: 1.000 + 2.000 − 476 + 642,60 + 89,90 + 5.000 − 850.
        self.assertEqual(november.closing_balance.amount, Decimal("7406.50"))


class FilterTests(_DashboardTestCase):
    def test_a_category_filter_counts_only_that_category_and_shows_no_balance(self) -> None:
        self._november()
        set_opening_balance("01.11.2026", "1.000,00")

        dashboard = build_cash_flow_dashboard(_wanted(categories=("rent",)), TODAY)

        self.assertEqual((dashboard.received, dashboard.paid), (Decimal(0), Decimal("850.00")))
        self.assertIsNone(dashboard.closing_balance)
        gaps = self._gaps(dashboard)
        self.assertIn(FILTERED, gaps)
        self.assertIn(BALANCE_FILTERED, gaps)
        self.assertEqual([row.category_id for row in dashboard.expense_categories], ["rent"])
        self.assertEqual(dashboard.income_categories, ())

    def test_a_payment_method_filter_and_transactions_without_one(self) -> None:
        self._november()
        add_transaction(_entry("2026-11-21", OPERATING_EXPENSE, "12,00", "office"))

        cash = build_cash_flow_dashboard(_wanted(payment_methods=("cash",)), TODAY)

        # Sold for 89,90 in cash; the 300,00 taken to the cash box is a transfer.
        self.assertEqual((cash.received, cash.paid, cash.transfers), (Decimal("89.90"), Decimal(0), Decimal("300.00")))
        self.assertEqual(self._gaps(cash)[NO_METHOD], {"count": "1"})
        unstated = build_cash_flow_dashboard(_wanted(payment_methods=("",)), TODAY)
        self.assertEqual(unstated.paid, Decimal("12.00"))
        self.assertNotIn(NO_METHOD, self._gaps(unstated))

    def test_currencies_are_never_added_to_each_other(self) -> None:
        self._november()
        add_transaction(_entry("2026-11-11", OPERATING_INCOME, "100,00", "services", currency="USD"))

        euro = build_cash_flow_dashboard(_wanted(), TODAY)
        dollar = build_cash_flow_dashboard(_wanted(currency="USD"), TODAY)

        self.assertEqual(euro.received, Decimal("7732.50"))
        self.assertEqual(self._gaps(euro)[OTHER_CURRENCIES], {"currencies": "USD"})
        self.assertEqual((dollar.received, dollar.paid), (Decimal("100.00"), Decimal(0)))
        self.assertEqual(dashboard_currencies(*OCTOBER_TO_DECEMBER), ["EUR", "USD"])
        self.assertEqual(dashboard_currencies(date(2025, 1, 1), date(2025, 1, 31)), ["EUR"])


class CategoryTests(_DashboardTestCase):
    def test_the_categories_add_up_with_their_shares_and_drill_down_to_their_transactions(self) -> None:
        self._november()

        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        self.assertEqual(
            [(row.category_id, row.total, row.share, row.count) for row in dashboard.expense_categories],
            [("rent", Decimal("850.00"), Decimal("64.1"), 1), ("materials", Decimal("476.00"), Decimal("35.9"), 1)],
        )
        self.assertEqual(
            [(row.category_id, row.share) for row in dashboard.income_categories],
            [("services", Decimal("87.7")), ("goods_sold", Decimal("12.3"))],
        )
        [rent] = category_transactions(dashboard, "rent")
        self.assertEqual((rent.counterparty, rent.amount), ("Immobilien Muster KG", Decimal("850.00")))
        self.assertEqual(category_transactions(dashboard, "marketing"), [])
        # The drill-down follows the filter of the dashboard.
        later = build_cash_flow_dashboard(_wanted((date(2026, 11, 21), date(2026, 11, 30))), TODAY)
        self.assertEqual(category_transactions(later, "rent"), [])


class PlannedTests(_DashboardTestCase):
    def test_planned_entries_are_shown_apart_and_change_no_figure(self) -> None:
        self._november()
        add_recurrence(_rule(start="2026-12-15"))
        add_recurrence(
            _rule(start="2026-11-20", amount="99,00", transaction_type=OPERATING_INCOME, category="services")
        )
        before = build_cash_flow_dashboard(_wanted(), TODAY)

        upcoming = upcoming_planned(TODAY)

        self.assertEqual(
            [(entry.planned_date, entry.recurrence.amount) for entry in upcoming.entries],
            [
                (date(2026, 11, 20), Decimal("99.00")),
                (date(2026, 12, 15), Decimal("850.00")),
                (date(2026, 12, 20), Decimal("99.00")),
            ],
        )
        self.assertEqual([entry.planned_date for entry in upcoming.overdue(TODAY)], [date(2026, 11, 20)])
        self.assertEqual(
            (upcoming.totals.operating_income, upcoming.totals.operating_expense),
            (Decimal("198.00"), Decimal("850.00")),
        )
        self.assertEqual(upcoming.until, date(2026, 12, 31))
        self.assertEqual(len(find_transactions()), 9)
        after = build_cash_flow_dashboard(_wanted(), TODAY)
        self.assertEqual((after.received, after.paid), (before.received, before.paid))
        self.assertEqual(upcoming_planned(TODAY, "USD").entries, ())


class IsolationTests(_DashboardTestCase):
    def test_the_dashboard_shows_one_workspace_only(self) -> None:
        self._november()
        first = self.business.workspace_id

        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertFalse(build_cash_flow_dashboard(_wanted(), TODAY).has_data)
        self.assertIsNone(records_start())

        self.workspace_id = first
        self.user = BEN
        with self.assertRaises(WorkspaceAccessError):
            build_cash_flow_dashboard(_wanted(), TODAY)
        self.user = ANNA
        self.assertEqual(build_cash_flow_dashboard(_wanted(), TODAY).received, Decimal("7732.50"))

    def test_no_dashboard_module_imports_anything_that_asks_a_model(self) -> None:
        for name in ("cash_flow_dashboard", "cash_flow_charts", "cash_flow_dashboard_ui"):
            tree = ast.parse((ROOT / "document_assistant" / f"{name}.py").read_text(encoding="utf-8"))
            imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
            for module in imported:
                with self.subTest(module=module):
                    self.assertNotRegex(module, r"chat_|openai|openrouter|llm|model|grader|judge|agent")


class ChartTests(_DashboardTestCase):
    def test_months_without_figures_get_no_mark(self) -> None:
        self._november()
        dashboard = build_cash_flow_dashboard(_wanted(), TODAY)

        months = monthly_frame(dashboard)
        nets = net_frame(dashboard)

        self.assertEqual(sorted(set(months["Month"])), ["11.2026", "12.2026"])
        self.assertEqual(len(months), 4)
        november = months[(months["Month"] == "11.2026") & (months["Series"] == "Operating expenses")].iloc[0]
        self.assertEqual((november["Amount"], november["Shown"]), (1326.0, "1.326,00 EUR"))
        self.assertEqual(list(nets["Cumulative shown"]), ["5.856,50 EUR", "5.856,50 EUR"])
        for chart in (monthly_bars(months), net_line(nets), cumulative_area(nets)):
            self.assertIn("$schema", chart.to_dict())

    def test_more_than_seven_categories_fold_into_other_summed_exactly(self) -> None:
        rows = tuple(
            CategorySum(f"c{number}", f"Kategorie {number}", EXPENSE, 1, Decimal("10.10"), Decimal("11.1"))
            for number in range(9)
        )

        frame = category_frame(rows, "EUR")

        self.assertEqual(len(frame), 8)
        other = frame.iloc[-1]
        self.assertEqual(
            (other["Id"], other["Category"], other["Shown"], other["Count"]),
            (OTHER, "Other (2 categories)", "20,20 EUR", 2),
        )
        self.assertEqual(other["Share"], "22,2 %")
        spec = category_donut(frame).to_dict()
        self.assertEqual([param["name"] for param in spec["params"]], [PICK])
        self.assertEqual(spec["encoding"]["color"]["scale"]["range"], [*SERIES, GRAY])
        self.assertEqual(
            category_donut(frame.head(3)).to_dict()["encoding"]["color"]["scale"]["range"], list(SERIES[:3])
        )
        self.assertEqual([param["name"] for param in category_bars(frame).to_dict()["params"]], [PICK])


def _cash_app() -> None:
    from datetime import date

    from document_assistant.cash_flow_ui import render_cash_flow_page

    render_cash_flow_page(date(2026, 12, 1))


@slow
class PageTests(_DashboardTestCase):
    def _run(self, target) -> AppTest:
        app = target.run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def _page(self) -> AppTest:
        return self._run(AppTest.from_function(_cash_app, default_timeout=60))

    def _shown(self, app: AppTest) -> str:
        return "\n".join(element.value for element in [*app.markdown, *app.caption])

    def _metrics(self, app: AppTest) -> dict[str, str]:
        return {metric.label: metric.value for metric in app.metric}

    def test_the_overview_shows_the_figures_and_drills_down_to_a_category(self) -> None:
        self._november()
        set_opening_balance("01.11.2026", "1.000,00")

        app = self._page()

        metrics = self._metrics(app)
        self.assertEqual(metrics["Cash received"], "7.732,50 EUR")
        self.assertEqual(metrics["Cash paid"], "1.876,00 EUR")
        self.assertEqual(metrics["Net cash flow"], "5.856,50 EUR")
        self.assertEqual(metrics["Closing balance"], "6.856,50 EUR")
        self.assertEqual(metrics["Average received per month"], "7.732,50 EUR")
        # The figures of the Transactions tab are still there, under their own names.
        self.assertEqual(metrics["Operating income"], "732,50 EUR")
        shown = self._shown(app)
        # Each set of figures says which period it is about: all transactions, or the one chosen.
        self.assertIn("All your transactions, ", shown)
        self.assertIn("the period chosen above.", shown)
        self.assertIn("Nothing was entered before 01.11.2026", "\n".join(element.value for element in app.caption))
        self.assertIn("Income and expenses by month", shown)
        self.assertIn("Cumulative net cash movement", shown)
        self.assertGreaterEqual(len(app.get("vega_lite_chart")), 5)

        app = self._run(app.selectbox(key="cashdash_drill").set_value("rent"))

        shown = self._shown(app)
        self.assertIn(
            "**20.11.2026** · Operating expense · **− 850,00 EUR** · Immobilien Muster KG · Direct debit", shown
        )
        self.assertNotIn("**03.11.2026** · Operating expense · **− 476,00 EUR** · Radteile Muster GmbH", shown)

    def test_filters_change_the_figures_and_an_empty_period_is_no_data(self) -> None:
        self._november()
        app = self._page()

        app = self._run(app.multiselect(key="cashdash_categories").set_value(["rent"]))
        metrics = self._metrics(app)
        self.assertEqual((metrics["Cash received"], metrics["Cash paid"]), ("0,00 EUR", "850,00 EUR"))
        self.assertEqual(metrics["Closing balance"], "–")
        self.assertIn(
            "Only the transactions of the chosen categories or payment methods are counted.", self._shown(app)
        )

        app = self._run(app.multiselect(key="cashdash_categories").set_value([]))
        app = self._run(app.multiselect(key="cashdash_methods").set_value(["cash"]))
        self.assertEqual(self._metrics(app)["Cash received"], "89,90 EUR")

        app = self._run(app.selectbox(key="cashdash_period").set_value(LAST_YEAR))
        self.assertIn("No transactions in this period. That is no data, not 0", app.info[0].value)
        self.assertNotIn("Cash received", self._metrics(app))

        app = self._run(app.selectbox(key="cashdash_period").set_value(CUSTOM))
        self.assertIn(BAD_RANGE, self._shown(app))
        app.date_input(key="cashdash_from").set_value(date(2026, 11, 1))
        app = self._run(app.date_input(key="cashdash_to").set_value(date(2026, 11, 15)))
        # 642,60 + 89,90 + 2.000 + 5.000, all paid in cash or not: the method filter is still on cash.
        self.assertEqual(self._metrics(app)["Cash received"], "89,90 EUR")

    def test_an_empty_workspace_shows_the_no_data_state_and_planned_entries_apart(self) -> None:
        add_recurrence(_rule(start="2026-12-15"))

        app = self._page()

        self.assertIn("No transactions yet", app.info[0].value)
        self.assertIn("No transactions in this period", app.info[1].value)
        shown = self._shown(app)
        self.assertIn("Upcoming planned entries", [header.value for header in app.subheader])
        self.assertIn("**15.12.2026** · Operating expense · 850,00 EUR · Business rent · Immobilien Muster KG", shown)
        self.assertEqual(find_transactions(), [])


if __name__ == "__main__":
    unittest.main()
