"""The cash flow tools of the business assistant: periods, routing, figures, and the evaluation questions.

The evaluation questions (evaluation/cash_flow_questions.json) carry
figures worked out from the rules of the synthetic history; each is run
here against the real tools and their aggregation layer.
"""

import json
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import business_samples as samples
import invoice_samples as invoices_of
from cash_flow_history import AS_OF, history, load_history, operating
from test_business_chat import OFFICE_LINES
from test_cash_flow import _CashFlowTestCase

from document_assistant.cash_flow import (
    INTERNAL_TRANSFER,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    add_transaction,
    delete_transaction,
)
from document_assistant.cash_flow_assistant import (
    cash_flow_summary,
    category_breakdown,
    match_categories,
    parse_period,
    transaction_list,
)
from document_assistant.cash_flow_assistant_tools import (
    COMPARE_TOOL,
    HISTORY_TOOL,
    OPEN_INVOICES_TOOL,
    build_cash_flow_tools,
    route_note,
    route_question,
)
from document_assistant.cash_flow_categories import rename_category
from document_assistant.cash_flow_period_comparison import compare_periods, default_periods
from document_assistant.invoice_payments import record_payment
from document_assistant.invoice_reading import sync_invoices
from document_assistant.invoices import OPEN, list_invoices, set_payment_status
from document_assistant.pii_masking import PiiMasker

TODAY = AS_OF
QUESTIONS = json.loads(
    (Path(__file__).parent.parent / "evaluation" / "cash_flow_questions.json").read_text(encoding="utf-8")
)
CASES = QUESTIONS["cases"]


def value_at(result: dict, path: str) -> object:
    """The value at a dotted path such as "months.0.status"."""
    found: object = result
    for part in path.split("."):
        found = found[int(part)] if isinstance(found, list) else found[part]  # type: ignore[index]
    return found


class PeriodTests(unittest.TestCase):
    def test_a_period_is_a_year_a_month_a_day_or_a_range_of_them(self) -> None:
        for text, expected in (
            ("2026", (date(2026, 1, 1), date(2026, 12, 31))),
            ("2026-11", (date(2026, 11, 1), date(2026, 11, 30))),
            ("2024-02", (date(2024, 2, 1), date(2024, 2, 29))),
            ("2025-02", (date(2025, 2, 1), date(2025, 2, 28))),
            ("2026-03-15", (date(2026, 3, 15), date(2026, 3, 15))),
            ("2025-01..2025-11", (date(2025, 1, 1), date(2025, 11, 30))),
            (" 2025-12-15..2026 ", (date(2025, 12, 15), date(2026, 12, 31))),
            ("", (date(2026, 1, 1), TODAY)),
        ):
            self.assertEqual(parse_period(text, TODAY), expected, text)

    def test_anything_else_is_refused_with_how_to_write_it(self) -> None:
        for text in ("November", "2026-13", "2026-02-30", "2026-11..2026-01", "1900", "2026; DROP TABLE x", "2026.."):
            with self.assertRaises(ValueError, msg=text):
                parse_period(text, TODAY)
        with self.assertRaisesRegex(ValueError, "at most 10 years"):
            parse_period("2000..2026", TODAY)

    def test_the_default_comparison_is_this_year_to_date_against_the_same_days_of_last_year(self) -> None:
        self.assertEqual(
            default_periods(TODAY),
            ((date(2025, 1, 1), date(2025, 12, 3)), (date(2026, 1, 1), date(2026, 12, 3))),
        )
        # 29 February has no day in the year before: 28 February.
        self.assertEqual(default_periods(date(2028, 2, 29))[0], (date(2027, 1, 1), date(2027, 2, 28)))


class RouteTests(unittest.TestCase):
    def test_every_evaluation_question_is_routed_to_its_tools(self) -> None:
        for case in CASES:
            route = route_question(case["question"])
            with self.subTest(case["id"]):
                for name in case["route"]:
                    self.assertIn(name, route.tools)
                self.assertIn(case["tool"], route.tools)
                self.assertEqual(route.documents, case["documents"])

    def test_a_question_about_a_letter_needs_documents_and_no_figures(self) -> None:
        for question in ("What does the Finanzamt letter request?", "Was steht im Mietvertrag zur Kündigung?"):
            route = route_question(question)
            self.assertFalse(route.structured, question)
            self.assertTrue(route.documents, question)
            self.assertEqual(route_note(route), "")
        self.assertFalse(route_question("Hallo!").structured)

    def test_a_question_that_needs_both_says_so(self) -> None:
        route = route_question("Warum waren meine Ausgaben im Oktober höher als im September?")
        self.assertIn(COMPARE_TOOL, route.tools)
        self.assertTrue(route.documents)
        note = route_note(route)
        self.assertIn("call compare_financial_periods", note)
        self.assertIn("search_saved_documents", note)
        self.assertIn(HISTORY_TOOL, route_question("Show me the transactions of October").tools)
        self.assertIn(OPEN_INVOICES_TOOL, route_question("Welche Rechnungen sind noch unbezahlt?").tools)


class _HistoryTestCase(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loaded = load_history()
        self.masker = PiiMasker()
        self.tools = {tool.name: tool for tool in build_cash_flow_tools(self.masker, TODAY)}

    def _run(self, name: str, **args) -> dict:
        return json.loads(self.masker.unmask(self.tools[name].invoke(args)))


class EvaluationTests(_HistoryTestCase):
    def test_the_expected_figures_are_those_of_the_rules_of_the_history(self) -> None:
        """The answer keys come from the rules, not from the code under test."""
        self.assertEqual(operating(OPERATING_INCOME, date(2026, 11, 1), date(2026, 11, 30)), Decimal("4235.50"))
        self.assertEqual(operating(OPERATING_EXPENSE, date(2026, 11, 1), date(2026, 11, 30)), Decimal("2447.00"))
        materials = sum(
            (amount for day, _, amount, category, _ in history() if category == "materials" and day.year == 2026),
            Decimal(0),
        )
        self.assertEqual(materials, Decimal("11088.00"))
        january_to_november = [
            operating(kind, date(year, 1, 1), date(year, 11, 30))
            for year in (2025, 2026)
            for kind in (OPERATING_INCOME, OPERATING_EXPENSE)
        ]
        self.assertEqual(january_to_november, [Decimal(44660), Decimal(25107), Decimal(43263), Decimal(25857)])

    def test_every_question_on_the_history_gets_its_expected_figures_from_the_tools(self) -> None:
        for case in (case for case in CASES if case["fixture"] == "history"):
            result = self._run(case["tool"], **case["args"])
            with self.subTest(case["id"]):
                for path, expected in case["expected"].items():
                    self.assertEqual(value_at(result, path), expected, f"{case['id']} {path}")
                for path, count in case.get("only_items", {}).items():
                    self.assertEqual(len(value_at(result, path)), count, f"{case['id']} {path}")  # type: ignore[arg-type]

    def test_the_cases_cover_both_languages_and_every_tool(self) -> None:
        self.assertEqual({case["language"] for case in CASES}, {"en", "de"})
        self.assertEqual(
            {case["tool"] for case in CASES},
            {
                "get_cash_flow_summary",
                "get_income_by_category",
                "get_expenses_by_category",
                "compare_financial_periods",
                "get_open_invoices",
                "get_transaction_history",
            },
        )
        for case in CASES:
            self.assertTrue(case["reference_answer"].strip(), case["id"])
            self.assertTrue(case["expected"], case["id"])


class OpenInvoiceEvaluationTests(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        for name, lines in (
            ("lieferantenrechnung.pdf", invoices_of.SUPPLIER_LINES),
            ("rechnung-kopie.pdf", invoices_of.DUPLICATE_LINES),
            ("buerobedarf.pdf", OFFICE_LINES),
            ("kundenrechnung.pdf", invoices_of.CUSTOMER_LINES),
        ):
            self._add(name, samples.pdf(lines))
        sync_invoices()
        found = {invoice.filename: invoice.document_id for invoice in list_invoices()}
        set_payment_status(found["lieferantenrechnung.pdf"], OPEN, True)
        self.payment = record_payment(found["buerobedarf.pdf"], "200,00", "01.12.2026", True, create_new=True)
        self.masker = PiiMasker()
        self.tools = {tool.name: tool for tool in build_cash_flow_tools(self.masker, TODAY)}

    def test_the_open_invoice_questions_get_their_expected_figures(self) -> None:
        for case in (case for case in CASES if case["fixture"] == "invoices"):
            result = json.loads(self.masker.unmask(self.tools[case["tool"]].invoke(case["args"])))
            with self.subTest(case["id"]):
                for path, value in case["expected"].items():
                    self.assertEqual(value_at(result, path), value, f"{case['id']} {path}")

    def test_an_open_invoice_names_its_source_and_the_transaction_that_paid_a_part(self) -> None:
        result = json.loads(self.masker.unmask(self.tools["get_open_invoices"].invoke({"direction": "incoming"})))
        first, second = result["open"]
        self.assertEqual(first["due_date_source"], {"page": 1, "passage": "Zahlbar bis 17.11.2026"})
        self.assertTrue(first["overdue"])
        self.assertEqual(first["payment_status"], "Open (not paid)")
        self.assertEqual(second["payment_status"], "Partially paid")
        self.assertEqual(
            second["payment_transactions"],
            [{"transaction_id": self.payment.transaction_id, "amount": "200.00", "on": "2026-12-01"}],
        )
        # The customer invoice nobody set a status for is not "open": it is apart, and only for outgoing.
        self.assertEqual(result["status_not_known_count"], 0)
        outgoing = json.loads(self.masker.unmask(self.tools["get_open_invoices"].invoke({"direction": "outgoing"})))
        self.assertEqual((outgoing["open_count"], outgoing["status_not_known_count"]), (0, 1))
        self.assertEqual(outgoing["status_not_known_total_by_currency"], {"EUR": "642.60"})
        with self.assertRaises(ValueError):
            self.tools["get_open_invoices"].invoke({"direction": "sideways"})


class SummaryTests(_HistoryTestCase):
    def test_transfers_and_owner_money_stay_out_of_the_operating_figures(self) -> None:
        result = cash_flow_summary(TODAY, "2024")
        self.assertEqual(result["operating_income"], "45480.00")
        self.assertEqual(
            result["cash_paid"], str(operating(OPERATING_EXPENSE, date(2024, 1, 1), date(2024, 12, 31)) + 12000)
        )
        self.assertEqual(result["not_operating"]["internal_transfers_in_no_figure"], "6000.00")
        self.assertEqual(result["source"]["records_start"], "2024-01-01")
        self.assertIsNone(result["closing_balance"])
        self.assertIn("Set an opening balance to see the closing balance.", result["incomplete_or_missing"])

    def test_a_month_in_progress_and_months_without_records_are_named_and_have_no_zero(self) -> None:
        december = cash_flow_summary(TODAY, "2026-12")
        self.assertEqual(december["months"][0]["status"], "In progress: the month has not ended")
        self.assertIn("12.2026 has not ended: counted up to today.", december["incomplete_or_missing"])
        self.assertIsNone(december["monthly_average"])
        before = cash_flow_summary(TODAY, "2023")
        self.assertFalse(before["has_records"])
        self.assertIsNone(before["cash_received"])
        self.assertTrue(all(month["net_cash_flow"] is None for month in before["months"]))
        self.assertTrue(any("No records for 01.2023" in note for note in before["incomplete_or_missing"]))
        self.assertTrue(
            any("Nothing was entered before 01.01.2024" in note for note in before["incomplete_or_missing"])
        )

    def test_the_same_data_gives_the_same_result_and_a_change_a_new_fingerprint(self) -> None:
        first, again = cash_flow_summary(TODAY, "2026-11"), cash_flow_summary(TODAY, "2026-11")
        self.assertEqual(first, again)
        saved = add_transaction(
            {
                "transaction_date": "2026-11-30",
                "transaction_type": OPERATING_INCOME,
                "amount": "10,00",
                "category": "other_income",
            }
        )
        changed = cash_flow_summary(TODAY, "2026-11")
        self.assertNotEqual(changed["source"]["fingerprint"], first["source"]["fingerprint"])
        self.assertEqual(changed["operating_income"], "4245.50")
        delete_transaction(saved.transaction_id)
        self.assertEqual(cash_flow_summary(TODAY, "2026-11"), first)

    def test_a_transfer_entered_alone_is_in_no_figure(self) -> None:
        result = transaction_list(TODAY, "2026-11", transaction_type=INTERNAL_TRANSFER)
        self.assertEqual((result["count"], result["sums_by_currency"]["EUR"]["internal_transfers"]), (1, "500.00"))
        self.assertEqual(result["sums_by_currency"]["EUR"]["operating_expenses"], "0.00")


class CategoryTests(_HistoryTestCase):
    def test_a_category_is_found_by_its_english_german_or_earlier_name(self) -> None:
        self.assertEqual([found.category_id for found in match_categories("Miete", "expense")], ["rent"])
        self.assertEqual([found.category_id for found in match_categories("materials", "expense")], ["materials"])
        rename_category("materials", "Werkstattbedarf")
        for name in ("Werkstattbedarf", "Materials", "Material"):
            self.assertEqual([found.category_id for found in match_categories(name, "expense")], ["materials"], name)
        result = category_breakdown("expense", TODAY, "2026", "Materials")
        [row] = result["categories"]
        self.assertEqual((row["category"], row["former_names"]), ("Werkstattbedarf", ["Materials"]))
        self.assertEqual(row["total"], "11088.00")
        # With a category asked for, every transaction of it is the evidence.
        self.assertEqual(len(row["evidence"]), 11)
        self.assertEqual(row["evidence"][0]["counterparty"], "Radteile Muster GmbH")

    def test_an_unknown_category_lists_the_ones_that_exist_and_a_category_without_entries_is_zero(self) -> None:
        unknown = category_breakdown("expense", TODAY, "2026", "Yacht")
        self.assertEqual(unknown["categories"], [])
        self.assertIn("Business rent", unknown["no_category_matched"])
        marketing = category_breakdown("expense", TODAY, "2025", "Marketing")
        self.assertEqual(
            (marketing["total_of_matched_categories"], marketing["categories"][0]["total"]), ("0.00", "0.00")
        )
        with self.assertRaises(ValueError):
            category_breakdown("profit", TODAY)

    def test_without_a_category_each_total_has_its_largest_transactions(self) -> None:
        result = category_breakdown("expense", TODAY, "2025")
        top = result["categories"][0]
        self.assertEqual((top["category"], top["total"]), ("Business rent", "10800.00"))
        self.assertEqual(len(top["evidence"]), 3)
        repair = next(row for row in result["categories"] if row["category_id"] == "professional_services")
        self.assertEqual(repair["evidence"][0]["counterparty"], "Werkstatt Muster")


class ComparisonTests(_HistoryTestCase):
    def test_uneven_periods_carry_warnings(self) -> None:
        result = compare_periods(TODAY, "2026-10", "2026-11..2026-12")
        self.assertFalse(result["comparable_like_for_like"])
        warnings = " ".join(result["warnings"])
        self.assertIn("Period A has 31 days and period B 61", warnings)
        self.assertIn("Period B ends after today (03.12.2026)", warnings)
        before = compare_periods(TODAY, "2023", "2024")
        self.assertIsNone(before["operating_income"]["period_a"])
        self.assertEqual(before["operating_income"]["percent"], "N/A")
        self.assertIn("Period A starts before the records do (01.01.2024)", " ".join(before["warnings"]))

    def test_a_prior_zero_is_n_a_and_a_negative_base_is_taken_without_its_sign(self) -> None:
        result = compare_periods(TODAY, "2025-03", "2026-03")
        marketing = next(row for row in result["categories"] if row["category_id"] == "marketing")
        self.assertEqual((marketing["period_a"], marketing["percent"]), ("0.00", "N/A"))
        # March 2025 has a negative operating net (-3.288,00): getting better is a gain.
        net = result["operating_net_cash_flow"]
        self.assertEqual(net["period_a"], "-3288.00")
        self.assertGreater(Decimal(net["percent"]), 0)

    def test_only_both_periods_or_neither_are_accepted(self) -> None:
        with self.assertRaisesRegex(ValueError, "both periods"):
            compare_periods(TODAY, "2025", "")
