"""End-to-end tests of HausKompass Business with the cash history of the synthetic test dataset.

The documents and three years of transactions of Muster Kreativstudio are
put into a business workspace in a temporary folder the way a person
would (business_dataset_cash_check.load_scenario): invoices uploaded, a
CSV file imported, three entries made by hand, a second CSV file with a
duplicate imported, two invoices marked open, two payments linked. Every
expected figure comes from business_dataset_cash_truth.py, which sums the
entries without the app.

Stood in for, as in test_business_mvp_e2e.py: the sign-in (a named
identity), the chat model (scripted replies; the tools, the figures, and
the checks of the answer are real), and the embeddings (word counts).
"""

import io
import json
import zipfile
from datetime import date
from decimal import Decimal

import database_key  # noqa: F401  (a key for the temporary test databases)
from langchain_core.messages import AIMessage
from speed import slow
from test_business_mvp_e2e import ANNA, BEN, TODAY, _MvpTestCase

from document_assistant import business_dataset as ds
from document_assistant import business_dataset_cash as cash
from document_assistant import business_dataset_cash_truth as truth
from document_assistant.business_dataset_cash_check import import_file, load_scenario, value_at
from document_assistant.business_documents import CUSTOMER_INVOICE, SUPPLIER_INVOICE, get_business_document
from document_assistant.business_event_detection import sync_business_events
from document_assistant.business_events import list_events
from document_assistant.business_form_facts import gather_facts
from document_assistant.cash_flow import MANUAL, CashFlowError
from document_assistant.cash_flow_assistant_tools import build_cash_flow_tools
from document_assistant.cash_flow_charts import monthly_frame, net_frame
from document_assistant.cash_flow_comparison import YEAR_TO_DATE, compare_years
from document_assistant.cash_flow_dashboard import DashboardFilter, build_cash_flow_dashboard
from document_assistant.cash_flow_import import DUPLICATE
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.cash_flow_reports import report_bundle, year_period
from document_assistant.document_store import WorkspaceAccessError, list_documents
from document_assistant.invoices import get_invoice
from document_assistant.library_search import search_library
from document_assistant.workspaces import create_business_workspace

TRUTH = truth.truth()
MONTHS = {row["month"]: row for row in TRUTH["monthly"]}


def _money(value: object) -> Decimal:
    return Decimal(str(value))


@slow
class CashHistoryTests(_MvpTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.loaded = load_scenario()
        self.tools = {found.name: found for found in build_cash_flow_tools(self.masker, TODAY)}

    def _tool(self, name: str, **arguments: object) -> dict:
        return json.loads(self.masker.unmask(self.tools[name].invoke(arguments)))

    def _dashboard(self, start: date = cash.FIRST_DAY, end: date = cash.LAST_DAY):
        return build_cash_flow_dashboard(DashboardFilter(start, end), TODAY)

    def test_switching_personal_and_business_shows_each_its_own_and_the_tools_only_in_business(self) -> None:
        before = self._personal_state()
        self.assertEqual(len(find_transactions(Filter())), len(cash.ENTRIES))
        self.workspace_id = None
        self.assertEqual([record.filename for record in list_documents()], ["privat-kindergeld.pdf"])
        with self.assertRaises(CashFlowError):
            build_cash_flow_tools(self.masker, TODAY)
        self.workspace_id = self.business.workspace_id
        self.assertEqual(self._personal_state(), before)
        self.assertEqual(len(find_transactions(Filter())), len(cash.ENTRIES))

    def test_the_invoices_are_classified_and_their_totals_read(self) -> None:
        ids = self.loaded["app_ids"]
        for doc_id, category in (("D03", SUPPLIER_INVOICE), ("D04", SUPPLIER_INVOICE), ("D05", CUSTOMER_INVOICE)):
            self.assertEqual(get_business_document(ids[doc_id]).category, category, doc_id)
        for row in TRUTH["reconciliation"]:
            self.assertEqual(str(get_invoice(ids[row["doc_id"]]).amount("gross")), row["total"], row["doc_id"])

    def test_manual_entries_are_saved_as_entered_by_hand_and_counted_in_november(self) -> None:
        manual = [found for found in find_transactions(Filter()) if found.transaction_id in self.loaded["manual"]]
        self.assertEqual({found.source for found in manual}, {MANUAL})
        self.assertEqual(sorted(str(found.amount) for found in manual), sorted(str(e.amount) for e in cash.MANUAL))
        november = self._tool("get_cash_flow_summary", period="2026-11")
        for name in ("operating_income", "operating_expenses", "net_cash_flow"):
            self.assertEqual(november[name], MONTHS["2026-11"][name], name)
        self.assertEqual(november["not_operating"]["private_withdrawals"], MONTHS["2026-11"]["private_withdrawals"])

    def test_the_duplicate_row_is_flagged_left_out_and_a_second_import_of_the_file_adds_nothing(self) -> None:
        statuses, batch = self.loaded["november"]
        self.assertEqual(statuses.count(DUPLICATE), 1)
        self.assertEqual((batch.imported, batch.left_out), (len(cash.november_rows()) - 1, 1))
        software = self._tool("get_transaction_history", period="2026-11", category="Software")
        self.assertEqual(software["count"], 1)
        with self.assertRaises(CashFlowError):
            import_file(cash.NOVEMBER_FILE)
        self.assertEqual(len(find_transactions(Filter())), len(cash.ENTRIES))

    def test_the_chart_data_follow_the_months_and_show_the_negative_months(self) -> None:
        dashboard = self._dashboard()
        bars, net = monthly_frame(dashboard), net_frame(dashboard)
        self.assertEqual(len(bars), 2 * len(MONTHS))
        self.assertEqual(len(net), len(MONTHS))
        below = [f"{flow.month:%Y-%m}" for flow in dashboard.months if flow.net < 0]
        self.assertEqual(below, TRUTH["negative_months"]["net_cash_flow_below_0"])
        self.assertAlmostEqual(
            float(net["Cumulative"].iloc[-1]), float(sum(_money(row["net_cash_flow"]) for row in MONTHS.values()))
        )
        july = next(flow for flow in dashboard.months if flow.month == date(2025, 7, 1))
        self.assertEqual(str(july.operating_income), MONTHS["2025-07"]["operating_income"])

    def test_historical_comparisons_agree_with_the_keys(self) -> None:
        later = TRUTH["year_over_year"][1]
        comparison = compare_years(2025, 2026, TODAY, YEAR_TO_DATE, cutoff=(11, 30))
        self.assertEqual(str(comparison.total("income").absolute), later["operating_income"]["difference"])
        self.assertEqual(str(comparison.total("expense").absolute), later["operating_expenses"]["difference"])
        whole = self._tool("compare_financial_periods", period_a="2024", period_b="2025")
        earlier = TRUTH["year_over_year"][0]
        self.assertEqual(whole["operating_income"], earlier["operating_income"])
        self.assertEqual(
            whole["expense_category_with_largest_increase"], earlier["expense_category_with_largest_increase"]
        )
        # 2024 is a leap year: the app says the two years are not of the same length.
        self.assertFalse(whole["comparable_like_for_like"])
        self.assertIn("Period A has 366 days and period B 365", whole["warnings"][0])

    def test_every_expected_financial_answer_is_what_the_tools_give(self) -> None:
        for answer in truth.expected_answers():
            result = self._tool(answer["tool"], **answer["arguments"])
            for path, expected in answer["expected"].items():
                self.assertEqual(value_at(result, path), expected, f"{answer['question_id']} {path}")

    def test_a_scripted_answer_about_materials_is_backed_by_the_tool(self) -> None:
        materials = TRUTH["yearly"]["2026"]["categories"]["expense"]["materials"]
        answer = self._ask(
            "Wie viel habe ich 2026 für Material ausgegeben?",
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_expenses_by_category",
                        "args": {"period": "2026", "category": "Material"},
                        "id": "call_1",
                    }
                ],
            ),
            # Simulated: the model's reply is scripted; the tool and its figures are real.
            AIMessage(content=f"2026 hast du bis November {materials.replace('.', ',')} EUR für Material ausgegeben."),
        )
        [call] = answer.tool_calls
        result = json.loads(self.masker.unmask(call.result))
        self.assertEqual((call.failed, result["total_of_matched_categories"]), (False, materials))
        self.assertEqual(answer.unverified_dates, [])

    def test_questions_without_data_get_no_figures(self) -> None:
        before = self._tool("get_cash_flow_summary", period="2023")
        self.assertFalse(before["has_records"])
        self.assertIsNone(before["operating_income"])
        deposit = self._tool("get_transaction_history", period="2026", search="Kaution")
        self.assertEqual(deposit["count"], 0)
        december = self._tool("get_cash_flow_summary", period="2026-12")
        self.assertEqual(december["months"][0]["transactions"], 0)

    def test_deadline_reminders_and_overdue_invoices(self) -> None:
        sync_business_events(ds.OWNER, TODAY)
        due = {event.due_date for event in list_events()}
        self.assertIn(ds.SUPPLIES_INVOICE.due, due)
        incoming = self._tool("get_open_invoices", direction="incoming")
        self.assertEqual(incoming["open_count"], TRUTH["outstanding"]["payables"]["count"])
        self.assertEqual(incoming["overdue_count"], 2)
        self.assertEqual(incoming["open_total_by_currency"], {"EUR": TRUTH["outstanding"]["payables"]["total"]})
        outgoing = self._tool("get_open_invoices", direction="outgoing")
        [wedding] = outgoing["open"]
        self.assertEqual((wedding["number"], wedding["open_amount"]), (ds.WEDDING_INVOICE.number, "130.00"))
        self.assertEqual([payment["amount"] for payment in wedding["payment_transactions"]], ["150.00"])

    def test_the_form_facts_give_the_start_of_the_business(self) -> None:
        self._upload("D01")
        values = [candidate.value for candidate in gather_facts(TODAY).get("start_date", [])]
        self.assertEqual(values[0], ds.day(ds.STARTED_ON))
        self.assertEqual(ds.STARTED_ON, cash.FIRST_DAY)

    def test_the_accountant_export_is_reproducible_and_counts_the_year(self) -> None:
        period = year_period(2025, TODAY)
        first = report_bundle(period)
        self.assertEqual(report_bundle(period), first)
        with zipfile.ZipFile(io.BytesIO(first)) as bundle:
            [name] = [name for name in bundle.namelist() if "documents-manifest" in name]
            listed = json.loads(bundle.read(name))["transactions"]
        year = TRUTH["yearly"]["2025"]
        self.assertEqual(len(listed), year["transactions"])
        spent = sum(_money(entry["amount"]) for entry in listed if entry["type"] == "operating_expense")
        self.assertEqual(str(spent), year["operating_expenses"])
        self.assertNotIn(ds.TAX_NUMBER, first.decode("latin-1"))

    def test_workspaces_are_isolated(self) -> None:
        self.user = BEN
        with self.assertRaises(WorkspaceAccessError):
            find_transactions(Filter())
        self.user = ANNA
        second = create_business_workspace(ANNA, "Zweites Studio (Test)")
        self.workspace_id = second.workspace_id
        self.assertEqual(find_transactions(Filter()), [])
        self.assertEqual(self._dashboard().operating_income, 0)
        self.workspace_id = None
        found = search_library(self.embeddings, "test-model", self.masker, "Rechnung Henna", today=TODAY)
        self.assertNotIn(ds.BY_ID["D03"].filename, json.dumps([str(result) for result in found], ensure_ascii=False))
