"""The cash flow tools in the business chat: authorization, isolation, read only, and answers in German and English."""

import json
from contextlib import closing

import database_key  # noqa: F401  (a key for the temporary test databases)
from cash_flow_history import AS_OF, load_history
from langchain_core.messages import AIMessage, HumanMessage
from test_business_chat import _call
from test_business_documents import ANNA, BEN
from test_cash_flow import _CashFlowTestCase
from test_chat_tools import ScriptedChatModel
from test_document_search import RecordingEmbeddings

from document_assistant.cash_flow import CashFlowError
from document_assistant.cash_flow_assistant import (
    authorize,
    cash_flow_summary,
    category_breakdown,
    open_invoice_list,
    transaction_list,
)
from document_assistant.cash_flow_assistant_tools import (
    CASH_FLOW_NOTES,
    CASH_FLOW_TOOL_NAMES,
    WORKSPACE_CHANGED,
    build_cash_flow_tools,
)
from document_assistant.cash_flow_period_comparison import compare_periods
from document_assistant.chat_graph import ChatContext, Retrieved, answer_question
from document_assistant.chat_tools import TOOL_LABELS
from document_assistant.document_store import DATABASE_PATH, WorkspaceAccessError, _connect
from document_assistant.invoice_reading import sync_invoices
from document_assistant.pii_masking import PiiMasker
from document_assistant.tool_registry import BUSINESS_TOOLS, chat_toolset, set_switched_on, tool_key
from document_assistant.workspaces import create_business_workspace

TODAY = AS_OF
# Every read the tools offer, as the model could call it.
READS = (
    lambda: cash_flow_summary(TODAY),
    lambda: category_breakdown("expense", TODAY),
    lambda: compare_periods(TODAY),
    lambda: open_invoice_list(TODAY),
    lambda: transaction_list(TODAY),
)


def _snapshot() -> dict[str, list]:
    """Every row of every table of the open workspace's database."""
    with closing(_connect(DATABASE_PATH)) as connection:
        tables = [
            name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
        ]
        return {table: [tuple(row) for row in connection.execute(f'SELECT * FROM "{table}"')] for table in tables}


class _ChatTestCase(_CashFlowTestCase):
    def setUp(self) -> None:
        super().setUp()
        load_history()
        self.masker = PiiMasker()
        self.embeddings = RecordingEmbeddings(["rechnung", "miete"])

    def _toolset(self, question: str = ""):
        return chat_toolset(self.embeddings, "test-model", self.masker, None, TODAY, question=question)

    def _ask(self, question: str, *replies: AIMessage):
        toolset = self._toolset(question)
        model = ScriptedChatModel(*replies)
        answer = answer_question(
            ChatContext(
                model,
                toolset.tools,
                lambda: Retrieved([]),
                TODAY,
                excerpts_source="the user's saved documents",
                tool_notes=toolset.notes,
            ),
            [HumanMessage(content=question)],
        )
        return answer, model


class IntegrationTests(_ChatTestCase):
    def test_a_business_chat_has_the_six_approved_tools_with_labels_and_descriptions(self) -> None:
        names = [tool.name for tool in self._toolset().tools]
        for name in CASH_FLOW_TOOL_NAMES:
            self.assertIn(name, names)
            self.assertIn(name, TOOL_LABELS)
            self.assertIn(name, [tool.name for tool in BUSINESS_TOOLS])
        # No tool takes SQL or a free query: only periods, names, and choices.
        for tool in build_cash_flow_tools(self.masker, TODAY):
            for argument in tool.args:
                self.assertNotIn("sql", argument.casefold())
                self.assertNotIn("query", argument.casefold())
        self.workspace_id = None
        self.assertFalse(set(CASH_FLOW_TOOL_NAMES) & {tool.name for tool in self._toolset().tools})

    def test_the_question_is_routed_and_the_rules_are_in_the_instructions(self) -> None:
        notes = self._toolset("Warum waren meine Ausgaben im Oktober höher?").notes
        self.assertIn(CASH_FLOW_NOTES, notes)
        self.assertIn("call compare_financial_periods", notes)
        self.assertIn("evidence from documents", notes)
        for phrase in (
            "Never give a reason that no transaction or document states",
            "never work out a total, average, difference, or percentage yourself",
            "names the period they cover",
            "A value of null is no records, never 0",
            "Answer in the language of the question",
        ):
            self.assertIn(phrase, CASH_FLOW_NOTES)
        self.assertNotIn("How this question is routed", self._toolset("Was steht im Mietvertrag?").notes)

    def test_a_tool_that_is_switched_off_is_neither_offered_nor_pointed_to(self) -> None:
        set_switched_on(tool_key("compare_financial_periods"), False)
        toolset = self._toolset("Compare 2025 against 2026")
        self.assertNotIn("compare_financial_periods", [tool.name for tool in toolset.tools])
        # The question needs only that tool: no routing hint is left.
        self.assertNotIn("How this question is routed", toolset.notes)
        self.assertIn("switched these tools off: compare_financial_periods", toolset.notes)

    def test_results_reach_the_model_masked(self) -> None:
        [tool] = [tool for tool in build_cash_flow_tools(self.masker, TODAY) if tool.name == "get_transaction_history"]
        result = tool.invoke({"period": "2026-11", "search": "Inhaberin"})
        self.assertIn("transactions", json.loads(result))
        self.assertEqual(json.loads(self.masker.unmask(result))["count"], 1)


class AuthorizationTests(_ChatTestCase):
    def test_another_account_is_refused_by_every_read_and_the_tools(self) -> None:
        self.user = BEN
        for read in READS:
            with self.assertRaises(WorkspaceAccessError):
                read()
        with self.assertRaises(WorkspaceAccessError):
            build_cash_flow_tools(self.masker, TODAY)

    def test_the_personal_workspace_has_no_cash_flow(self) -> None:
        self.workspace_id = None
        for read in READS:
            with self.assertRaises(CashFlowError):
                read()

    def test_every_call_checks_the_workspace_again(self) -> None:
        tools = {tool.name: tool for tool in build_cash_flow_tools(self.masker, TODAY)}
        self.assertTrue(json.loads(tools["get_cash_flow_summary"].invoke({}))["has_records"])
        # Another business of the same account is opened while the tools are still about the first.
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        for name in CASH_FLOW_TOOL_NAMES:
            with self.assertRaisesRegex(WorkspaceAccessError, WORKSPACE_CHANGED):
                tools[name].invoke({})
        self.user = BEN
        with self.assertRaises(WorkspaceAccessError):
            tools["get_cash_flow_summary"].invoke({})

    def test_a_second_workspace_sees_none_of_the_first(self) -> None:
        first = authorize()
        self.workspace_id = create_business_workspace(ANNA, "Zweites Geschäft").workspace_id
        self.assertNotEqual(authorize(), first)
        summary = cash_flow_summary(TODAY, "2026")
        self.assertFalse(summary["has_records"])
        self.assertEqual(summary["source"]["transactions_counted"], 0)
        self.assertEqual(transaction_list(TODAY, "2024..2026")["count"], 0)
        self.assertIsNone(compare_periods(TODAY)["operating_income"]["period_b"])


class ReadOnlyTests(_ChatTestCase):
    def test_no_tool_call_changes_anything_stored(self) -> None:
        # The invoices are read from the documents once; after that, reading writes nothing.
        sync_invoices()
        before = _snapshot()
        tools = build_cash_flow_tools(self.masker, TODAY)
        for tool in tools:
            tool.invoke({})
        compare = next(tool for tool in tools if tool.name == "compare_financial_periods")
        compare.invoke({"period_a": "2025-01..2025-11", "period_b": "2026-01..2026-11"})
        self.assertEqual(_snapshot(), before)

    def test_text_that_looks_like_sql_is_only_text(self) -> None:
        before = _snapshot()
        found = transaction_list(TODAY, "2026", search="'; DROP TABLE cash_flow_transactions; --")
        self.assertEqual(found["count"], 0)
        unknown = category_breakdown("expense", TODAY, "2026", "x' OR '1'='1")
        self.assertEqual(unknown["categories"], [])
        self.assertEqual(_snapshot(), before)
        with self.assertRaises(ValueError):
            transaction_list(TODAY, "2026", transaction_type="operating_income' OR 1=1 --")


class AnswerTests(_ChatTestCase):
    def test_an_english_answer_gives_the_figure_of_the_tool_with_its_period_and_source(self) -> None:
        answer, model = self._ask(
            "What was my cash income in November?",
            _call("get_cash_flow_summary", period="2026-11"),
            AIMessage(
                content="In November 2026 (01.11.2026-30.11.2026) the business received 4,235.50 EUR, all of it "
                "operating income, according to the cash flow of this workspace. 11 transactions are not yet "
                "reconciled with the account."
            ),
        )
        [call] = answer.tool_calls
        self.assertEqual((call.name, call.failed), ("get_cash_flow_summary", False))
        result = json.loads(self.masker.unmask(call.result))
        self.assertEqual(result["operating_income"], "4235.50")
        self.assertFalse(answer.missing_citation)
        self.assertEqual(answer.unverified_dates, [])
        instructions = model.received[0][0].content
        self.assertIn("Cash flow analysis:", instructions)
        self.assertIn("call get_cash_flow_summary before you answer", instructions)

    def test_a_german_why_question_is_explained_from_the_compared_transactions(self) -> None:
        answer, model = self._ask(
            "Warum waren meine Ausgaben im Oktober höher?",
            _call("compare_financial_periods", period_a="2026-09", period_b="2026-10"),
            AIMessage(
                content="Im Oktober 2026 lagen die Betriebsausgaben bei 2.419,00 EUR, 28,00 EUR mehr als im "
                "September (2.391,00 EUR). Der Anstieg liegt allein beim Material: Die Zahlung an Radteile "
                "Muster GmbH vom 08.10.2026 betrug 1.120,00 EUR statt 1.092,00 EUR (Cashflow dieses "
                "Arbeitsbereichs)."
            ),
        )
        result = json.loads(self.masker.unmask(answer.tool_calls[0].result))
        self.assertEqual(result["expense_increases"][0]["category"], "Materials")
        self.assertFalse(answer.missing_citation)
        self.assertEqual(answer.unverified_dates, [])
        self.assertIn("evidence from documents", model.received[0][0].content)

    def test_a_figure_that_no_tool_returned_is_flagged(self) -> None:
        answer, _ = self._ask(
            "What is my average monthly cash outflow?",
            _call("get_cash_flow_summary"),
            AIMessage(content="On average 3.999,99 EUR leave the business every month."),
        )
        self.assertEqual(
            json.loads(self.masker.unmask(answer.tool_calls[0].result))["monthly_average"]["cash_paid"], "3350.64"
        )
        self.assertTrue(answer.missing_citation)

    def test_a_failed_call_reaches_the_model_as_a_message_it_can_correct(self) -> None:
        answer, model = self._ask(
            "How much did I spend in Novembr?",
            _call("get_cash_flow_summary", period="Novembr"),
            AIMessage(content="Please tell me which month you mean."),
        )
        [call] = answer.tool_calls
        self.assertTrue(call.failed)
        self.assertIn("is not a period", call.result)
        self.assertIn("YYYY-MM", model.received[1][-1].content)
