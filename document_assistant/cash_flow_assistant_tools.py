"""The cash flow tools of the business assistant, what it is told about them, and how a question is routed.

Six approved tools, each a thin wrapper of one read-only function of
cash_flow_assistant.py or cash_flow_period_comparison.py:

- get_cash_flow_summary: cash in, cash out, net, months, averages.
- get_income_by_category / get_expenses_by_category: totals by category,
  with the transactions behind them.
- compare_financial_periods: two periods, with what changed and why.
- get_open_invoices: invoices still open, with recorded payments.
- get_transaction_history: the transactions that fit a filter.

The model passes only typed values (a period, a category name, a
direction); there is no tool that takes SQL or a free query. Each call is
authorized anew: the open workspace must still be the business workspace
the tools were built for, so a tool never reads another workspace, even
if the workspace was switched during the answer. Every result is masked
like all other tool results before the model sees it.

route_question decides from the wording of a question, in German or
English, whether it needs the structured figures of the cash flow, the
evidence of documents, or both. Its note is a hint for the model; the
answer checks (answer_checks.py) still flag any amount that no tool
result or document holds.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from document_assistant.business_documents import INCOMING
from document_assistant.cash_flow import EXPENSE, INCOME
from document_assistant.cash_flow_assistant import (
    authorize,
    cash_flow_summary,
    category_breakdown,
    open_invoice_list,
    transaction_list,
)
from document_assistant.cash_flow_period_comparison import compare_periods
from document_assistant.document_store import DATABASE_PATH, WorkspaceAccessError
from document_assistant.pii_masking import PiiMasker

SUMMARY_TOOL = "get_cash_flow_summary"
INCOME_TOOL = "get_income_by_category"
EXPENSES_TOOL = "get_expenses_by_category"
COMPARE_TOOL = "compare_financial_periods"
OPEN_INVOICES_TOOL = "get_open_invoices"
HISTORY_TOOL = "get_transaction_history"
CASH_FLOW_TOOL_NAMES = (SUMMARY_TOOL, INCOME_TOOL, EXPENSES_TOOL, COMPARE_TOOL, OPEN_INVOICES_TOOL, HISTORY_TOOL)
SEARCH_TOOL = "search_saved_documents"

WORKSPACE_CHANGED = "The open workspace is no longer the one this conversation is about. Ask the question again."

CASH_FLOW_NOTES = (
    "Cash flow analysis: the cash flow of this workspace holds the money that actually came in and went "
    "out, as entered on the Cash flow page. For cash income, expenses, spending, net cash flow, monthly "
    "figures and averages, negative months, and categories, call get_cash_flow_summary, "
    "get_income_by_category, or get_expenses_by_category; to compare periods or to find what increased, "
    "call compare_financial_periods; for single payments, get_transaction_history; for invoices that are "
    "still open, get_open_invoices. sum_business_spending gives invoiced amounts, not payments: use it only "
    "for what was invoiced. Write a period as YYYY, YYYY-MM, YYYY-MM-DD, or two of them joined by '..' "
    "(January to November 2026 is 2026-01..2026-11); leave it empty when the question names none, which "
    "is this year up to today, and for a comparison without periods this year up to today against the "
    "same days of last year. To explain a change, such as higher expenses in October, compare that month "
    "with the month before and say so, then explain only with the categories and transactions the tool "
    "returns and with what the excerpts or search_saved_documents show about their invoices or contracts, "
    "cited with document and page. Never give a reason that no transaction or document states, never name "
    "a transaction a tool did not return, and never work out a total, average, difference, or percentage "
    "yourself. Every answer with cash flow figures names the period they cover (up to today, if it has not "
    "ended), the currency, and that they come from the cash flow of this workspace, and repeats what "
    "incomplete_or_missing and warnings say about them, such as months without records, a month in "
    "progress, transactions not yet reconciled, or periods of different length. A value of null is no "
    "records, never 0. A percentage the tool gives as N/A stays N/A. Answer in the language of the "
    "question; in German write amounts as 1.234,56 EUR. "
)


@dataclass(frozen=True)
class Route:
    """What a question needs: the cash flow tools to call, and whether documents must back the answer."""

    tools: tuple[str, ...] = ()
    documents: bool = False

    @property
    def structured(self) -> bool:
        return bool(self.tools)


def _any(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), re.IGNORECASE)


# Wording in English and German that asks for a tool, in the order the tools are suggested.
_RULES = (
    (
        OPEN_INVOICES_TOOL,
        _any(
            (
                r"\b(open|unpaid|outstanding)\b.*\binvoice",
                r"\binvoices?\b.*\b(open|unpaid|outstanding|not (yet )?paid)\b",
                r"\boffene\w*\b.*rechnung",
                r"rechnung\w*\b.*\b(offen|unbezahlt|ausstehend|nicht bezahlt)",
                r"\bunbezahlt",
            )
        ),
    ),
    (
        COMPARE_TOOL,
        _any(
            (
                r"\bcompar",
                r"\bvergleich",
                r"\bvs\.?(?!\w)",
                r"\bversus\b",
                r"\bagainst\b",
                r"\bgegenüber\b",
                r"\bincreas",
                r"\bdecreas",
                r"\b(higher|lower|more|less) than\b",
                r"\bwhy\b.*\b(higher|lower|more|less|up|down)\b",
                r"\bgestiegen",
                r"\bgesunken",
                r"\b(höher|niedriger)\b",
                r"\b(warum|weshalb|wieso)\b",
                r"\bver(ä|ae)nder",
                r"\byear over year\b",
                r"\bvorjahr",
            )
        ),
    ),
    (
        INCOME_TOOL,
        _any((r"\b(income|revenue|sales)\b.*\b(by|per)\b", r"\b(einnahmen|umsatz|umsätze)\b.*\b(nach|pro|je)\b")),
    ),
    (
        EXPENSES_TOOL,
        _any(
            (
                r"\bcategor",
                # Also inside a compound: Ausgabenkategorie.
                r"kategorie",
                r"\bspen[dt]\b.*\bon\b",
                r"\b(ausgegeben|ausgaben|kosten)\b.*\bfür\b",
                r"\bmaterials?\b",
                r"\bmaterial\w*",
                r"\b(rent|miete|marketing|werbung|software|insurance|versicherung|utilities|nebenkosten)\b",
            )
        ),
    ),
    (
        SUMMARY_TOOL,
        _any(
            (
                r"\bcash ?flow\b",
                r"\b(cash|eingenommen)\b",
                r"\breceived?\b.*\b(money|cash|payments?|income)\b",
                r"\b(money|cash|payments?|income)\b.*\breceived?\b",
                r"\bincome\b",
                r"\beinnahmen\b",
                r"\beinkommen\b",
                r"\bspen[dt]\b",
                r"\bausgaben\b",
                r"\bausgegeben\b",
                r"\bexpenses?\b",
                r"\b(out|in)flows?\b",
                r"\b(geld)?(ab|zu)fl(u|ü)ss",
                r"\baverage\b",
                r"\bdurchschnitt",
                r"\bnet\b",
                r"\bnetto\b",
                r"\bnegativ",
                r"\bbalance\b",
                r"\bkontostand\b",
                r"\bsaldo\b",
                r"\bmonthly\b",
                r"\bmonatlich",
            )
        ),
    ),
    (
        HISTORY_TOOL,
        _any(
            (
                r"\btransactions?\b",
                r"\bbuchung",
                r"\bpayments?\b.*\b(to|from)\b",
                r"\bzahlung\w*\b.*\b(an|von)\b",
                r"\bwhich payments\b",
                r"\bwelche zahlungen\b",
            )
        ),
    ),
)
_DOCUMENTS = _any(
    (
        r"\b(why|warum|weshalb|wieso)\b",
        r"\bcontract",
        # Also inside a compound: Mietvertrag.
        r"vertr(a|ä)g",
        r"\bclause",
        r"\bklausel",
        r"\bdocument",
        r"\bdokument",
        r"\bletter\b",
        r"\bbrief\b",
        r"\bschreiben\b",
        r"\bevidence\b",
        r"\bbeleg",
        r"\baccording to\b",
        r"\blaut\b",
    )
)


def route_question(question: str) -> Route:
    """Which cash flow tools a question needs, and whether it needs the evidence of documents."""
    text = " ".join((question or "").split())
    tools = tuple(name for name, pattern in _RULES if pattern.search(text))
    return Route(tools, bool(_DOCUMENTS.search(text)))


def route_note(route: Route) -> str:
    """The hint for the model; empty when the question needs neither cash flow figures nor documents."""
    if not route.structured:
        return ""
    note = (
        "How this question is routed (worked out by the app from its wording; a hint, not a rule): it "
        f"needs figures of the cash flow, so call {', '.join(route.tools)} before you answer"
    )
    if route.documents:
        note += (
            f", and evidence from documents for the transactions behind them: take it from the excerpts or "
            f"call {SEARCH_TOOL}, and cite document and page"
        )
    return note + ". "


def build_cash_flow_tools(
    pii_masker: PiiMasker,
    today: date,
    database_path: Path = DATABASE_PATH,
) -> list[BaseTool]:
    """The six cash flow tools of the open business workspace."""
    # The workspace the tools are for; every call checks it is still the open one.
    workspace_id = authorize(database_path)

    def masked(build: Callable[[], dict]) -> str:
        if authorize(database_path) != workspace_id:
            raise WorkspaceAccessError(WORKSPACE_CHANGED)
        return pii_masker.mask(json.dumps(build(), ensure_ascii=False, default=str))

    @tool
    def get_cash_flow_summary(period: str = "", currency: str = "") -> str:
        """Give cash received, cash paid, and net cash flow of a period, month by month.

        Use this for "What was my cash income in November?", "What is my
        average monthly cash outflow?", or "Which months had negative net
        cash flow?". Also gives operating income and expenses, monthly
        averages over whole months, the closing balance of all accounts
        together and of each account (bank account, cash box) that has an
        opening balance of its own, and what is missing or not final. All
        figures are computed by the tool.

        Args:
            period: YYYY, YYYY-MM, YYYY-MM-DD, or two of them joined by '..'; empty for this year up to today.
            currency: A currency code such as EUR; empty for the one most used.
        """
        return masked(lambda: cash_flow_summary(today, period, currency, database_path))

    @tool
    def get_income_by_category(period: str = "", category: str = "", currency: str = "") -> str:
        """Give the operating income of a period by category, with the transactions behind each total.

        Args:
            period: YYYY, YYYY-MM, YYYY-MM-DD, or two of them joined by '..'; empty for this year up to today.
            category: Part of a category's name, in English or German; empty for all categories.
            currency: A currency code such as EUR; empty for the one most used.
        """
        return masked(lambda: category_breakdown(INCOME, today, period, category, currency, database_path))

    @tool
    def get_expenses_by_category(period: str = "", category: str = "", currency: str = "") -> str:
        """Give the operating expenses of a period by category, with the transactions behind each total.

        Use this for "How much did I spend on materials in 2026?". With a
        category, every transaction of it in the period is listed.

        Args:
            period: YYYY, YYYY-MM, YYYY-MM-DD, or two of them joined by '..'; empty for this year up to today.
            category: Part of a category's name, in English or German (Material, Miete); empty for all.
            currency: A currency code such as EUR; empty for the one most used.
        """
        return masked(lambda: category_breakdown(EXPENSE, today, period, category, currency, database_path))

    @tool
    def compare_financial_periods(period_a: str = "", period_b: str = "", currency: str = "") -> str:
        """Compare period B with period A: operating income, expenses, net, months, and categories.

        Use this for "Compare January-November 2025 against 2026" (period_a
        2025-01..2025-11, period_b 2026-01..2026-11), "Which expense category
        increased most?", and "Why were my expenses higher in October?"
        (period_a 2026-09, period_b 2026-10). Gives differences and
        percentages (N/A when A is 0), the categories that grew most with
        their transactions, and warnings when the periods are uneven.

        Args:
            period_a: The earlier period, the base; empty together with period_b for this year to date
                against the same days of last year.
            period_b: The period compared with it.
            currency: A currency code such as EUR; empty for the one most used.
        """
        return masked(lambda: compare_periods(today, period_a, period_b, currency, database_path))

    @tool
    def get_open_invoices(direction: str = INCOMING) -> str:
        """List the invoices that are still open, with what is open, what was paid, and when they are due.

        Use this for "Which supplier invoices are still open?". Payments
        recorded on an invoice are given with their transactions.

        Args:
            direction: incoming (supplier invoices), outgoing (customer invoices), or all.
        """
        return masked(lambda: open_invoice_list(today, direction, database_path))

    @tool
    def get_transaction_history(
        period: str = "", transaction_type: str = "", category: str = "", search: str = "", limit: int = 25
    ) -> str:
        """List the transactions of a period that fit, the latest first, with their sums.

        Args:
            period: YYYY, YYYY-MM, YYYY-MM-DD, or two of them joined by '..'; empty for this year up to today.
            transaction_type: Empty, or one of operating_income, operating_expense, owner_contribution,
                private_withdrawal, loan_receipt, loan_repayment, internal_transfer.
            category: Part of a category's name, in English or German; empty for all.
            search: Part of the counterparty or the description; empty for all.
            limit: How many to list, 1 to 50; the rest are counted.
        """
        return masked(lambda: transaction_list(today, period, transaction_type, category, search, limit, database_path))

    return [
        get_cash_flow_summary,
        get_income_by_category,
        get_expenses_by_category,
        compare_financial_periods,
        get_open_invoices,
        get_transaction_history,
    ]
