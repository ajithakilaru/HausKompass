"""What the business assistant's cash flow tools hand to the model: verified figures with their period and source.

The assistant answers questions about the cash flow ("What was my cash
income in November?", "Which expense category increased most?") with the
tools of cash_flow_assistant_tools.py. Each tool calls one function here.
They work the same way:

- Authorized: every call starts with the open workspace
  (authorize), which refuses another account's workspace
  (WorkspaceAccessError) and any database that is not a business
  workspace's (CashFlowError).
- Read only: they read transactions, categories, invoices, and payments
  through the services of the cash flow (cash_flow_queries.py,
  cash_flow_dashboard.py, cash_flow_comparison.py, invoice_payments.py).
  None of them writes a transaction, a category, or a payment. The model
  never writes SQL: it passes a few typed values (a period, a category
  name, a direction), which are checked here and bound as parameters.
- Deterministic: every figure is added up in code with decimal numbers.
  The same data always gives the same result, and each result carries a
  fingerprint of the transactions it counted.
- Honest about gaps: a month before the records start, or ahead, has no
  figure (None), not 0. What is missing or not final is listed in
  incomplete_or_missing, for the answer to repeat.
- Traceable: each result names its period, its currency, and its source
  (the cash flow of this workspace), and gives the transactions behind a
  figure with their counterparty, description, and linked document, so
  that an explanation rests on entries and documents, not on a guess.

Operating figures leave out owner contributions, private withdrawals,
loans, and internal transfers; internal transfers are in no figure at all.
"""

import hashlib
import re
from collections.abc import Iterable, Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from document_assistant.business_chat_tools import is_later_copy
from document_assistant.business_documents import INCOMING, OUTGOING
from document_assistant.business_insights import month_end
from document_assistant.cash_flow import (
    ACCOUNT_LABELS,
    EXPENSE,
    INCOME,
    PAYMENT_METHOD_LABELS,
    RECONCILED,
    SOURCE_LABELS,
    TYPE_LABELS,
    Transaction,
    business_workspace_id,
    clean_currency,
)
from document_assistant.cash_flow_categories import RENAMED, Category, category_history, list_categories
from document_assistant.cash_flow_comparison import EARLIEST_YEAR, Period
from document_assistant.cash_flow_dashboard import (
    IN_PROGRESS,
    MONTH_STATUS_LABELS,
    NOT_RECORDED,
    NOT_YET,
    NOTHING_ENTERED,
    CashFlowDashboard,
    DashboardFilter,
    Gap,
    MonthFlow,
    build_cash_flow_dashboard,
    dashboard_currencies,
    month_list,
)
from document_assistant.cash_flow_queries import (
    Filter,
    Totals,
    account_balances,
    find_transactions,
    totals,
    transfers_without_direction,
)
from document_assistant.document_store import DATABASE_PATH
from document_assistant.invoice_checks import open_amount
from document_assistant.invoice_payments import PAYMENT, balances, list_settlements
from document_assistant.invoice_reading import sync_invoices
from document_assistant.invoices import (
    CREDIT_NOTE,
    KIND_LABELS,
    PAID,
    REMINDER,
    STATUS_LABELS,
    UNKNOWN_STATUS,
    Invoice,
    list_invoices,
)

ZERO = Decimal(0)
CENT = Decimal("0.01")
LATEST_YEAR = 2100
LONGEST_PERIOD_MONTHS = 120
# The most transactions one result lists; the rest are counted, not listed.
MOST_LISTED = 50
# Without a category asked for, the largest transactions of each category, as evidence.
EVIDENCE_PER_CATEGORY = 3
LEDGER = "Cash flow of this business workspace: the transactions entered on the Cash flow page."

PERIOD_FORMAT = (
    "Write a period as YYYY, YYYY-MM, or YYYY-MM-DD, or as two of them joined by '..', "
    "such as 2026-01..2026-11; leave it empty for this year up to today."
)
NO_SUCH_KIND = "kind must be income or expense."

# German and other names a person may use for a default category, besides its English name.
CATEGORY_ALIASES = {
    "services": ("dienstleistung", "leistungen", "honorar"),
    "goods_sold": ("warenverkauf", "verkauf", "produktverkauf"),
    "other_income": ("sonstige einnahmen", "sonstige einnahme"),
    "materials": ("material", "wareneinkauf"),
    "rent": ("miete", "geschäftsmiete", "pacht"),
    "utilities": ("nebenkosten", "strom", "energie", "wasser", "heizung"),
    "marketing": ("werbung", "reklame"),
    "software": ("software", "abonnement", "abo"),
    "insurance": ("versicherung",),
    "travel": ("reise", "fahrt", "fahrtkosten", "transport"),
    "professional_services": ("beratung", "steuerberat", "rechtsanwalt", "fremdleistung"),
    "office": ("büro", "buero", "bürobedarf"),
    "other_expense": ("sonstige ausgaben", "sonstige kosten"),
}

SUMMARY_NOTE = (
    "Computed by the app from the entered transactions. Cash received is operating income, owner "
    "contributions, and loan receipts; cash paid is operating expenses, private withdrawals, and loan "
    "repayments; internal transfers are in neither. Operating figures leave out owner money, loans, and "
    "transfers. A value of null means no records, not 0. Planned entries that were not completed are in "
    "no figure."
)
CATEGORY_NOTE = (
    "Only operating income and operating expenses have categories: no owner money, loan, or transfer is "
    "in these totals. Categories are matched by their ID, so a renamed category keeps its earlier names "
    "in former_names."
)
COMPARISON_NOTE = (
    "Period B is compared with period A: a difference is B less A, its percentage is that difference "
    "over A's amount without its sign, rounded half up to one decimal, and N/A when A's amount is 0 or "
    "missing. Operating figures only: no owner money, loan, or internal transfer. An explanation may "
    "use only the categories and transactions listed here and what documents state about them."
)
OPEN_NOTE = (
    "Open means the payment status in the app is open, partially paid, or disputed: what the user set, "
    "or what the payments recorded on the invoice say. Invoices whose status was never set are listed "
    "apart in status_not_known: they may be paid or not. A credit note's open amount is negative. A "
    "second file of the same invoice is counted once."
)
HISTORY_NOTE = (
    "Deleted transactions are not listed. A transaction that was changed after it was entered keeps "
    "its earlier values in its history on the Cash flow page."
)


def authorize(database_path: Path = DATABASE_PATH) -> str:
    """The ID of the open business workspace: every tool call starts here.

    Raises WorkspaceAccessError for a workspace of another account and
    CashFlowError for a database that is not a business workspace's.
    """
    return business_workspace_id(database_path)


def money(value: Decimal | None) -> str | None:
    return None if value is None else str(value.quantize(CENT, ROUND_HALF_UP))


def percent(value: Decimal | None) -> str:
    return "N/A" if value is None else str(value)


_PART = re.compile(r"(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?")


def _bound(text: str, last: bool) -> date:
    match = _PART.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"'{text.strip()}' is not a period. {PERIOD_FORMAT}")
    year, month, day = (int(part) if part else None for part in match.groups())
    assert year is not None
    if not EARLIEST_YEAR <= year <= LATEST_YEAR:
        raise ValueError(f"Choose a year from {EARLIEST_YEAR} to {LATEST_YEAR}.")
    try:
        if day is not None and month is not None:
            return date(year, month, day)
        if month is not None:
            first = date(year, month, 1)
            return month_end(first) if last else first
    except ValueError:
        raise ValueError(f"'{text.strip()}' is not a day of the calendar. {PERIOD_FORMAT}") from None
    return date(year, 12, 31) if last else date(year, 1, 1)


def parse_period(text: str, today: date) -> tuple[date, date]:
    """(first day, last day) of a period as the model writes it; an empty one is this year up to today."""
    text = (text or "").strip()
    if not text:
        return date(today.year, 1, 1), today
    first, joined, last = text.partition("..")
    start, end = _bound(first, last=False), _bound(last if joined else first, last=True)
    if end < start:
        raise ValueError("The end of the period is before its start.")
    if len(month_list(start, end)) > LONGEST_PERIOD_MONTHS:
        raise ValueError("A period is at most 10 years long.")
    return start, end


def choose_currency(currency: str, start: date, end: date, database_path: Path) -> str:
    """The currency asked for, or the one most used in the period (the opening balance's first)."""
    if (currency or "").strip():
        return clean_currency(currency)
    return dashboard_currencies(start, end, database_path)[0]


def fingerprint(transactions: Iterable[Transaction]) -> str:
    """A short hash of exactly the rows that were counted: the same data gives the same fingerprint."""
    lines = sorted(
        f"{found.transaction_id},{found.transaction_date},{found.transaction_type},{found.amount},"
        f"{found.currency},{found.category}"
        for found in transactions
    )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def source(transactions: Sequence[Transaction], first_record: date | None) -> dict:
    return {
        "ledger": LEDGER,
        "transactions_counted": len(transactions),
        "records_start": first_record.isoformat() if first_record else None,
        "fingerprint": fingerprint(transactions),
    }


def period_info(start: date, end: date, today: date) -> dict:
    return {
        "from": start.isoformat(),
        "to": end.isoformat(),
        "counted_up_to": min(end, today).isoformat(),
        "has_ended": end < today,
    }


def evidence(found: Transaction) -> dict:
    """A transaction as the answer can name it."""
    return {
        "transaction_id": found.transaction_id,
        "date": found.transaction_date.isoformat(),
        "type": TYPE_LABELS[found.transaction_type],
        "amount": money(found.amount),
        "currency": found.currency,
        "category": found.category_label or None,
        "counterparty": found.counterparty or None,
        "description": found.description or None,
        "payment_method": PAYMENT_METHOD_LABELS.get(found.payment_method) or None,
        "document": found.document_name or None,
        "invoice": found.invoice_name or None,
        "reconciled": found.reconciliation_status == RECONCILED,
        "entered": SOURCE_LABELS.get(found.source, found.source),
        "changed_after_entry": found.updated_at != found.created_at,
    }


def largest(transactions: Iterable[Transaction], count: int) -> list[Transaction]:
    """The largest transactions first; equal ones by day and ID, so the order is always the same."""
    return sorted(transactions, key=lambda found: (-found.amount, found.transaction_date, found.transaction_id))[:count]


def gap_text(gap: Gap) -> str:
    return gap.message.format(**dict(gap.values))


def month_notes(months: Sequence[MonthFlow]) -> list[str]:
    """What the months of a period say about missing or unfinished records."""
    named: dict[str, list[str]] = {}
    for flow in months:
        named.setdefault(flow.status, []).append(f"{flow.month:%m.%Y}")
    notes = []
    if NOT_RECORDED in named:
        notes.append(f"No records for {', '.join(named[NOT_RECORDED])}: before the first entry; no figures, not 0.")
    if IN_PROGRESS in named:
        notes.append(f"{', '.join(named[IN_PROGRESS])} has not ended: counted up to today.")
    if NOT_YET in named:
        notes.append(f"{', '.join(named[NOT_YET])} lie(s) ahead: no figures yet.")
    if NOTHING_ENTERED in named:
        notes.append(
            f"Nothing was entered in {', '.join(named[NOTHING_ENTERED])}: counted as 0; entries may be missing."
        )
    return notes


def _month(flow: MonthFlow) -> dict:
    def value(amount: Decimal) -> str | None:
        return money(amount) if flow.has_figures else None

    return {
        "month": f"{flow.month:%Y-%m}",
        "status": MONTH_STATUS_LABELS[flow.status],
        "transactions": flow.count,
        "cash_received": value(flow.received),
        "cash_paid": value(flow.paid),
        "net_cash_flow": value(flow.net),
        "operating_income": value(flow.operating_income),
        "operating_expenses": value(flow.operating_expense),
        "operating_result": value(flow.operating_income - flow.operating_expense),
    }


def _average(months: Sequence[MonthFlow], name: str) -> str | None:
    if not months:
        return None
    total = sum((getattr(flow, name) for flow in months), ZERO)
    return money((total / len(months)).quantize(CENT, ROUND_HALF_UP))


def _dashboard(today: date, period: str, currency: str, database_path: Path) -> CashFlowDashboard:
    start, end = parse_period(period, today)
    wanted = DashboardFilter(start, end, choose_currency(currency, start, end, database_path))
    return build_cash_flow_dashboard(wanted, today, database_path)


def cash_flow_summary(today: date, period: str = "", currency: str = "", database_path: Path = DATABASE_PATH) -> dict:
    """Cash in, cash out, and net of a period, month by month, with monthly averages and negative months."""
    authorize(database_path)
    dashboard = _dashboard(today, period, currency, database_path)
    wanted = dashboard.wanted
    known = any(flow.has_figures for flow in dashboard.months)
    sums = totals(dashboard.transactions).get(wanted.currency, Totals(wanted.currency))

    def figure(amount: Decimal) -> str | None:
        return money(amount) if known else None

    with_figures = [flow for flow in dashboard.months if flow.has_figures]
    complete = dashboard.complete_months
    closing = dashboard.closing_balance
    return {
        "source": source(dashboard.transactions, dashboard.records_start),
        "period": period_info(wanted.date_from, wanted.date_to, today),
        "currency": wanted.currency,
        "has_records": known,
        "cash_received": figure(dashboard.received),
        "cash_paid": figure(dashboard.paid),
        "net_cash_flow": figure(dashboard.net),
        "operating_income": figure(dashboard.operating_income),
        "operating_expenses": figure(dashboard.operating_expense),
        "operating_result": figure(dashboard.operating_income - dashboard.operating_expense),
        "not_operating": {
            "owner_contributions": figure(sums.owner_contributions),
            "private_withdrawals": figure(sums.private_withdrawals),
            "loan_receipts": figure(sums.loan_receipts),
            "loan_repayments": figure(sums.loan_repayments),
            "deposits_paid": figure(sums.deposits_paid),
            "deposits_returned": figure(sums.deposits_returned),
            "internal_transfers_in_no_figure": figure(sums.internal_transfers),
        },
        "monthly_average": {
            "months_counted": [f"{flow.month:%Y-%m}" for flow in complete],
            "cash_received": money(dashboard.average_received),
            "cash_paid": money(dashboard.average_paid),
            "operating_income": _average(complete, "operating_income"),
            "operating_expenses": _average(complete, "operating_expense"),
            "rule": "Only whole months that have ended and lie inside the records are averaged.",
        }
        if complete
        else None,
        "months": [_month(flow) for flow in dashboard.months],
        "months_with_negative_net_cash_flow": [
            {"month": f"{flow.month:%Y-%m}", "net_cash_flow": money(flow.net)} for flow in with_figures if flow.net < 0
        ],
        "months_with_negative_operating_result": [
            {"month": f"{flow.month:%Y-%m}", "operating_result": money(flow.operating_income - flow.operating_expense)}
            for flow in with_figures
            if flow.operating_income < flow.operating_expense
        ],
        "closing_balance": {
            "on": closing.on.isoformat(),
            "amount": money(closing.amount),
            "opening_balance_of": closing.opening.balance_date.isoformat(),
        }
        if closing
        else None,
        "balances_by_account": {
            ACCOUNT_LABELS[account]: {
                "on": balance.on.isoformat(),
                "amount": money(balance.amount),
                "currency": balance.opening.currency,
                "opening_balance_of": balance.opening.balance_date.isoformat(),
            }
            for account, balance in account_balances(min(wanted.date_to, today), database_path).items()
        }
        or None,
        "transfers_without_direction": transfers_without_direction(dashboard.transactions),
        "incomplete_or_missing": [gap_text(gap) for gap in dashboard.gaps] + month_notes(dashboard.months),
        "note": SUMMARY_NOTE,
    }


def former_names(database_path: Path = DATABASE_PATH) -> dict[str, list[str]]:
    """The names each category had before it was renamed, oldest first."""
    found: dict[str, list[str]] = {}
    for change in reversed(category_history(database_path)):
        if change.change == RENAMED and change.old_value not in found.setdefault(change.category_id, []):
            found[change.category_id].append(change.old_value)
    return found


def match_categories(wanted: str, kind: str = "", database_path: Path = DATABASE_PATH) -> list[Category]:
    """The categories a name given by the model stands for: by ID, name, earlier name, or German name."""
    text = " ".join(wanted.casefold().split())
    if not text:
        return []
    earlier = former_names(database_path)
    found = []
    for category in list_categories(kind, include_archived=True, database_path=database_path):
        names = [category.category_id.replace("_", " "), category.name, *earlier.get(category.category_id, [])]
        names = [name.casefold() for name in names]
        aliases = CATEGORY_ALIASES.get(category.category_id, ()) if category.is_default else ()
        if (
            any(text in name or name in text for name in names)
            or any(alias in text or text in alias for alias in aliases)
            or text == category.category_id
        ):
            found.append(category)
    return found


def category_breakdown(
    kind: str,
    today: date,
    period: str = "",
    category: str = "",
    currency: str = "",
    database_path: Path = DATABASE_PATH,
) -> dict:
    """Operating income or expenses of a period by category, with the transactions behind each total."""
    authorize(database_path)
    if kind not in (INCOME, EXPENSE):
        raise ValueError(NO_SUCH_KIND)
    dashboard = _dashboard(today, period, currency, database_path)
    wanted = dashboard.wanted
    rows = {row.category_id: row for row in (*dashboard.income_categories, *dashboard.expense_categories)}
    of_kind = [row for row in rows.values() if row.kind == kind]
    known = any(flow.has_figures for flow in dashboard.months)
    earlier = former_names(database_path)
    matched = match_categories(category, kind, database_path) if category.strip() else None
    chosen = [found.category_id for found in matched] if matched is not None else [row.category_id for row in of_kind]
    names = {found.category_id: found.name for found in list_categories(kind, True, database_path)}
    listed: list[dict] = []
    for category_id in chosen:
        row = rows.get(category_id)
        in_category = [found for found in dashboard.transactions if found.category == category_id]
        shown = (
            sorted(in_category, key=lambda found: (found.transaction_date, found.transaction_id))[:MOST_LISTED]
            if matched is not None
            else largest(in_category, EVIDENCE_PER_CATEGORY)
        )
        listed.append(
            {
                "category_id": category_id,
                "category": row.name if row else names.get(category_id, category_id),
                "former_names": [name for name in earlier.get(category_id, []) if name != (row.name if row else "")],
                "total": money(row.total if row else ZERO) if known else None,
                "transactions": len(in_category),
                "share_of_all_percent": str(row.share) if row else "0.0",
                "evidence": [evidence(found) for found in shown],
                "evidence_is": "every transaction" if matched is not None else "the largest transactions",
            }
        )
    listed.sort(key=lambda entry: (-Decimal(entry["total"] or 0), entry["category"].casefold()))
    result: dict = {
        "source": source(dashboard.transactions, dashboard.records_start),
        "period": period_info(wanted.date_from, wanted.date_to, today),
        "currency": wanted.currency,
        "kind": "operating income" if kind == INCOME else "operating expenses",
        "total_of_all_categories": money(sum((row.total for row in of_kind), ZERO)) if known else None,
        "categories": listed,
        "incomplete_or_missing": [gap_text(gap) for gap in dashboard.gaps] + month_notes(dashboard.months),
        "note": CATEGORY_NOTE,
    }
    if matched is not None:
        result["category_asked_for"] = category
        result["total_of_matched_categories"] = (
            money(sum((rows[found].total for found in chosen if found in rows), ZERO)) if known else None
        )
        if not matched:
            result["no_category_matched"] = (
                "No category of this workspace is named like that. Ask which one is meant; these exist: "
                + ", ".join(sorted(names.values(), key=str.casefold))
            )
    return result


def side(period: Period, today: date) -> dict:
    """One period of a comparison: its days, its months, and how many of its entries changed."""
    return {
        **period_info(period.start, period.end, today),
        "days": (period.end - period.start).days + 1,
        "transactions_counted": len(period.transactions),
        "months": [_month(flow) for flow in period.months],
        "changed_after_entry": period.changed,
        "deleted": period.deleted,
    }


def open_invoice_list(today: date, direction: str = INCOMING, database_path: Path = DATABASE_PATH) -> dict:
    """The invoices that are still open, with what was paid on them and the transactions that paid it."""
    authorize(database_path)
    if direction not in (INCOMING, OUTGOING, "all"):
        raise ValueError("direction must be incoming (supplier invoices), outgoing (customer invoices), or all.")
    sync_invoices(database_path)
    invoices = list_invoices(database_path)
    paid = balances(invoices, database_path)
    still_open: list[dict] = []
    not_known: list[dict] = []
    open_sums: dict[str, Decimal] = {}
    unknown_sums: dict[str, Decimal] = {}
    copies = []
    for invoice in invoices:
        if invoice.kind == REMINDER or direction not in ("all", invoice.direction) or invoice.payment_status == PAID:
            continue
        if is_later_copy(invoice, invoices):
            copies.append(invoice.filename)
            continue
        entry = _invoice(invoice, today, database_path)
        balance = paid.get(invoice.document_id)
        entry["payments_recorded"] = money(balance.paid) if balance else None
        entry["credit_notes_set_off"] = money(balance.credited) if balance else None
        if invoice.payment_status == UNKNOWN_STATUS:
            not_known.append(entry)
            if invoice.total is not None:
                signed = -abs(invoice.total) if invoice.kind == CREDIT_NOTE else invoice.total
                unknown_sums[invoice.currency] = unknown_sums.get(invoice.currency, ZERO) + signed
            continue
        amount = open_amount(invoice)
        entry["open_amount"] = money(amount)
        still_open.append(entry)
        if amount is not None:
            open_sums[invoice.currency] = open_sums.get(invoice.currency, ZERO) + amount
    order = lambda entry: (entry["due_date"] or "9999", entry["document"])  # noqa: E731
    return {
        "source": "Invoices of this business workspace with the payments recorded on them.",
        "today": today.isoformat(),
        "direction": direction,
        "open_count": len(still_open),
        "open_total_by_currency": {currency: money(total) for currency, total in sorted(open_sums.items())},
        "overdue_count": sum(1 for entry in still_open if entry["overdue"]),
        "open": sorted(still_open, key=order),
        "status_not_known_count": len(not_known),
        "status_not_known_total_by_currency": {
            currency: money(total) for currency, total in sorted(unknown_sums.items())
        },
        "status_not_known": sorted(not_known, key=order),
        "left_out_possible_duplicates": copies,
        "note": OPEN_NOTE,
    }


def _passage(invoice: Invoice, name: str) -> dict | None:
    found = invoice.sources.get(name)
    return {"page": found.page, "passage": found.quote} if found else None


def _invoice(invoice: Invoice, today: date, database_path: Path) -> dict:
    due = invoice.day("due_date")
    settled = [
        {"transaction_id": found.transaction_id, "amount": money(found.amount), "on": found.settled_on.isoformat()}
        for found in list_settlements(invoice.document_id, include_reversed=False, database_path=database_path)
        if found.kind == PAYMENT and found.invoice_id == invoice.document_id
    ]
    return {
        "document": invoice.filename,
        "kind": KIND_LABELS[invoice.kind],
        "direction": invoice.direction,
        "number": invoice.value("number") or None,
        "party": invoice.value("supplier" if invoice.direction == INCOMING else "customer") or None,
        "invoice_date": invoice.value("invoice_date") or None,
        "due_date": due.isoformat() if due else None,
        "due_date_source": _passage(invoice, "due_date"),
        "days_until_due": (due - today).days if due else None,
        "overdue": bool(due and due < today),
        "total": money(invoice.total),
        "amount_source": _passage(invoice, "amount_due") or _passage(invoice, "gross"),
        "currency": invoice.currency,
        "payment_status": STATUS_LABELS[invoice.payment_status],
        "payment_transactions": settled,
    }


def transaction_list(
    today: date,
    period: str = "",
    transaction_type: str = "",
    category: str = "",
    search: str = "",
    limit: int = 25,
    database_path: Path = DATABASE_PATH,
) -> dict:
    """The transactions of a period that fit, the latest first, with their sums by type."""
    authorize(database_path)
    start, end = parse_period(period, today)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MOST_LISTED:
        raise ValueError(f"limit must be a whole number from 1 to {MOST_LISTED}.")
    types: tuple[str, ...] = ()
    if transaction_type.strip():
        wanted = transaction_type.strip().casefold()
        types = tuple(key for key, label in TYPE_LABELS.items() if wanted in (key, label.casefold()))
        if not types:
            raise ValueError(f"transaction_type must be empty or one of: {', '.join(TYPE_LABELS)}.")
    matched = match_categories(category, database_path=database_path) if category.strip() else []
    result: dict = {"period": period_info(start, end, today)}
    if category.strip() and not matched:
        names = sorted((found.name for found in list_categories("", True, database_path)), key=str.casefold)
        return result | {
            "count": 0,
            "no_category_matched": "No category is named like that. These exist: " + ", ".join(names),
        }
    found = find_transactions(
        Filter(
            date_from=start,
            date_to=end,
            types=types,
            categories=tuple(found.category_id for found in matched),
            text=search.strip()[:100],
        ),
        database_path,
    )
    listed = found[:limit]
    return result | {
        "source": source(found, None),
        "filter": {
            "transaction_type": [TYPE_LABELS[key] for key in types],
            "categories": [found.name for found in matched],
            "search": search.strip()[:100],
        },
        "count": len(found),
        "listed": len(listed),
        "not_listed": len(found) - len(listed),
        "sums_by_currency": {
            currency: {
                "operating_income": money(sums.operating_income),
                "operating_expenses": money(sums.operating_expense),
                "owner_contributions": money(sums.owner_contributions),
                "private_withdrawals": money(sums.private_withdrawals),
                "loan_receipts": money(sums.loan_receipts),
                "loan_repayments": money(sums.loan_repayments),
                "deposits_paid": money(sums.deposits_paid),
                "deposits_returned": money(sums.deposits_returned),
                "internal_transfers": money(sums.internal_transfers),
            }
            for currency, sums in totals(found).items()
        },
        "transactions": [evidence(transaction) for transaction in listed],
        "note": HISTORY_NOTE,
    }
