"""The figures of the business dashboard, computed in code from the workspace's own data.

Nothing here asks a model, and nothing is more than the documents give:

- Invoice totals are sums of what invoices state, by invoice date. They
  are not payments: what was received or paid is only what the person
  marked as paid in the app, shown apart.
- Costs are given by VAT treatment (standard, small business, reverse
  charge, exempt, not stated), with net, VAT, and gross apart, as the
  invoices state them. Nothing is recalculated to another treatment.
- Confirmed and estimated values are kept apart. Confirmed: a status the
  person set, a cost a contract states. Estimated: totals of invoices
  nobody has given a status, and a year's cost projected from a monthly
  one.
- A second file of the same invoice is counted once, a credit note is
  subtracted, a reminder is not counted, and an invoice without a date
  is left out of everything dated and counted as such.

This is an overview of uploaded documents. It is not bookkeeping, not a
tax return, and not a cash-flow statement: it knows no payment the
person did not confirm and no invoice that was not uploaded.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from document_assistant.business_classifier import is_own
from document_assistant.business_documents import (
    INCOMING,
    NEEDS_REVIEW,
    OUTGOING,
    BusinessDocument,
    list_business_documents,
)
from document_assistant.business_event_detection import sync_business_events
from document_assistant.business_events import (
    CANCELLATION,
    INSURANCE_RENEWAL,
    LEASE_DATE,
    TERM_END,
    TO_DO,
    BusinessEvent,
    list_events,
)
from document_assistant.business_profile import BusinessProfile, load_profile
from document_assistant.contract_reading import sync_contracts
from document_assistant.contracts import COST, PARTY, Contract, Stated, list_contracts, own_parts
from document_assistant.document_store import DATABASE_PATH
from document_assistant.invoice_checks import duplicates_of, open_amount
from document_assistant.invoice_reading import sync_invoices
from document_assistant.invoices import (
    CREDIT_NOTE,
    DISPUTED,
    OPEN,
    PAID,
    PARTLY_PAID,
    REMINDER,
    UNKNOWN_STATUS,
    Invoice,
    list_invoices,
)

ZERO = Decimal(0)
# Deadlines this many days ahead are "upcoming".
UPCOMING_DAYS = 30
RECENT_DOCUMENTS = 8
RENEWAL_TYPES = (INSURANCE_RENEWAL, CANCELLATION, TERM_END, LEASE_DATE)
# How many times a year a cost of a period falls due.
_PER_YEAR = {"monthly": 12, "quarterly": 4, "half_yearly": 2, "yearly": 1}
# The roles of a contract in which the business is paid, not paying.
_PAID_ROLES = {"contractor", "provider", "landlord", "insurer"}

THIS_MONTH = "this_month"
LAST_MONTH = "last_month"
THIS_YEAR = "this_year"
LAST_YEAR = "last_year"
ALL_TIME = "all"
CUSTOM = "custom"
# In English; translated where they are shown.
RANGE_LABELS = {
    ALL_TIME: "All time",
    THIS_MONTH: "This month",
    LAST_MONTH: "Last month",
    THIS_YEAR: "This year",
    LAST_YEAR: "Last year",
    CUSTOM: "Custom range",
}


def month_start(day: date, back: int = 0) -> date:
    """The first day of the month `back` months before the month of a day."""
    months = day.year * 12 + day.month - 1 - back
    return date(months // 12, months % 12 + 1, 1)


def month_end(day: date) -> date:
    return month_start(day, -1) - timedelta(days=1)


def range_of(preset: str, today: date) -> tuple[date | None, date | None]:
    """(first day, last day) of a preset; (None, None) for all time."""
    if preset == THIS_MONTH:
        return month_start(today), month_end(today)
    if preset == LAST_MONTH:
        first = month_start(today, 1)
        return first, month_end(first)
    if preset == THIS_YEAR:
        return date(today.year, 1, 1), date(today.year, 12, 31)
    if preset == LAST_YEAR:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    return None, None


def in_range(day: date | None, start: date | None, end: date | None) -> bool:
    if start is None and end is None:
        return True
    return day is not None and (start is None or day >= start) and (end is None or day <= end)


def signed(invoice: Invoice, name: str) -> Decimal | None:
    """An amount of an invoice as it counts in a sum: a credit note takes away."""
    amount = invoice.amount(name)
    if amount is None:
        return None
    return -abs(amount) if invoice.kind == CREDIT_NOTE else amount


def is_later_copy(invoice: Invoice, invoices: Sequence[Invoice]) -> bool:
    """Whether another file of the same invoice was added before this one: that one is counted."""
    return any(
        (other.added_at, other.filename) < (invoice.added_at, invoice.filename)
        for other in duplicates_of(invoice, invoices)
    )


def counted_invoices(invoices: Sequence[Invoice]) -> list[Invoice]:
    """The invoices and credit notes that enter a sum: no reminders, and each invoice once."""
    return [invoice for invoice in invoices if invoice.kind != REMINDER and not is_later_copy(invoice, invoices)]


@dataclass(frozen=True)
class DirectionFigures:
    """The invoices of one direction in a period."""

    count: int = 0
    net: Decimal = ZERO
    vat: Decimal = ZERO
    gross: Decimal = ZERO
    # Confirmed: what the person marked as paid, and what they marked as open.
    marked_paid: Decimal = ZERO
    confirmed_open: Decimal = ZERO
    # Estimated: totals of invoices nobody has given a status.
    without_status: Decimal = ZERO
    without_status_count: int = 0


@dataclass(frozen=True)
class VatRow:
    treatment: str
    count: int
    net: Decimal
    vat: Decimal
    gross: Decimal


@dataclass(frozen=True)
class Comparison:
    """A total in a period and in the one before it."""

    current: Decimal
    previous: Decimal

    @property
    def change(self) -> Decimal:
        return self.current - self.previous


@dataclass(frozen=True)
class RecurringCost:
    held: Stated
    contract: Contract
    # Projected to a year from the period the contract states; None when no period is stated.
    per_year: Decimal | None
    # The business is the one who is paid: not an expense.
    income: bool = False


@dataclass(frozen=True)
class Dashboard:
    start: date | None
    end: date | None
    documents: list[BusinessDocument]
    invoices: list[Invoice]
    # Invoices of the categories chosen that state no invoice date.
    undated: list[Invoice]
    incoming: DirectionFigures
    outgoing: DirectionFigures
    vat_rows: list[VatRow]
    # (month as YYYY-MM, incoming gross, outgoing gross), the oldest first.
    months: list[tuple[str, Decimal, Decimal]]
    month_incoming: Comparison
    month_outgoing: Comparison
    year_incoming: Comparison
    year_outgoing: Comparison
    upcoming: list[BusinessEvent]
    renewals: list[BusinessEvent]
    needs_review: list[BusinessDocument]
    recurring: list[RecurringCost]
    recent: list[BusinessDocument]
    all_documents: int = 0
    # The workspace has invoices at all, whatever the period.
    has_invoices: bool = False
    categories: tuple[str, ...] = field(default=())


def direction_figures(invoices: Sequence[Invoice], direction: str) -> DirectionFigures:
    """Counts and sums of the invoices of one direction; invoices must be counted_invoices()."""
    chosen = [invoice for invoice in invoices if invoice.direction == direction]
    marked_paid = confirmed_open = without_status = ZERO
    unknown = 0
    for invoice in chosen:
        total = signed(invoice, "gross") or ZERO
        if invoice.payment_status == PAID:
            marked_paid += total
        elif invoice.payment_status in (OPEN, PARTLY_PAID, DISPUTED):
            still_open = open_amount(invoice) or ZERO
            confirmed_open += still_open
            # The part of a partially paid invoice that the person said is paid.
            marked_paid += total - still_open if invoice.payment_status == PARTLY_PAID else ZERO
        elif invoice.payment_status == UNKNOWN_STATUS:
            without_status += total
            unknown += 1
    return DirectionFigures(
        count=len(chosen),
        net=sum((signed(invoice, "net") or ZERO for invoice in chosen), ZERO),
        vat=sum((signed(invoice, "vat_amount") or ZERO for invoice in chosen), ZERO),
        gross=sum((signed(invoice, "gross") or ZERO for invoice in chosen), ZERO),
        marked_paid=marked_paid,
        confirmed_open=confirmed_open,
        without_status=without_status,
        without_status_count=unknown,
    )


def vat_rows(invoices: Sequence[Invoice], direction: str = INCOMING) -> list[VatRow]:
    """Net, VAT, and gross by the VAT treatment the invoices state; nothing is converted."""
    grouped: dict[str, list[Invoice]] = {}
    for invoice in invoices:
        if invoice.direction == direction:
            grouped.setdefault(invoice.vat_treatment, []).append(invoice)
    return [
        VatRow(
            treatment,
            len(members),
            sum((signed(invoice, "net") or ZERO for invoice in members), ZERO),
            sum((signed(invoice, "vat_amount") or ZERO for invoice in members), ZERO),
            sum((signed(invoice, "gross") or ZERO for invoice in members), ZERO),
        )
        for treatment, members in sorted(grouped.items())
    ]


def _gross(invoices: Sequence[Invoice], direction: str, start: date, end: date) -> Decimal:
    return sum(
        (
            signed(invoice, "gross") or ZERO
            for invoice in invoices
            if invoice.direction == direction and in_range(invoice.day("invoice_date"), start, end)
        ),
        ZERO,
    )


def monthly_totals(invoices: Sequence[Invoice], months: int, today: date) -> list[tuple[str, Decimal, Decimal]]:
    """Invoiced gross per month for the last months up to this one, incoming and outgoing."""
    rows = []
    for back in range(months - 1, -1, -1):
        first = month_start(today, back)
        last = month_end(first)
        rows.append(
            (f"{first:%Y-%m}", _gross(invoices, INCOMING, first, last), _gross(invoices, OUTGOING, first, last))
        )
    return rows


def compare_months(invoices: Sequence[Invoice], direction: str, today: date) -> Comparison:
    this, before = month_start(today), month_start(today, 1)
    return Comparison(
        _gross(invoices, direction, this, month_end(this)), _gross(invoices, direction, before, month_end(before))
    )


def compare_years(invoices: Sequence[Invoice], direction: str, today: date) -> Comparison:
    """This year up to today against the same days of last year."""
    try:
        same_day = today.replace(year=today.year - 1)
    except ValueError:
        same_day = date(today.year - 1, 2, 28)
    return Comparison(
        _gross(invoices, direction, date(today.year, 1, 1), today),
        _gross(invoices, direction, date(today.year - 1, 1, 1), same_day),
    )


def recurring_costs(contracts: Sequence[Contract], profile: BusinessProfile | None) -> list[RecurringCost]:
    """What contracts state as paid again and again, with a year's amount where a period is stated."""
    found = []
    for contract in contracts:
        own_roles = {
            held.fact.name
            for held in contract.of(PARTY)
            if any(is_own(part, profile) for part in own_parts(held.fact.value))
        }
        income = bool(own_roles & _PAID_ROLES)
        for held in contract.of(COST):
            times = _PER_YEAR.get(held.fact.period)
            if held.fact.period == "once":
                continue
            found.append(RecurringCost(held, contract, Decimal(held.fact.value) * times if times else None, income))
    return found


def build_dashboard(
    today: date,
    start: date | None = None,
    end: date | None = None,
    categories: Sequence[str] = (),
    database_path: Path = DATABASE_PATH,
) -> Dashboard:
    """Everything the dashboard shows for a period and the categories chosen (none: all).

    The period selects invoices by their invoice date and other documents
    by the day they were added. Deadlines, renewals, recurring costs, and
    the comparisons do not depend on it: they are about now.
    """
    profile = load_profile(database_path)
    sync_invoices(database_path)
    sync_business_events(profile.owner_name if profile else "", today, database_path)
    sync_contracts(database_path)
    every_document = list_business_documents(database_path)
    chosen = [document for document in every_document if not categories or document.category in categories]
    every_invoice = list_invoices(database_path)
    of_category = [invoice for invoice in every_invoice if not categories or invoice.category in categories]
    counted = counted_invoices(of_category)
    dated = [invoice for invoice in counted if in_range(invoice.day("invoice_date"), start, end)]
    invoice_ids = {invoice.document_id for invoice in every_invoice}
    shown_ids = {invoice.document_id for invoice in of_category if in_range(invoice.day("invoice_date"), start, end)}
    documents = [
        document
        for document in chosen
        if (document.document_id in shown_ids)
        or (
            document.document_id not in invoice_ids and in_range(date.fromisoformat(document.added_at[:10]), start, end)
        )
    ]
    events = [event for event in list_events(database_path) if event.status_on(today) == TO_DO]
    dated_events = sorted((event for event in events if event.due_date), key=lambda event: event.due_date or today)
    return Dashboard(
        start=start,
        end=end,
        documents=documents,
        invoices=[invoice for invoice in of_category if invoice.document_id in shown_ids],
        undated=[invoice for invoice in counted if invoice.day("invoice_date") is None],
        incoming=direction_figures(dated, INCOMING),
        outgoing=direction_figures(dated, OUTGOING),
        vat_rows=vat_rows(dated),
        months=monthly_totals(counted, 12, today),
        month_incoming=compare_months(counted, INCOMING, today),
        month_outgoing=compare_months(counted, OUTGOING, today),
        year_incoming=compare_years(counted, INCOMING, today),
        year_outgoing=compare_years(counted, OUTGOING, today),
        upcoming=[event for event in dated_events if event.due_date and (event.due_date - today).days <= UPCOMING_DAYS],
        renewals=[
            event
            for event in dated_events
            if event.event_type in RENEWAL_TYPES and event.due_date and event.due_date >= today
        ],
        needs_review=[document for document in every_document if document.review_status == NEEDS_REVIEW],
        recurring=recurring_costs(list_contracts(database_path), profile),
        recent=sorted(every_document, key=lambda document: document.added_at, reverse=True)[:RECENT_DOCUMENTS],
        all_documents=len(every_document),
        has_invoices=bool(every_invoice),
        categories=tuple(categories),
    )
