"""The figures of the cash flow dashboard: what came in and went out in a period, by month and by category.

Every figure is counted here, in code, with decimal numbers from the
transactions of the open workspace (cash_flow_queries.py). Nothing here asks
the AI model anything and nothing here writes a transaction; a chart only
draws what was counted here.

Money in and money out:

- Cash received is every transaction that brought money into the business:
  operating income, owner contributions, and loan receipts. Cash paid is
  every one that took money out: operating expenses, private withdrawals,
  and loan repayments. Net cash flow is the one less the other.
- Internal transfers move money between the business's own accounts. They
  are in neither.
- Amounts in different currencies are never added to each other: a
  dashboard is of one currency.

Incomplete is not zero. A month before anything was entered is "not
recorded", not 0; a month that has not ended is "in progress"; a month after
today is "not yet". Only a month inside the records with nothing in it is
counted as 0, and only whole months that have ended make the monthly
averages.
"""

from collections import Counter
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from document_assistant.business_insights import CUSTOM, LAST_YEAR, THIS_MONTH, THIS_YEAR, month_end, month_start
from document_assistant.cash_flow import (
    DEFAULT_CURRENCY,
    EXPENSE,
    INCOME,
    INTERNAL_TRANSFER,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    RECONCILED,
    SIGNS,
    CashFlowError,
    Transaction,
)
from document_assistant.cash_flow_categories import CategorySum, category_summary
from document_assistant.cash_flow_opening import opening_balance
from document_assistant.cash_flow_queries import Balance, Filter, balance_on, find_transactions, sort_transactions
from document_assistant.cash_flow_recurring import (
    PlannedEntry,
    PlannedTotals,
    generate_planned,
    list_planned,
    planned_totals,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

ZERO = Decimal(0)
CENT = Decimal("0.01")

LAST_3_MONTHS = "last_3_months"
# In English; translated where they are shown. The order is the order offered.
PERIOD_LABELS = {
    THIS_MONTH: "This month",
    LAST_3_MONTHS: "Last 3 months",
    THIS_YEAR: "This year",
    LAST_YEAR: "Last year",
    CUSTOM: "Custom range",
}
UPCOMING_DAYS = 30
# A custom range longer than this is refused: a chart of more months cannot be read.
LONGEST_RANGE_MONTHS = 120

BAD_RANGE = "Choose a start and an end date; the end must not be before the start."
RANGE_TOO_LONG = "Choose a range of at most 10 years."
BAD_PERIOD = "Choose a period."
DASHBOARD_PROBLEMS = (BAD_RANGE, RANGE_TOO_LONG, BAD_PERIOD)

# What a month of the dashboard is.
NOT_RECORDED = "not_recorded"
NOTHING_ENTERED = "nothing_entered"
ENTERED = "entered"
IN_PROGRESS = "in_progress"
NOT_YET = "not_yet"
MONTH_STATUS_LABELS = {
    NOT_RECORDED: "Not recorded: before your first entry",
    NOTHING_ENTERED: "Nothing entered: counted as 0",
    ENTERED: "Entered",
    IN_PROGRESS: "In progress: the month has not ended",
    NOT_YET: "Not yet: the month lies ahead",
}
# The months whose figures are known; the others have none, not 0.
KNOWN = (NOTHING_ENTERED, ENTERED, IN_PROGRESS)

# Why the figures may be incomplete. In English with placeholders; translated where they are shown.
BEFORE_RECORDS = "Nothing was entered before {date}. The time before it is not counted as 0."
NOT_OVER = "The period is not over: the figures go up to today, {date}."
FILTERED = "Only the transactions of the chosen categories or payment methods are counted."
NO_METHOD = "{count} transaction(s) have no payment method and are not counted with this filter."
UNRECONCILED = "{count} transaction(s) of this period are not yet reconciled with the account."
OTHER_CURRENCIES = "Transactions in {currencies} are not in these figures. Choose the currency to see them."
NO_OPENING = "Set an opening balance to see the closing balance."
OPENING_LATER = "The opening balance is of {date}, after the end of this period."
OPENING_OTHER_CURRENCY = "The opening balance is in {currency}."
BALANCE_FILTERED = "No closing balance while a filter leaves out transactions."
GAP_MESSAGES = (
    BEFORE_RECORDS,
    NOT_OVER,
    FILTERED,
    NO_METHOD,
    UNRECONCILED,
    OTHER_CURRENCIES,
    NO_OPENING,
    OPENING_LATER,
    OPENING_OTHER_CURRENCY,
    BALANCE_FILTERED,
)


@dataclass(frozen=True)
class Gap:
    """A reason the figures are not the whole picture: a message of GAP_MESSAGES and its values."""

    message: str
    values: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class DashboardFilter:
    """What the dashboard counts: one period, one currency, and optionally some categories or payment methods."""

    date_from: date
    date_to: date
    currency: str = DEFAULT_CURRENCY
    categories: tuple[str, ...] = ()
    # "" is a transaction without a payment method.
    payment_methods: tuple[str, ...] = ()

    @property
    def narrowed(self) -> bool:
        return bool(self.categories or self.payment_methods)


@dataclass(frozen=True)
class MonthFlow:
    """What came in and went out in one month."""

    month: date
    status: str
    count: int = 0
    received: Decimal = ZERO
    paid: Decimal = ZERO
    operating_income: Decimal = ZERO
    operating_expense: Decimal = ZERO
    # The net cash flow from the first known month of the period up to the end of this one; None if not known.
    cumulative: Decimal | None = None

    @property
    def has_figures(self) -> bool:
        """A month whose figures are known, or one ahead that already holds entries; the others have none."""
        return self.status in KNOWN or self.count > 0

    @property
    def complete(self) -> bool:
        """A month that has ended and lies inside the records: its figures, also a 0, are final."""
        return self.status in (NOTHING_ENTERED, ENTERED)

    @property
    def net(self) -> Decimal:
        return self.received - self.paid


@dataclass(frozen=True)
class CashFlowDashboard:
    wanted: DashboardFilter
    today: date
    # The first day anything was recorded: the first transaction or the opening balance, whichever is earlier.
    records_start: date | None
    transactions: tuple[Transaction, ...]
    months: tuple[MonthFlow, ...]
    income_categories: tuple[CategorySum, ...]
    expense_categories: tuple[CategorySum, ...]
    # The balance at the end of the period (or today, if it is not over); None with the reason in gaps.
    closing_balance: Balance | None
    gaps: tuple[Gap, ...]
    # Other currencies with transactions in the period.
    currencies: tuple[str, ...]

    @property
    def has_data(self) -> bool:
        """False is the no-data state: nothing in this period. Then no figure is 0; there is none."""
        return bool(self.transactions)

    def _sum(self, wanted: int) -> Decimal:
        return sum((found.amount for found in self.transactions if SIGNS[found.transaction_type] == wanted), ZERO)

    @property
    def received(self) -> Decimal:
        return self._sum(1)

    @property
    def paid(self) -> Decimal:
        return self._sum(-1)

    @property
    def net(self) -> Decimal:
        return self.received - self.paid

    @property
    def operating_income(self) -> Decimal:
        return sum((found.amount for found in self.of_type(OPERATING_INCOME)), ZERO)

    @property
    def operating_expense(self) -> Decimal:
        return sum((found.amount for found in self.of_type(OPERATING_EXPENSE)), ZERO)

    @property
    def transfers(self) -> Decimal:
        return sum((found.amount for found in self.of_type(INTERNAL_TRANSFER)), ZERO)

    def of_type(self, transaction_type: str) -> list[Transaction]:
        return [found for found in self.transactions if found.transaction_type == transaction_type]

    @property
    def complete_months(self) -> tuple[MonthFlow, ...]:
        return tuple(month for month in self.months if month.complete)

    def _average(self, name: str) -> Decimal | None:
        months = self.complete_months
        if not months:
            return None
        total = sum((getattr(month, name) for month in months), ZERO)
        return (total / len(months)).quantize(CENT, ROUND_HALF_UP)

    @property
    def average_received(self) -> Decimal | None:
        """Cash received per whole month that has ended; None if the period has none."""
        return self._average("received")

    @property
    def average_paid(self) -> Decimal | None:
        return self._average("paid")


def period_range(preset: str, today: date, start: object = None, end: object = None) -> tuple[date, date]:
    """(first day, last day) of a period. A custom range takes start and end as they were chosen."""
    if preset == THIS_MONTH:
        return month_start(today), month_end(today)
    if preset == LAST_3_MONTHS:
        # This month and the two before it.
        return month_start(today, 2), month_end(today)
    if preset == THIS_YEAR:
        return date(today.year, 1, 1), date(today.year, 12, 31)
    if preset == LAST_YEAR:
        return date(today.year - 1, 1, 1), date(today.year - 1, 12, 31)
    if preset != CUSTOM:
        raise CashFlowError({"period": BAD_PERIOD})
    if not isinstance(start, date) or not isinstance(end, date) or end < start:
        raise CashFlowError({"period": BAD_RANGE})
    if len(month_list(start, end)) > LONGEST_RANGE_MONTHS:
        raise CashFlowError({"period": RANGE_TOO_LONG})
    return start, end


def month_list(date_from: date, date_to: date) -> list[date]:
    """The first day of every month from the one of date_from to the one of date_to."""
    months = []
    month = month_start(date_from)
    while month <= date_to:
        months.append(month)
        month = month_start(month, -1)
    return months


def records_start(database_path: Path = DATABASE_PATH) -> date | None:
    """The first day the open workspace has records of: its first transaction or its opening balance."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        (first,) = connection.execute(
            "SELECT MIN(transaction_date) FROM cash_flow_transactions WHERE deleted_at IS NULL"
        ).fetchone()
    days = [date.fromisoformat(first)] if first else []
    opening = opening_balance(database_path)
    if opening is not None:
        days.append(opening.balance_date)
    return min(days) if days else None


def _status(month: date, today: date, start: date | None, count: int) -> str:
    end = month_end(month)
    if month > today:
        return NOT_YET
    if start is None or end < start:
        return NOT_RECORDED
    if month <= today <= end:
        return IN_PROGRESS
    return ENTERED if count else NOTHING_ENTERED


def monthly_flows(
    transactions: Sequence[Transaction], date_from: date, date_to: date, today: date, start: date | None
) -> tuple[MonthFlow, ...]:
    """Every month of the period with what came in and went out, and the running net of the known months."""
    by_month: dict[date, list[Transaction]] = {}
    for entry in transactions:
        by_month.setdefault(month_start(entry.transaction_date), []).append(entry)
    flows = []
    running: Decimal | None = None
    for month in month_list(date_from, date_to):
        found = by_month.get(month, [])
        status = _status(month, today, start, len(found))
        sums = dict.fromkeys(("received", "paid", "operating_income", "operating_expense"), ZERO)
        for transaction in found:
            sign = SIGNS[transaction.transaction_type]
            if sign:
                sums["received" if sign > 0 else "paid"] += transaction.amount
            if transaction.transaction_type == OPERATING_INCOME:
                sums["operating_income"] += transaction.amount
            elif transaction.transaction_type == OPERATING_EXPENSE:
                sums["operating_expense"] += transaction.amount
        # A month ahead may hold transactions entered for a later day: they are counted, the month stays "not yet".
        has_figures = status in KNOWN or bool(found)
        if has_figures:
            running = (running or ZERO) + sums["received"] - sums["paid"]
        flows.append(MonthFlow(month, status, len(found), cumulative=running if has_figures else None, **sums))
    return tuple(flows)


def _closing(wanted: DashboardFilter, today: date, database_path: Path) -> tuple[Balance | None, Gap | None]:
    if wanted.narrowed:
        return None, Gap(BALANCE_FILTERED)
    opening = opening_balance(database_path)
    if opening is None:
        return None, Gap(NO_OPENING)
    if opening.currency != wanted.currency:
        return None, Gap(OPENING_OTHER_CURRENCY, (("currency", opening.currency),))
    on = min(wanted.date_to, today)
    if opening.balance_date > on:
        return None, Gap(OPENING_LATER, (("date", f"{opening.balance_date:%d.%m.%Y}"),))
    return balance_on(on, database_path), None


def build_cash_flow_dashboard(
    wanted: DashboardFilter, today: date, database_path: Path = DATABASE_PATH
) -> CashFlowDashboard:
    """The dashboard of the open workspace for a period and a currency. Only read; nothing is written."""
    period = Filter(date_from=wanted.date_from, date_to=wanted.date_to)
    in_period = find_transactions(period, database_path)
    currencies = tuple(sorted({found.currency for found in in_period} - {wanted.currency}))
    of_currency = [found for found in in_period if found.currency == wanted.currency]
    counted = [
        found
        for found in of_currency
        if (not wanted.categories or found.category in wanted.categories)
        and (not wanted.payment_methods or found.payment_method in wanted.payment_methods)
    ]
    start = records_start(database_path)
    gaps: list[Gap] = []
    if start is not None and start > wanted.date_from:
        gaps.append(Gap(BEFORE_RECORDS, (("date", f"{start:%d.%m.%Y}"),)))
    if wanted.date_to > today:
        gaps.append(Gap(NOT_OVER, (("date", f"{today:%d.%m.%Y}"),)))
    if wanted.narrowed:
        gaps.append(Gap(FILTERED))
    without_method = sum(1 for found in of_currency if not found.payment_method)
    if wanted.payment_methods and "" not in wanted.payment_methods and without_method:
        gaps.append(Gap(NO_METHOD, (("count", str(without_method)),)))
    unreconciled = sum(1 for found in counted if found.reconciliation_status != RECONCILED)
    if unreconciled:
        gaps.append(Gap(UNRECONCILED, (("count", str(unreconciled)),)))
    if currencies:
        gaps.append(Gap(OTHER_CURRENCIES, (("currencies", ", ".join(currencies)),)))
    closing, why_not = _closing(wanted, today, database_path)
    if why_not is not None:
        gaps.append(why_not)
    by_category = category_summary(counted).get(wanted.currency, [])
    return CashFlowDashboard(
        wanted=wanted,
        today=today,
        records_start=start,
        transactions=tuple(counted),
        months=monthly_flows(counted, wanted.date_from, wanted.date_to, today, start),
        income_categories=tuple(row for row in by_category if row.kind == INCOME),
        expense_categories=tuple(row for row in by_category if row.kind == EXPENSE),
        closing_balance=closing,
        gaps=tuple(gaps),
        currencies=currencies,
    )


def category_transactions(dashboard: CashFlowDashboard, category_id: str) -> list[Transaction]:
    """The drill-down: the transactions of one category that the dashboard counted, the latest first."""
    return sort_transactions([found for found in dashboard.transactions if found.category == category_id])


def dashboard_currencies(wanted_from: date, wanted_to: date, database_path: Path = DATABASE_PATH) -> list[str]:
    """The currencies with transactions in a period, the most used first; the default currency if there are none."""
    found = find_transactions(Filter(date_from=wanted_from, date_to=wanted_to), database_path)
    counts = Counter(transaction.currency for transaction in found)
    opening = opening_balance(database_path)
    preferred = opening.currency if opening else DEFAULT_CURRENCY
    ordered = sorted(counts, key=lambda currency: (currency != preferred, -counts[currency], currency))
    return ordered or [preferred]


@dataclass(frozen=True)
class Upcoming:
    """Planned entries ahead and overdue: what is expected, not what happened. In no figure of the dashboard."""

    entries: tuple[PlannedEntry, ...]
    totals: PlannedTotals | None
    until: date

    def overdue(self, today: date) -> list[PlannedEntry]:
        return [entry for entry in self.entries if entry.overdue(today)]


def upcoming_planned(
    today: date, currency: str = DEFAULT_CURRENCY, days: int = UPCOMING_DAYS, database_path: Path = DATABASE_PATH
) -> Upcoming:
    """The entries still planned up to `days` ahead, also overdue ones, in one currency.

    The planned days of the recurring entries are made up to then first.
    That writes planned entries only, never a transaction.
    """
    until = today + timedelta(days=days)
    generate_planned(until, database_path)
    entries = tuple(
        entry
        for entry in list_planned(date_to=until, database_path=database_path)
        if entry.recurrence.currency == currency
    )
    return Upcoming(entries, planned_totals(entries).get(currency), until)
