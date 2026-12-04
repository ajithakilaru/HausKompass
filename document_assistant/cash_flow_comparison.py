"""Year-over-year comparison of the cash flow: two years month by month, in total, and by category.

Everything is counted here, in code, with decimal numbers from the
transactions of the open workspace. Nothing here asks the AI model anything
and nothing here writes.

What is compared is the operating cash flow: operating income, operating
expenses, and the one less the other. Internal transfers between the
business's own accounts are never in it, and neither are owner
contributions, private withdrawals, or loans.

Two kinds of comparison are kept apart:

- Year to date: both years from 1 January up to the same day and month, the
  cutoff. A cutoff of 29 February is 28 February in a year that has no 29th.
- Complete years: 1 January to 31 December of both. If a year is not
  complete, because it has not ended or because the records start later,
  the comparison carries a warning that says so.

A difference is the later year less the earlier one. Its percentage is that
difference over the earlier year's amount (taken without its sign, so a
negative net that gets better is a gain), rounded half up to one decimal. If
the earlier amount is 0, or either amount is missing, the percentage is
None: shown as N/A, never as an endless or made-up number.

A month without figures (before the records start, or ahead) has None, not
0, and its differences are None too. Categories are compared by their ID, so
a category renamed between the years is still one category; its earlier
names are listed with it.

Past entries are never changed here. A transaction that was changed or
deleted after it was entered keeps its values before in its history
(cash_flow_changes); the comparison counts such entries and says so, and
carries a fingerprint of the rows it counted, so two reports of the same
data can be told apart from reports of changed data.
"""

import hashlib
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from document_assistant.business_insights import month_end
from document_assistant.cash_flow import (
    CREATED,
    DEFAULT_CURRENCY,
    EXPENSE,
    INCOME,
    KIND_OF,
    LINKED,
    UNLINKED,
    Transaction,
)
from document_assistant.cash_flow_categories import RENAMED, category_history, list_categories
from document_assistant.cash_flow_dashboard import (
    IN_PROGRESS,
    NOT_RECORDED,
    NOT_YET,
    NOTHING_ENTERED,
    MonthFlow,
    monthly_flows,
    records_start,
)
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

ZERO = Decimal(0)
TENTH = Decimal("0.1")

YEAR_TO_DATE = "year_to_date"
FULL_YEAR = "full_year"
# In English; translated where they are shown.
MODE_LABELS = {YEAR_TO_DATE: "Same period of both years", FULL_YEAR: "Complete years"}
MEASURE_LABELS = {
    "income": "Operating income",
    "expense": "Operating expenses",
    "net": "Operating net cash flow",
}
EARLIEST_YEAR = 1990

# What may be wrong with a comparison. In English with placeholders; translated where shown.
NOT_ENDED = (
    "Uneven comparison: {year} is counted only up to today, {date}, while {other} is counted to {end}. "
    "Its figures will still grow; compare the same period instead."
)
STARTS_LATER = (
    "Uneven comparison: {year} is counted only from {date}, when your records start, while {other} is "
    "counted from 01.01. Its figures are lower for that reason alone."
)
BOTH_INCOMPLETE = "Neither year is complete. The figures cover only what was entered."
NOT_RECORDED_MONTHS = "{year}: nothing was entered before {date}, so {months} have no figures, not 0."
NOT_YET_MONTHS = "{year}: {months} lie ahead and have no figures."
IN_PROGRESS_MONTH = "{year}: {month} has not ended; it is counted up to today."
EMPTY_MONTHS = "{year}: nothing was entered in {months}. They count as 0; check whether entries are missing."
LEAP_CUTOFF = "The cutoff 29.02. is 28.02. in {year}, which has no 29 February."
CHANGED_ENTRIES = (
    "{year}: {changed} entr(y/ies) were changed after they were entered and {deleted} were deleted. "
    "Their history keeps the values before; the comparison counts the values of today."
)
OTHER_CURRENCIES = "Transactions in {currencies} are not in this comparison."
COMPARISON_NOTES = (
    NOT_ENDED,
    STARTS_LATER,
    BOTH_INCOMPLETE,
    NOT_RECORDED_MONTHS,
    NOT_YET_MONTHS,
    IN_PROGRESS_MONTH,
    EMPTY_MONTHS,
    LEAP_CUTOFF,
    CHANGED_ENTRIES,
    OTHER_CURRENCIES,
)
# The notes a person must see before reading the comparison: one period is not whole.
WARNINGS = (NOT_ENDED, STARTS_LATER, BOTH_INCOMPLETE)


@dataclass(frozen=True)
class Note:
    """A message of COMPARISON_NOTES and its values, to be translated where it is shown."""

    message: str
    values: tuple[tuple[str, str], ...] = ()

    @property
    def warning(self) -> bool:
        return self.message in WARNINGS


@dataclass(frozen=True)
class Change:
    """An amount of the earlier and of the later year, and how it changed."""

    prior: Decimal | None
    current: Decimal | None

    @property
    def absolute(self) -> Decimal | None:
        if self.prior is None or self.current is None:
            return None
        return self.current - self.prior

    @property
    def percent(self) -> Decimal | None:
        """The change in percent of the earlier amount; None (N/A) if that is 0 or missing."""
        difference = self.absolute
        if difference is None or self.prior is None or self.prior == 0:
            return None
        return (difference * 100 / abs(self.prior)).quantize(TENTH, ROUND_HALF_UP)


@dataclass(frozen=True)
class Coverage:
    """Which months of a period have no figures, or figures that may not be whole."""

    not_recorded: tuple[int, ...] = ()
    not_yet: tuple[int, ...] = ()
    in_progress: tuple[int, ...] = ()
    # Ended, inside the records, and nothing entered: 0, but possibly missing.
    empty: tuple[int, ...] = ()

    @property
    def complete(self) -> bool:
        return not (self.not_recorded or self.not_yet or self.in_progress)


@dataclass(frozen=True)
class CategoryTotal:
    total: Decimal = ZERO
    count: int = 0


@dataclass(frozen=True)
class Period:
    """What one year took in and paid out in its part of the comparison."""

    year: int
    start: date
    end: date
    months: tuple[MonthFlow, ...]
    coverage: Coverage
    categories: dict[str, CategoryTotal]
    transactions: tuple[Transaction, ...]
    # Entries of the period changed after they were entered, and deleted ones.
    changed: int = 0
    deleted: int = 0

    @property
    def income(self) -> Decimal:
        return sum((month.operating_income for month in self.months), ZERO)

    @property
    def expense(self) -> Decimal:
        return sum((month.operating_expense for month in self.months), ZERO)

    @property
    def net(self) -> Decimal:
        return self.income - self.expense

    def month(self, number: int) -> MonthFlow | None:
        return next((flow for flow in self.months if flow.month.month == number), None)


def _value(flow: MonthFlow | None, name: str) -> Decimal | None:
    """A figure of a month, or None if the month has none (not 0)."""
    if flow is None or not flow.has_figures:
        return None
    if name == "net":
        return flow.operating_income - flow.operating_expense
    return flow.operating_income if name == "income" else flow.operating_expense


@dataclass(frozen=True)
class MonthComparison:
    month: int
    prior: MonthFlow | None
    current: MonthFlow | None

    def change(self, measure: str) -> Change:
        return Change(_value(self.prior, measure), _value(self.current, measure))


@dataclass(frozen=True)
class CategoryComparison:
    category_id: str
    # The name of today: in English for a default category that was not renamed.
    name: str
    kind: str
    # Names the category had before, oldest first.
    former_names: tuple[str, ...]
    prior: CategoryTotal
    current: CategoryTotal

    @property
    def change(self) -> Change:
        return Change(self.prior.total, self.current.total)


@dataclass(frozen=True)
class Comparison:
    mode: str
    currency: str
    # The day and month both periods end on; 31.12. for complete years.
    cutoff: tuple[int, int]
    prior: Period
    current: Period
    months: tuple[MonthComparison, ...]
    categories: tuple[CategoryComparison, ...]
    notes: tuple[Note, ...]
    fingerprint: str
    today: date
    other_currencies: tuple[str, ...] = field(default=())

    def total(self, measure: str) -> Change:
        """The totals of both periods; None for a period in which no month has figures (no data, not 0)."""

        def value(period: Period) -> Decimal | None:
            return getattr(period, measure) if any(flow.has_figures for flow in period.months) else None

        return Change(value(self.prior), value(self.current))

    @property
    def warnings(self) -> tuple[Note, ...]:
        return tuple(note for note in self.notes if note.warning)

    @property
    def comparable(self) -> bool:
        """True if both periods are complete, so the comparison needs no warning."""
        return self.prior.coverage.complete and self.current.coverage.complete

    def of_kind(self, kind: str) -> list[CategoryComparison]:
        return [row for row in self.categories if row.kind == kind]

    def growth_leaders(self, limit: int = 3) -> list[CategoryComparison]:
        """The expense categories that grew the most in euros (or the currency); a tie goes by name."""
        grown = [row for row in self.of_kind(EXPENSE) if (row.change.absolute or ZERO) > 0]
        grown.sort(key=lambda row: (-(row.change.absolute or ZERO), row.name.casefold(), row.category_id))
        return grown[:limit]


def cutoff_day(year: int, month: int, day: int) -> date:
    """The day of a year that a cutoff stands for: 29.02. is 28.02. in a year without it."""
    return date(year, month, min(day, month_end(date(year, month, 1)).day))


def available_years(today: date, database_path: Path = DATABASE_PATH) -> list[int]:
    """Every year from the first entry (or the opening balance) to this year, the latest first."""
    start = records_start(database_path)
    first = max(start.year, EARLIEST_YEAR) if start else today.year
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        (last,) = connection.execute(
            "SELECT MAX(transaction_date) FROM cash_flow_transactions WHERE deleted_at IS NULL"
        ).fetchone()
    newest = max(today.year, date.fromisoformat(last).year if last else today.year)
    return list(range(newest, min(first, today.year - 1) - 1, -1))


def _months_named(numbers: Sequence[int], year: int) -> str:
    return ", ".join(f"{number:02d}.{year}" for number in numbers)


def _audit(start: date, end: date, database_path: Path) -> tuple[int, int]:
    """How many entries of a period were changed after they were entered, and how many are deleted."""
    with closing(_connect(database_path)) as connection:
        changed = connection.execute(
            f"""
            SELECT COUNT(DISTINCT cash.transaction_id)
            FROM cash_flow_transactions AS cash
            JOIN cash_flow_changes AS changes ON changes.transaction_id = cash.transaction_id
            WHERE cash.transaction_date BETWEEN ? AND ?
              AND changes.change NOT IN ('{CREATED}', '{LINKED}', '{UNLINKED}')
            """,
            (start.isoformat(), end.isoformat()),
        ).fetchone()[0]
        deleted = connection.execute(
            """
            SELECT COUNT(*) FROM cash_flow_transactions
            WHERE transaction_date BETWEEN ? AND ? AND deleted_at IS NOT NULL
            """,
            (start.isoformat(), end.isoformat()),
        ).fetchone()[0]
    return int(changed), int(deleted)


def build_period(
    start: date, end: date, currency: str, today: date, start_of_records: date | None, database_path: Path
) -> tuple[Period, set[str]]:
    """The figures of the days from start to end in one currency, and the other currencies of those days."""
    year = start.year
    found = find_transactions(Filter(date_from=start, date_to=end), database_path)
    currencies = {transaction.currency for transaction in found} - {currency}
    counted = tuple(transaction for transaction in found if transaction.currency == currency)
    months = monthly_flows(counted, start, end, today, start_of_records)
    statuses: dict[str, list[int]] = {}
    for flow in months:
        statuses.setdefault(flow.status, []).append(flow.month.month)
    # A period that ends today is whole up to its end: the month of today is not "in progress" in it.
    in_progress = statuses.get(IN_PROGRESS, []) if end > today else []
    coverage = Coverage(
        not_recorded=tuple(statuses.get(NOT_RECORDED, [])),
        not_yet=tuple(flow.month.month for flow in months if flow.status == NOT_YET and flow.month <= end),
        in_progress=tuple(in_progress),
        empty=tuple(statuses.get(NOTHING_ENTERED, [])),
    )
    categories: dict[str, CategoryTotal] = {}
    for transaction in counted:
        if transaction.transaction_type in KIND_OF:
            before = categories.get(transaction.category, CategoryTotal())
            categories[transaction.category] = CategoryTotal(before.total + transaction.amount, before.count + 1)
    changed, deleted = _audit(start, end, database_path)
    period = Period(year, start, end, months, coverage, categories, counted, changed, deleted)
    return period, currencies


def _fingerprint(mode: str, currency: str, periods: Sequence[Period]) -> str:
    """A short hash of exactly the rows that were counted: the same data gives the same fingerprint."""
    lines = [mode, currency]
    for period in periods:
        lines.append(f"{period.start}..{period.end}")
        lines.extend(
            f"{found.transaction_id},{found.transaction_date},{found.transaction_type},{found.amount},"
            f"{found.currency},{found.category}"
            for found in sorted(period.transactions, key=lambda transaction: transaction.transaction_id)
        )
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def compare_categories(prior: Period, current: Period, database_path: Path) -> tuple[CategoryComparison, ...]:
    """Every category of either period by its ID, with its name of today and its earlier names."""
    saved = {
        category.category_id: category
        for category in list_categories(include_archived=True, database_path=database_path)
    }
    former: dict[str, list[str]] = {}
    for change in reversed(category_history(database_path)):
        if change.change == RENAMED and change.old_value not in former.setdefault(change.category_id, []):
            former[change.category_id].append(change.old_value)
    labels = {
        transaction.category: (transaction.category_label, KIND_OF[transaction.transaction_type])
        for period in (prior, current)
        for transaction in period.transactions
        if transaction.transaction_type in KIND_OF
    }
    rows = []
    for category_id in sorted(set(prior.categories) | set(current.categories)):
        category = saved.get(category_id)
        name, kind = (category.name, category.kind) if category else labels[category_id]
        rows.append(
            CategoryComparison(
                category_id,
                name,
                kind,
                tuple(old for old in former.get(category_id, []) if old != name),
                prior.categories.get(category_id, CategoryTotal()),
                current.categories.get(category_id, CategoryTotal()),
            )
        )
    # Income before expenses; within each, the largest amount of either year first, then by name.
    rows.sort(
        key=lambda row: (
            row.kind != INCOME,
            -max(row.prior.total, row.current.total),
            row.name.casefold(),
            row.category_id,
        )
    )
    return tuple(rows)


def _day(day: date) -> str:
    return f"{day:%d.%m.%Y}"


def _uneven(period: Period, other: Period, today: date, start_of_records: date | None) -> list[Note]:
    """Warnings for a period that is not whole: it goes past today, or starts before the records do."""
    notes = []
    year, other_year = ("year", str(period.year)), ("other", str(other.year))
    if period.end > today:
        notes.append(Note(NOT_ENDED, (year, other_year, ("date", _day(today)), ("end", _day(other.end)))))
    if start_of_records is not None and start_of_records > period.start:
        notes.append(Note(STARTS_LATER, (year, other_year, ("date", _day(start_of_records)))))
    return notes


def _notes(
    mode: str,
    prior: Period,
    current: Period,
    today: date,
    start_of_records: date | None,
    cutoff: tuple[int, int],
    currencies: set[str],
) -> list[Note]:
    notes: list[Note] = []
    incomplete = [period for period in (prior, current) if not period.coverage.complete]
    if len(incomplete) == 2:
        notes.append(Note(BOTH_INCOMPLETE))
    for period in incomplete:
        notes.extend(_uneven(period, current if period is prior else prior, today, start_of_records))
    for period in (prior, current):
        coverage = period.coverage
        year = ("year", str(period.year))
        if coverage.not_recorded and start_of_records is not None:
            months = ("months", _months_named(coverage.not_recorded, period.year))
            notes.append(Note(NOT_RECORDED_MONTHS, (year, ("date", _day(start_of_records)), months)))
        if coverage.not_yet:
            notes.append(Note(NOT_YET_MONTHS, (year, ("months", _months_named(coverage.not_yet, period.year)))))
        for number in coverage.in_progress:
            notes.append(Note(IN_PROGRESS_MONTH, (year, ("month", _months_named([number], period.year)))))
        if coverage.empty:
            notes.append(Note(EMPTY_MONTHS, (year, ("months", _months_named(coverage.empty, period.year)))))
        if mode == YEAR_TO_DATE and cutoff == (2, 29) and period.end.day == 28:
            notes.append(Note(LEAP_CUTOFF, (year,)))
        if period.changed or period.deleted:
            counts = (("changed", str(period.changed)), ("deleted", str(period.deleted)))
            notes.append(Note(CHANGED_ENTRIES, (year, *counts)))
    if currencies:
        notes.append(Note(OTHER_CURRENCIES, (("currencies", ", ".join(sorted(currencies))),)))
    return notes


def compare_years(
    prior_year: int,
    current_year: int,
    today: date,
    mode: str = YEAR_TO_DATE,
    cutoff: tuple[int, int] | None = None,
    currency: str = DEFAULT_CURRENCY,
    database_path: Path = DATABASE_PATH,
) -> Comparison:
    """Compare two years of the open workspace. Only reads; the same data always gives the same result.

    prior_year is the year compared against, current_year the one compared.
    For YEAR_TO_DATE, cutoff is (month, day), by default the day and month
    of today; for FULL_YEAR it is 31 December.
    """
    if mode not in MODE_LABELS:
        raise ValueError(f"There is no comparison {mode}.")
    if prior_year == current_year:
        raise ValueError("Choose two different years.")
    if mode == FULL_YEAR:
        cutoff = (12, 31)
    elif cutoff is None:
        cutoff = (today.month, today.day)
    month, day = cutoff
    # A day that exists in a leap year, or ValueError.
    date(2024, month, day)
    start_of_records = records_start(database_path)
    prior, prior_currencies = build_period(
        date(prior_year, 1, 1), cutoff_day(prior_year, month, day), currency, today, start_of_records, database_path
    )
    current, current_currencies = build_period(
        date(current_year, 1, 1),
        cutoff_day(current_year, month, day),
        currency,
        today,
        start_of_records,
        database_path,
    )
    numbers = sorted({flow.month.month for flow in (*prior.months, *current.months)})
    months = tuple(MonthComparison(number, prior.month(number), current.month(number)) for number in numbers)
    currencies = prior_currencies | current_currencies
    return Comparison(
        mode=mode,
        currency=currency,
        cutoff=cutoff,
        prior=prior,
        current=current,
        months=months,
        categories=compare_categories(prior, current, database_path),
        notes=tuple(_notes(mode, prior, current, today, start_of_records, cutoff, currencies)),
        fingerprint=_fingerprint(mode, currency, (prior, current)),
        today=today,
        other_currencies=tuple(sorted(currencies)),
    )
