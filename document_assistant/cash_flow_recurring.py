"""Recurring income and expenses of a business workspace, and the planned entries they give.

A recurring entry is a rule: "850 EUR business rent, monthly, from
01.01.2026". A planned entry is one day the rule falls on. The rules kept
here:

- A planned entry is not a transaction. It is in no sum and no balance of
  the cash flow (cash_flow_queries.py); it has sums of its own.
- Nothing is booked by itself. A planned entry whose day has passed stays
  planned, and is shown as overdue, until a person marks it as completed
  or skips it. Only marking it as completed enters a transaction.
- A rule has one planned entry for one day. Generating again, or for a
  longer time, adds only the days that are not there yet.
- A rule that would be the same as one that is saved is refused.

How the days are counted:

- daily: every day; weekly: every 7 days, so always the same weekday;
- monthly: the day of the month of the start. A month that does not have
  that day takes its last day, and the month after is back on the day of
  the start: 31.01., 28.02. (29.02. in a leap year), 31.03., 30.04.;
- yearly: the day and month of the start; 29.02. falls on 28.02. in a year
  that is not a leap year;
- once: only the start. A single payment that is expected, not a rule.

Each day is counted from the start, not from the day before, so a short
month never moves the days after it.

Everything is in the database of the open workspace, so no function here
can reach another workspace or another account.
"""

import calendar
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from document_assistant import database
from document_assistant.cash_flow import (
    BAD_DATE,
    CATEGORY_LABELS,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    RECURRING,
    SIGNS,
    CashFlowError,
    Transaction,
    add_transaction,
    business_workspace_id,
    clean_amount,
    clean_date,
    cleaned_entries,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database, write_transaction
from document_assistant.invoices import CENT

ONCE = "once"
DAILY = "daily"
WEEKLY = "weekly"
MONTHLY = "monthly"
YEARLY = "yearly"
# In English; translated where they are shown.
FREQUENCY_LABELS = {ONCE: "Once", DAILY: "Daily", WEEKLY: "Weekly", MONTHLY: "Monthly", YEARLY: "Yearly"}

PLANNED = "planned"
COMPLETED = "completed"
SKIPPED = "skipped"
STATUS_LABELS = {PLANNED: "Planned", COMPLETED: "Completed", SKIPPED: "Skipped"}

# The fields of a recurring entry that a transaction has too.
SHARED_FIELDS = (
    "transaction_type",
    "amount",
    "currency",
    "category",
    "description",
    "payment_method",
    "counterparty",
)
# No rule gives more planned entries in one go: daily for more than 13 years.
LARGEST_RUN = 5000

# What can be wrong. In English; translated where it is shown.
BAD_FREQUENCY = "Choose how often the entry recurs."
END_BEFORE_START = "The end date must not be before the start date."
DUPLICATE_RECURRENCE = "The same recurring entry is already saved."
NO_SUCH_RECURRENCE = "This recurring entry is no longer saved."
NO_SUCH_PLANNED = "This planned entry is no longer saved."
NOT_OPEN = "This planned entry is already completed or skipped."
NOT_SKIPPED = "Only a skipped entry can be planned again."
RECURRING_PROBLEMS = (
    BAD_FREQUENCY,
    END_BEFORE_START,
    DUPLICATE_RECURRENCE,
    NO_SUCH_RECURRENCE,
    NO_SUCH_PLANNED,
    NOT_OPEN,
    NOT_SKIPPED,
)


def occurrences(
    start: date, frequency: str, end: date | None = None, until: date | None = None, limit: int = LARGEST_RUN
) -> list[date]:
    """The days a rule falls on, from start up to end and until (both counted in), at most limit of them.

    A rule without an end needs until: it has no last day of its own.
    """
    if frequency not in FREQUENCY_LABELS:
        raise ValueError(f"There is no frequency {frequency}.")
    if frequency == ONCE:
        last = start
    elif end is None and until is None:
        raise ValueError("A rule without an end needs a day up to which it is counted.")
    else:
        last = min(day for day in (end, until) if day is not None)
    if until is not None:
        last = min(last, until)
    found: list[date] = []
    number = 0
    while len(found) < limit:
        if frequency in (ONCE, DAILY):
            day = start + timedelta(days=number)
        elif frequency == WEEKLY:
            day = start + timedelta(weeks=number)
        elif frequency == MONTHLY:
            months = start.month - 1 + number
            year, month = start.year + months // 12, months % 12 + 1
            day = date(year, month, min(start.day, calendar.monthrange(year, month)[1]))
        else:
            year = start.year + number
            day = date(year, start.month, min(start.day, calendar.monthrange(year, start.month)[1]))
        if day > last:
            break
        found.append(day)
        number += 1
    return found


@dataclass(frozen=True)
class Recurrence:
    recurrence_id: int
    workspace_id: str
    transaction_type: str
    amount: Decimal
    currency: str
    category: str
    description: str
    payment_method: str
    counterparty: str
    frequency: str
    start_date: date
    # The last day it can fall on; None for a rule that goes on.
    end_date: date | None
    created_at: str
    updated_at: str
    deleted_at: str | None = None
    category_name: str = ""

    @property
    def category_label(self) -> str:
        return self.category_name or CATEGORY_LABELS.get(self.category, self.category)

    def ended(self, today: date) -> bool:
        """Whether no day of the rule is still to come."""
        if self.deleted_at is not None:
            return True
        last = self.start_date if self.frequency == ONCE else self.end_date
        return last is not None and last < today


@dataclass(frozen=True)
class PlannedEntry:
    """One day a recurring entry falls on. Not a transaction: it counts nowhere until it is completed."""

    planned_id: int
    planned_date: date
    # PLANNED, COMPLETED, or SKIPPED.
    status: str
    # The transaction that was entered when it was completed.
    transaction_id: int | None
    recurrence: Recurrence

    @property
    def signed_amount(self) -> Decimal:
        return self.recurrence.amount * SIGNS[self.recurrence.transaction_type]

    def overdue(self, today: date) -> bool:
        """Planned for a day that has passed, and neither completed nor skipped."""
        return self.status == PLANNED and self.planned_date < today


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_SELECT = """
    SELECT rules.*, categories.name AS category_name
    FROM cash_flow_recurrences AS rules
    LEFT JOIN cash_flow_categories AS categories ON categories.category_id = rules.category
"""


def _recurrence(row: database.Row) -> Recurrence:
    return Recurrence(
        recurrence_id=row["recurrence_id"],
        workspace_id=row["workspace_id"],
        transaction_type=row["transaction_type"],
        amount=Decimal(row["amount"]),
        currency=row["currency"],
        category=row["category"],
        description=row["description"],
        payment_method=row["payment_method"],
        counterparty=row["counterparty"],
        frequency=row["frequency"],
        start_date=date.fromisoformat(row["start_date"]),
        end_date=date.fromisoformat(row["end_date"]) if row["end_date"] else None,
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        deleted_at=row["deleted_at"],
        category_name=row["category_name"] or "",
    )


def _day(entry: object, name: str) -> str:
    try:
        return clean_date(entry)
    except CashFlowError:
        raise CashFlowError({name: BAD_DATE}) from None


def add_recurrence(entries: dict[str, object], database_path: Path = DATABASE_PATH) -> Recurrence:
    """Save a recurring entry and return it. No planned entry and no transaction is made here.

    entries holds transaction_type, amount, currency, category,
    description, payment_method, counterparty, frequency, start_date, and
    end_date (empty or None for a rule that goes on). Raises CashFlowError
    with everything that is wrong, and saves nothing then.
    """
    workspace_id = business_workspace_id(database_path)
    initialize_database(database_path)
    problems: dict[str, str] = {}
    values: dict[str, str] = {}
    frequency = " ".join(str(entries.get("frequency", "")).split())
    if frequency not in FREQUENCY_LABELS:
        problems["frequency"] = BAD_FREQUENCY
    end: str | None = None
    if entries.get("end_date") not in (None, "") and frequency != ONCE:
        try:
            end = _day(entries["end_date"], "end_date")
        except CashFlowError as error:
            problems.update(error.problems)
    now = _now()
    with write_transaction(database_path) as connection:
        try:
            values = cleaned_entries(
                {name: entries.get(name, "") for name in SHARED_FIELDS}
                | {"transaction_date": entries.get("start_date", "")},
                connection,
            )
        except CashFlowError as error:
            problems.update(
                {
                    ("start_date" if name == "transaction_date" else name): problem
                    for name, problem in error.problems.items()
                }
            )
        if not problems and end is not None and end < values["transaction_date"]:
            problems["end_date"] = END_BEFORE_START
        if problems:
            raise CashFlowError(problems)
        start = values["transaction_date"]
        same = " AND ".join(f"{name} = ?" for name in SHARED_FIELDS)
        if connection.execute(
            f"""
            SELECT 1 FROM cash_flow_recurrences
            WHERE deleted_at IS NULL AND frequency = ? AND start_date = ? AND {same}
            """,
            (frequency, start, *(values[name] for name in SHARED_FIELDS)),
        ).fetchone():
            raise CashFlowError({"": DUPLICATE_RECURRENCE})
        cursor = connection.execute(
            f"""
            INSERT INTO cash_flow_recurrences (
                workspace_id, {", ".join(SHARED_FIELDS)}, frequency, start_date, end_date, created_at, updated_at
            ) VALUES (?, {", ".join("?" for _ in SHARED_FIELDS)}, ?, ?, ?, ?, ?)
            """,
            (workspace_id, *(values[name] for name in SHARED_FIELDS), frequency, start, end, now, now),
        )
        recurrence_id = cursor.lastrowid
    assert recurrence_id is not None
    saved = get_recurrence(recurrence_id, database_path)
    assert saved is not None
    return saved


def get_recurrence(recurrence_id: int, database_path: Path = DATABASE_PATH) -> Recurrence | None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(f"{_SELECT} WHERE rules.recurrence_id = ?", (recurrence_id,)).fetchone()
    return _recurrence(row) if row else None


def list_recurrences(include_deleted: bool = False, database_path: Path = DATABASE_PATH) -> list[Recurrence]:
    """The recurring entries of the open workspace, the one that started last first."""
    initialize_database(database_path)
    where = "" if include_deleted else " WHERE rules.deleted_at IS NULL"
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"{_SELECT}{where} ORDER BY rules.start_date DESC, rules.recurrence_id DESC"
        ).fetchall()
    return [_recurrence(row) for row in rows]


def _existing(recurrence_id: int, database_path: Path) -> Recurrence:
    business_workspace_id(database_path)
    found = get_recurrence(recurrence_id, database_path)
    if found is None or found.deleted_at is not None:
        raise CashFlowError({"": NO_SUCH_RECURRENCE})
    return found


def end_recurrence(recurrence_id: int, end_date: object, database_path: Path = DATABASE_PATH) -> Recurrence:
    """Let a recurring entry end on a day. Planned entries after it are removed; completed and skipped ones stay."""
    before = _existing(recurrence_id, database_path)
    end = _day(end_date, "end_date")
    if end < before.start_date.isoformat():
        raise CashFlowError({"end_date": END_BEFORE_START})
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE cash_flow_recurrences SET end_date = ?, updated_at = ? WHERE recurrence_id = ?",
            (end, _now(), recurrence_id),
        )
        connection.execute(
            "DELETE FROM cash_flow_planned WHERE recurrence_id = ? AND status = ? AND planned_date > ?",
            (recurrence_id, PLANNED, end),
        )
    after = get_recurrence(recurrence_id, database_path)
    assert after is not None
    return after


def delete_recurrence(recurrence_id: int, database_path: Path = DATABASE_PATH) -> None:
    """Take a recurring entry away with its planned entries.

    What was completed or skipped, and every transaction, stays.
    """
    _existing(recurrence_id, database_path)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            "UPDATE cash_flow_recurrences SET deleted_at = ?, updated_at = ? WHERE recurrence_id = ?",
            (now, now, recurrence_id),
        )
        connection.execute(
            "DELETE FROM cash_flow_planned WHERE recurrence_id = ? AND status = ?", (recurrence_id, PLANNED)
        )


def generate_planned(until: date, database_path: Path = DATABASE_PATH) -> int:
    """Make the planned entries of every recurring entry up to a day; return how many were new.

    A day that has a planned entry of its rule already, whatever its
    status, gets no second one. No transaction is entered.
    """
    business_workspace_id(database_path)
    rules = list_recurrences(False, database_path)
    now = _now()
    added = 0
    with closing(_connect(database_path)) as connection, connection:
        for rule in rules:
            for day in occurrences(rule.start_date, rule.frequency, rule.end_date, until):
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO cash_flow_planned (recurrence_id, planned_date, status, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (rule.recurrence_id, day.isoformat(), PLANNED, now),
                )
                added += cursor.rowcount
    return added


def list_planned(
    date_from: date | None = None,
    date_to: date | None = None,
    statuses: Sequence[str] = (PLANNED,),
    database_path: Path = DATABASE_PATH,
) -> list[PlannedEntry]:
    """The planned entries of the open workspace that were generated, the earliest first."""
    initialize_database(database_path)
    clauses = [f"planned.status IN ({', '.join('?' for _ in statuses)})"]
    values: list[str] = list(statuses)
    if date_from:
        clauses.append("planned.planned_date >= ?")
        values.append(date_from.isoformat())
    if date_to:
        clauses.append("planned.planned_date <= ?")
        values.append(date_to.isoformat())
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"""
            SELECT planned.planned_id, planned.planned_date, planned.status, planned.transaction_id AS made,
                rules.*, categories.name AS category_name
            FROM cash_flow_planned AS planned
            JOIN cash_flow_recurrences AS rules ON rules.recurrence_id = planned.recurrence_id
            LEFT JOIN cash_flow_categories AS categories ON categories.category_id = rules.category
            WHERE {" AND ".join(clauses)}
            ORDER BY planned.planned_date, planned.planned_id
            """,
            values,
        ).fetchall()
    return [
        PlannedEntry(
            row["planned_id"], date.fromisoformat(row["planned_date"]), row["status"], row["made"], _recurrence(row)
        )
        for row in rows
    ]


def _planned(planned_id: int, database_path: Path) -> PlannedEntry:
    business_workspace_id(database_path)
    found = next(
        (
            entry
            for entry in list_planned(statuses=tuple(STATUS_LABELS), database_path=database_path)
            if entry.planned_id == planned_id
        ),
        None,
    )
    if found is None:
        raise CashFlowError({"": NO_SUCH_PLANNED})
    return found


def _set_status(planned_id: int, expected: str, status: str, transaction_id: int | None, database_path: Path) -> bool:
    with closing(_connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            UPDATE cash_flow_planned SET status = ?, transaction_id = ?, updated_at = ?
            WHERE planned_id = ? AND status = ?
            """,
            (status, transaction_id, _now(), planned_id, expected),
        )
        return cursor.rowcount == 1


def complete_planned(
    planned_id: int,
    paid_on: object = None,
    amount: object = None,
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> Transaction:
    """Mark a planned entry as completed: enter the transaction it stands for and return it.

    The transaction gets the planned day and amount unless paid_on or
    amount say what it really was. This is the only way a planned entry
    becomes a transaction. Raises CashFlowError if it is not planned any
    more, and enters nothing then.
    """
    entry = _planned(planned_id, database_path)
    if entry.status != PLANNED:
        raise CashFlowError({"": NOT_OPEN})
    rule = entry.recurrence
    entries: dict[str, object] = {
        "transaction_date": _day(paid_on, "transaction_date") if paid_on not in (None, "") else entry.planned_date,
        "transaction_type": rule.transaction_type,
        "amount": clean_amount(amount) if amount not in (None, "") else rule.amount.quantize(CENT),
        "currency": rule.currency,
        "category": rule.category,
        "description": rule.description,
        "payment_method": rule.payment_method,
        "counterparty": rule.counterparty,
    }
    made = add_transaction(entries, note, database_path, source=RECURRING, kept_category=rule.category)
    if not _set_status(planned_id, PLANNED, COMPLETED, made.transaction_id, database_path):
        raise CashFlowError({"": NOT_OPEN})
    return made


def skip_planned(planned_id: int, database_path: Path = DATABASE_PATH) -> None:
    """Say that a planned entry did not happen. It stays, so generating again does not bring it back."""
    if _planned(planned_id, database_path).status != PLANNED:
        raise CashFlowError({"": NOT_OPEN})
    _set_status(planned_id, PLANNED, SKIPPED, None, database_path)


def reopen_planned(planned_id: int, database_path: Path = DATABASE_PATH) -> None:
    """Plan a skipped entry again."""
    if _planned(planned_id, database_path).status != SKIPPED:
        raise CashFlowError({"": NOT_SKIPPED})
    _set_status(planned_id, SKIPPED, PLANNED, None, database_path)


@dataclass(frozen=True)
class PlannedTotals:
    """What the planned entries of one currency would add up to. None of it is in the cash flow."""

    currency: str
    operating_income: Decimal = Decimal(0)
    operating_expense: Decimal = Decimal(0)
    # Contributions and loan receipts; withdrawals and loan repayments.
    other_incoming: Decimal = Decimal(0)
    other_outgoing: Decimal = Decimal(0)
    count: int = 0

    @property
    def net_change(self) -> Decimal:
        """What the entries would do to the balance if all of them happened as planned."""
        return self.operating_income - self.operating_expense + self.other_incoming - self.other_outgoing


def planned_totals(entries: Sequence[PlannedEntry]) -> dict[str, PlannedTotals]:
    """The sums of the entries that are still planned, by currency."""
    sums: dict[str, dict[str, Decimal]] = {}
    counts: dict[str, int] = {}
    for entry in entries:
        if entry.status != PLANNED:
            continue
        rule = entry.recurrence
        if rule.transaction_type == OPERATING_INCOME:
            name = "operating_income"
        elif rule.transaction_type == OPERATING_EXPENSE:
            name = "operating_expense"
        elif SIGNS[rule.transaction_type] > 0:
            name = "other_incoming"
        elif SIGNS[rule.transaction_type] < 0:
            name = "other_outgoing"
        else:
            name = ""
        of_currency = sums.setdefault(rule.currency, {})
        if name:
            of_currency[name] = of_currency.get(name, Decimal(0)) + rule.amount
        counts[rule.currency] = counts.get(rule.currency, 0) + 1
    return {
        currency: PlannedTotals(currency, count=counts[currency], **found) for currency, found in sorted(sums.items())
    }
