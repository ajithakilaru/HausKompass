"""The categories of the cash flow of a business workspace, and the sums by category.

Every business workspace starts with the default categories of
cash_flow.py: three for income and ten for expenses. A workspace can add
its own, rename any, and archive what it no longer uses:

- An archived category is no longer offered for a new entry. The
  transactions that have it keep it, with its name, and it can be
  restored.
- A category can be deleted only while nothing uses it: no transaction
  (a deleted one counts, because it can be restored) and no recurring
  entry. A default category is never deleted, only archived.
- Within income, and within expenses, a name is used once, whatever the
  case.

The default categories are in code. The table of the workspace holds its
own categories and the default ones it renamed or archived, so nothing is
written until a workspace changes something. Everything is in the
database of the open workspace, so no function here can reach another
workspace.
"""

import secrets
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from document_assistant import database
from document_assistant.cash_flow import (
    CATEGORY_LABELS,
    EXPENSE,
    EXPENSE_CATEGORIES,
    INCOME,
    INCOME_CATEGORIES,
    KIND_OF,
    TEXT_TOO_LONG,
    CashFlowError,
    Transaction,
    business_workspace_id,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

# In English; translated where they are shown.
KIND_LABELS = {INCOME: "Income", EXPENSE: "Expense"}
LONGEST_CATEGORY_NAME = 60

ADDED = "added"
RENAMED = "renamed"
ARCHIVED = "archived"
RESTORED = "restored"
REMOVED = "removed"

# What can be wrong. In English; translated where it is shown.
BAD_KIND = "Choose income or expense."
NAME_NEEDED = "Enter a name for the category."
DUPLICATE_NAME = "A category with this name already exists."
NO_SUCH_CATEGORY = "This category is no longer saved."
IS_ARCHIVED = "This category is already archived."
NOT_ARCHIVED = "This category is not archived."
DEFAULT_NOT_DELETED = "A default category cannot be deleted. Archive it instead."
CATEGORY_IN_USE = "This category is used by transactions or recurring entries. Archive it instead."
CATEGORY_PROBLEMS = (
    BAD_KIND,
    NAME_NEEDED,
    DUPLICATE_NAME,
    NO_SUCH_CATEGORY,
    IS_ARCHIVED,
    NOT_ARCHIVED,
    DEFAULT_NOT_DELETED,
    CATEGORY_IN_USE,
)


@dataclass(frozen=True)
class Category:
    category_id: str
    # INCOME or EXPENSE.
    kind: str
    # As the workspace named it; the English default name while it was not renamed.
    name: str
    is_default: bool
    archived: bool = False
    # How many transactions and recurring entries have it.
    in_use: int = 0

    @property
    def renamed(self) -> bool:
        """Whether a default category no longer has its default name (which is the one that is translated)."""
        return self.is_default and self.name != CATEGORY_LABELS[self.category_id]


@dataclass(frozen=True)
class CategoryChange:
    changed_at: str
    category_id: str
    # ADDED, RENAMED, ARCHIVED, RESTORED, or REMOVED.
    change: str
    old_value: str
    new_value: str


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _usage(connection: database.Connection) -> dict[str, int]:
    used: dict[str, int] = {}
    for table in ("cash_flow_transactions", "cash_flow_recurrences"):
        for category_id, count in connection.execute(
            f"SELECT category, COUNT(*) FROM {table} WHERE category != '' GROUP BY category"
        ):
            used[category_id] = used.get(category_id, 0) + count
    return used


def _all(connection: database.Connection) -> list[Category]:
    """Every category: the default ones in their order, then the workspace's own by name."""
    used = _usage(connection)
    stored = {
        row[0]: row
        for row in connection.execute(
            "SELECT category_id, kind, name, is_default, archived_at FROM cash_flow_categories"
        )
    }
    found = []
    for kind, names in ((INCOME, INCOME_CATEGORIES), (EXPENSE, EXPENSE_CATEGORIES)):
        for category_id, name in names.items():
            row = stored.pop(category_id, None)
            found.append(
                Category(
                    category_id,
                    kind,
                    row[2] if row else name,
                    True,
                    bool(row and row[4] is not None),
                    used.get(category_id, 0),
                )
            )
    own = [Category(row[0], row[1], row[2], False, row[4] is not None, used.get(row[0], 0)) for row in stored.values()]
    return found + sorted(own, key=lambda category: category.name.casefold())


def list_categories(
    kind: str = "", include_archived: bool = False, database_path: Path = DATABASE_PATH
) -> list[Category]:
    """The categories of the open workspace; of one kind if asked, without the archived ones unless asked."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        found = _all(connection)
    return [
        category
        for category in found
        if (not kind or category.kind == kind) and (include_archived or not category.archived)
    ]


def get_category(category_id: str, database_path: Path = DATABASE_PATH) -> Category | None:
    return next(
        (category for category in list_categories("", True, database_path) if category.category_id == category_id),
        None,
    )


def _clean_name(name: object, kind: str, connection: database.Connection, own_id: str = "") -> str:
    cleaned = " ".join(str(name).split())
    if not cleaned:
        raise CashFlowError({"name": NAME_NEEDED})
    if len(cleaned) > LONGEST_CATEGORY_NAME:
        raise CashFlowError({"name": TEXT_TOO_LONG})
    for category in _all(connection):
        if category.kind == kind and category.category_id != own_id and category.name.casefold() == cleaned.casefold():
            raise CashFlowError({"name": DUPLICATE_NAME})
    return cleaned


def _log(connection: database.Connection, category_id: str, change: str, old: str, new: str, now: str) -> None:
    connection.execute(
        """
        INSERT INTO cash_flow_category_changes (category_id, changed_at, change, old_value, new_value)
        VALUES (?, ?, ?, ?, ?)
        """,
        (category_id, now, change, old, new),
    )


def _existing(category_id: str, connection: database.Connection) -> Category:
    found = next((category for category in _all(connection) if category.category_id == category_id), None)
    if found is None:
        raise CashFlowError({"": NO_SUCH_CATEGORY})
    return found


def _store(connection: database.Connection, category: Category, name: str, archived_at: str | None, now: str) -> None:
    """Write a category as it is now. A default one gets its row the first time it is changed."""
    connection.execute(
        """
        INSERT INTO cash_flow_categories (category_id, kind, name, is_default, archived_at, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (category_id) DO UPDATE SET name = excluded.name, archived_at = excluded.archived_at,
            updated_at = excluded.updated_at
        """,
        (category.category_id, category.kind, name, int(category.is_default), archived_at, now, now),
    )


def add_category(kind: str, name: object, database_path: Path = DATABASE_PATH) -> Category:
    """Save a category of the workspace's own and return it. Raises CashFlowError and saves nothing if it cannot be."""
    business_workspace_id(database_path)
    if kind not in KIND_LABELS:
        raise CashFlowError({"kind": BAD_KIND})
    initialize_database(database_path)
    now = _now()
    category_id = f"custom-{secrets.token_hex(6)}"
    with closing(_connect(database_path)) as connection, connection:
        cleaned = _clean_name(name, kind, connection)
        _store(connection, Category(category_id, kind, cleaned, False), cleaned, None, now)
        _log(connection, category_id, ADDED, "", cleaned, now)
    return Category(category_id, kind, cleaned, False)


def rename_category(category_id: str, name: object, database_path: Path = DATABASE_PATH) -> Category:
    """Give a category another name. Every transaction that has it shows the new name."""
    business_workspace_id(database_path)
    initialize_database(database_path)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        before = _existing(category_id, connection)
        cleaned = _clean_name(name, before.kind, connection, category_id)
        if cleaned != before.name:
            row = connection.execute(
                "SELECT archived_at FROM cash_flow_categories WHERE category_id = ?", (category_id,)
            ).fetchone()
            _store(connection, before, cleaned, row[0] if row else None, now)
            _log(connection, category_id, RENAMED, before.name, cleaned, now)
    found = get_category(category_id, database_path)
    assert found is not None
    return found


def _set_archived(category_id: str, archived: bool, database_path: Path) -> Category:
    business_workspace_id(database_path)
    initialize_database(database_path)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        before = _existing(category_id, connection)
        if before.archived == archived:
            raise CashFlowError({"": IS_ARCHIVED if archived else NOT_ARCHIVED})
        _store(connection, before, before.name, now if archived else None, now)
        _log(connection, category_id, ARCHIVED if archived else RESTORED, "", "", now)
    found = get_category(category_id, database_path)
    assert found is not None
    return found


def archive_category(category_id: str, database_path: Path = DATABASE_PATH) -> Category:
    """Stop offering a category for new entries. What has it keeps it."""
    return _set_archived(category_id, True, database_path)


def restore_category(category_id: str, database_path: Path = DATABASE_PATH) -> Category:
    """Offer an archived category again."""
    return _set_archived(category_id, False, database_path)


def delete_category(category_id: str, database_path: Path = DATABASE_PATH) -> None:
    """Remove a category of the workspace's own that nothing uses. Raises CashFlowError otherwise."""
    business_workspace_id(database_path)
    initialize_database(database_path)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        before = _existing(category_id, connection)
        if before.is_default:
            raise CashFlowError({"": DEFAULT_NOT_DELETED})
        if before.in_use:
            raise CashFlowError({"": CATEGORY_IN_USE})
        connection.execute("DELETE FROM cash_flow_categories WHERE category_id = ?", (category_id,))
        _log(connection, category_id, REMOVED, before.name, "", now)


def category_history(database_path: Path = DATABASE_PATH) -> list[CategoryChange]:
    """Everything that was done with the categories of the workspace, the latest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT changed_at, category_id, change, old_value, new_value
            FROM cash_flow_category_changes ORDER BY change_id DESC
            """
        ).fetchall()
    return [CategoryChange(*row) for row in rows]


@dataclass(frozen=True)
class CategorySum:
    """What the transactions of one category add up to, in one currency."""

    category_id: str
    # In English for a default category that was not renamed.
    name: str
    kind: str
    count: int
    total: Decimal
    # The part of all income, or of all expenses, of this currency, in percent with one decimal place.
    share: Decimal


def category_summary(transactions: Sequence[Transaction]) -> dict[str, list[CategorySum]]:
    """The sums of income and of expenses by category, for each currency; the largest first, income before expenses.

    Only operating income and operating expenses have a category, so no
    contribution, withdrawal, loan, or transfer is in a sum. Deleted
    transactions are left out.
    """
    sums: dict[tuple[str, str, str], tuple[str, int, Decimal]] = {}
    of_kind: dict[tuple[str, str], Decimal] = {}
    for transaction in transactions:
        kind = KIND_OF.get(transaction.transaction_type)
        if transaction.deleted or kind is None:
            continue
        key = (transaction.currency, kind, transaction.category)
        _, count, total = sums.get(key, ("", 0, Decimal(0)))
        sums[key] = (transaction.category_label, count + 1, total + transaction.amount)
        of_kind[key[:2]] = of_kind.get(key[:2], Decimal(0)) + transaction.amount
    found: dict[str, list[CategorySum]] = {}
    for (currency, kind, category_id), (name, count, total) in sums.items():
        whole = of_kind[(currency, kind)]
        share = (total * 100 / whole).quantize(Decimal("0.1")) if whole else Decimal("0.0")
        found.setdefault(currency, []).append(CategorySum(category_id, name, kind, count, total, share))
    for currency in found:
        found[currency].sort(key=lambda row: (row.kind != INCOME, -row.total, row.name.casefold()))
    return dict(sorted(found.items()))
