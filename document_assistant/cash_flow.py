"""The cash flow of a business workspace: money that came in and went out, as a person entered it.

A transaction is one movement of money on one day. Its type says what
the movement is, and that decides how it counts:

- operating income and operating expense are what the business earned
  and spent;
- an owner contribution and a private withdrawal move money between the
  owner and the business. They change the balance and are neither income
  nor expense;
- a loan receipt and a loan repayment change the balance and are neither
  income nor expense either;
- an internal transfer moves money between two accounts of the same
  business (bank to cash box). It changes nothing: not the balance, not
  income, not expenses.

The rules that are kept here, in the one place that writes:

- Amounts are decimal numbers, never floats, positive, with at most two
  places, and are stored as text. Whether money came in or went out
  follows from the type, not from a sign.
- Only a business workspace has a cash flow. Everything is in the
  database of the workspace that is open (document_store.py), so no
  function here can reach another workspace or another account.
- Nothing is removed: a deleted transaction keeps its row and can be
  restored. Every entry, change, deletion, and restoring is a row of the
  history, with the value before and after.
- A document or an invoice can be named beside a transaction. It must be
  one of this workspace. Naming an invoice does not set its payment
  status: that stays the person's decision on the Invoices page.

This is a record of movements of money. It is not bookkeeping, not an
Einnahmenüberschussrechnung, and not tax advice.

Listing, filtering, and adding up are in cash_flow_queries.py, the categories of a
workspace in cash_flow_categories.py, and recurring and planned entries in
cash_flow_recurring.py.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from document_assistant import database
from document_assistant.business_events import workspace_id_of
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database
from document_assistant.invoices import CENT, parse_amount, written_dates

OPERATING_INCOME = "operating_income"
OPERATING_EXPENSE = "operating_expense"
OWNER_CONTRIBUTION = "owner_contribution"
PRIVATE_WITHDRAWAL = "private_withdrawal"
LOAN_RECEIPT = "loan_receipt"
LOAN_REPAYMENT = "loan_repayment"
INTERNAL_TRANSFER = "internal_transfer"
# In English; translated where they are shown.
TYPE_LABELS = {
    OPERATING_INCOME: "Operating income",
    OPERATING_EXPENSE: "Operating expense",
    OWNER_CONTRIBUTION: "Owner contribution",
    PRIVATE_WITHDRAWAL: "Private withdrawal",
    LOAN_RECEIPT: "Loan receipt",
    LOAN_REPAYMENT: "Loan repayment",
    INTERNAL_TRANSFER: "Internal transfer",
}
# What a type does to the balance: +1 money came in, -1 money went out, 0 nothing.
SIGNS = {
    OPERATING_INCOME: 1,
    OPERATING_EXPENSE: -1,
    OWNER_CONTRIBUTION: 1,
    PRIVATE_WITHDRAWAL: -1,
    LOAN_RECEIPT: 1,
    LOAN_REPAYMENT: -1,
    INTERNAL_TRANSFER: 0,
}

INCOME = "income"
EXPENSE = "expense"
# The categories every business workspace starts with. In English; translated where they are shown.
# A workspace can rename and archive them and add its own (cash_flow_categories.py).
INCOME_CATEGORIES = {
    "services": "Service revenue",
    "goods_sold": "Product sales",
    "other_income": "Other operating receipts",
}
EXPENSE_CATEGORIES = {
    "materials": "Materials",
    "rent": "Business rent",
    "utilities": "Utilities",
    "marketing": "Marketing",
    "software": "Software subscriptions",
    "insurance": "Insurance",
    "travel": "Travel and transport",
    "professional_services": "Professional services",
    "office": "Office supplies",
    "other_expense": "Other operating expenses",
}
CATEGORY_LABELS = INCOME_CATEGORIES | EXPENSE_CATEGORIES
# The default categories a type can have. Only income and expense are sorted into categories.
CATEGORIES_OF = {OPERATING_INCOME: INCOME_CATEGORIES, OPERATING_EXPENSE: EXPENSE_CATEGORIES}
# The kind of category a type takes.
KIND_OF = {OPERATING_INCOME: INCOME, OPERATING_EXPENSE: EXPENSE}

PAYMENT_METHOD_LABELS = {
    "bank_transfer": "Bank transfer",
    "direct_debit": "Direct debit",
    "card": "Card",
    "cash": "Cash",
    "online": "Online payment service",
    "other": "Other",
}

MANUAL = "manual"
# Entered when a planned entry was marked as completed (cash_flow_recurring.py).
RECURRING = "recurring"
# Entered when a person confirmed the payment of an invoice (invoice_payments.py).
INVOICE_PAYMENT = "invoice_payment"
# Entered by an import of a CSV file a person confirmed (cash_flow_import.py).
IMPORTED = "csv_import"
SOURCE_LABELS = {
    MANUAL: "Entered by hand",
    RECURRING: "From a planned entry",
    INVOICE_PAYMENT: "From an invoice payment",
    IMPORTED: "Imported from a CSV file",
}

UNRECONCILED = "unreconciled"
RECONCILED = "reconciled"
RECONCILIATION_LABELS = {UNRECONCILED: "Not reconciled", RECONCILED: "Reconciled with the account"}

DEFAULT_CURRENCY = "EUR"
LONGEST_DESCRIPTION = 200
LONGEST_NAME = 120
LONGEST_NOTE = 200
# No single movement of a sole trader is larger; an entry above it is a typing mistake.
LARGEST_AMOUNT = Decimal("999999999.99")

# The fields a person enters, in the order of the form.
FIELDS = (
    "transaction_date",
    "transaction_type",
    "amount",
    "currency",
    "category",
    "description",
    "payment_method",
    "counterparty",
    "document_id",
    "invoice_id",
    "reconciliation_status",
)
# In English; translated where they are shown.
FIELD_LABELS = {
    "transaction_date": "Date",
    "transaction_type": "Type",
    "amount": "Amount",
    "currency": "Currency",
    "category": "Category",
    "description": "Description",
    "payment_method": "Payment method",
    "counterparty": "Counterparty",
    "document_id": "Document",
    "invoice_id": "Invoice",
    "reconciliation_status": "Reconciliation",
}
# What the history calls an entry that is not the change of one field.
CREATED = "created"
DELETED = "deleted"
RESTORED = "restored"
# Lines written when a payment of an invoice is linked to a transaction or reversed (invoice_payments.py).
LINKED = "linked_to_invoice"
UNLINKED = "unlinked_from_invoice"
CHANGE_LABELS = {
    CREATED: "Entered",
    DELETED: "Deleted",
    RESTORED: "Restored",
    LINKED: "Linked to an invoice",
    UNLINKED: "No longer linked to an invoice",
}

# What can be wrong with an entry. In English; translated where it is shown.
NOT_BUSINESS = "Only a business workspace has a cash flow."
NOT_SAVED = "This transaction is no longer saved."
IS_DELETED = "This transaction is deleted. Restore it first."
NOT_DELETED = "This transaction is not deleted."
BAD_DATE = "Enter a date such as 17.11.2026."
BAD_TYPE = "Choose a type of transaction."
BAD_AMOUNT = "Enter an amount above 0 with at most two decimal places, such as 1.234,56."
AMOUNT_TOO_LARGE = "This amount is too large."
BAD_OPENING_AMOUNT = "Enter an amount with at most two decimal places, such as 1.234,56."
BAD_CURRENCY = "Enter a currency code of three letters, such as EUR."
CATEGORY_NEEDED = "Choose a category for income or an expense."
BAD_CATEGORY = "This category does not belong to this type of transaction."
NO_CATEGORY_FOR_TYPE = "Only income and expenses have a category."
CATEGORY_ARCHIVED = "This category is archived. Choose another one or restore it."
BAD_CHOICE = "Choose one of the options."
TEXT_TOO_LONG = "This entry is too long."
NO_SUCH_DOCUMENT = "This document is not in this workspace."
NO_SUCH_INVOICE = "This invoice is not in this workspace."
PAYS_INVOICE = "This transaction pays an invoice. Reverse the payment on the invoice first."
PROBLEMS = (
    NOT_BUSINESS,
    NOT_SAVED,
    IS_DELETED,
    NOT_DELETED,
    BAD_DATE,
    BAD_TYPE,
    BAD_AMOUNT,
    AMOUNT_TOO_LARGE,
    BAD_OPENING_AMOUNT,
    BAD_CURRENCY,
    CATEGORY_NEEDED,
    BAD_CATEGORY,
    NO_CATEGORY_FOR_TYPE,
    CATEGORY_ARCHIVED,
    BAD_CHOICE,
    TEXT_TOO_LONG,
    NO_SUCH_DOCUMENT,
    NO_SUCH_INVOICE,
    PAYS_INVOICE,
)


class CashFlowError(ValueError):
    """Entries that cannot be saved: what is wrong, by field name ("" for the transaction itself)."""

    def __init__(self, problems: dict[str, str]) -> None:
        super().__init__("; ".join(problems.values()))
        self.problems = problems


@dataclass(frozen=True)
class Transaction:
    transaction_id: int
    # The business workspace the transaction belongs to.
    workspace_id: str
    transaction_date: date
    transaction_type: str
    # Always above 0; the type says whether it came in or went out.
    amount: Decimal
    currency: str
    category: str
    description: str
    payment_method: str
    counterparty: str
    source: str
    # Empty, or a document of the workspace; its file name while it is saved.
    document_id: str
    document_name: str
    # Empty, or the document ID of an invoice of the workspace; its file name while it is saved.
    invoice_id: str
    invoice_name: str
    reconciliation_status: str
    created_at: str
    updated_at: str
    # When it was deleted; None for a transaction that counts.
    deleted_at: str | None = None
    # The name the workspace gave the category; empty for a default category that was never changed.
    category_name: str = ""

    @property
    def deleted(self) -> bool:
        return self.deleted_at is not None

    @property
    def category_label(self) -> str:
        """The name of the category, in English for a default one; empty without a category."""
        return self.category_name or CATEGORY_LABELS.get(self.category, self.category)

    @property
    def signed_amount(self) -> Decimal:
        """What the transaction does to the balance: above 0 came in, below went out, 0 for a transfer."""
        return self.amount * SIGNS[self.transaction_type]

    def stored(self, name: str) -> str:
        """The value of a field as it is stored and compared."""
        value = getattr(self, name)
        if isinstance(value, date):
            return value.isoformat()
        return str(value.quantize(CENT)) if isinstance(value, Decimal) else str(value)


@dataclass(frozen=True)
class Change:
    changed_at: str
    # A field name, or CREATED, DELETED, RESTORED.
    change: str
    old_value: str
    new_value: str
    note: str = ""


@dataclass(frozen=True)
class OpeningBalance:
    """What the business had on a day before the first transaction that counts."""

    version: int
    saved_at: str
    # Transactions from this day on are added to the amount.
    balance_date: date
    # Can be below 0: an overdrawn account.
    amount: Decimal
    currency: str
    note: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


def clean_date(entry: object) -> str:
    """A day as it is stored (2026-11-17), from a date or from text. Raises CashFlowError."""
    if isinstance(entry, datetime):
        return entry.date().isoformat()
    if isinstance(entry, date):
        return entry.isoformat()
    text = _one_line(entry)
    days = written_dates(text)
    # The whole entry has to be the date: "17.11.2026 or so" is not one.
    if len(days) != 1 or len(text) > 10:
        raise CashFlowError({"transaction_date": BAD_DATE})
    return days[0].isoformat()


def clean_amount(entry: object) -> str:
    """An amount as it is stored ("1234.56"): a decimal number above 0. Raises CashFlowError.

    A float is refused: 0.1 + 0.2 is not 0.3 there, and an amount of money
    must be exactly what was entered.
    """
    if isinstance(entry, bool | float):
        raise CashFlowError({"amount": BAD_AMOUNT})
    if isinstance(entry, Decimal):
        if not entry.is_finite() or entry != entry.quantize(CENT):
            raise CashFlowError({"amount": BAD_AMOUNT})
        amount: Decimal | None = entry.quantize(CENT)
    else:
        amount = parse_amount(str(entry))
    if amount is None or amount <= 0:
        raise CashFlowError({"amount": BAD_AMOUNT})
    if amount > LARGEST_AMOUNT:
        raise CashFlowError({"amount": AMOUNT_TOO_LARGE})
    return str(amount)


def clean_currency(entry: object) -> str:
    text = _one_line(entry).upper() or DEFAULT_CURRENCY
    if len(text) != 3 or not text.isascii() or not text.isalpha():
        raise CashFlowError({"currency": BAD_CURRENCY})
    return text


def _exists(connection: database.Connection, table: str, document_id: str) -> bool:
    return connection.execute(f"SELECT 1 FROM {table} WHERE document_id = ?", (document_id,)).fetchone() is not None


def category_states(connection: database.Connection) -> dict[str, tuple[str, str, bool]]:
    """Every category of the workspace by ID: its kind, its name, and whether it is archived.

    The default categories are in code. The table holds the workspace's
    own categories and the default ones it renamed or archived.
    """
    states = {
        category_id: (kind, name, False)
        for kind, names in ((INCOME, INCOME_CATEGORIES), (EXPENSE, EXPENSE_CATEGORIES))
        for category_id, name in names.items()
    }
    for row in connection.execute("SELECT category_id, kind, name, archived_at FROM cash_flow_categories"):
        states[row[0]] = (row[1], row[2], row[3] is not None)
    return states


def cleaned_entries(
    entries: dict[str, object], connection: database.Connection, kept_category: str = ""
) -> dict[str, str]:
    """Every field as it is stored. Raises CashFlowError with everything that is wrong.

    An archived category is refused, except kept_category: the one the
    entry had before it was archived.
    """
    problems: dict[str, str] = {}
    cleaned: dict[str, str] = {}
    for name, clean in (("transaction_date", clean_date), ("amount", clean_amount), ("currency", clean_currency)):
        try:
            cleaned[name] = clean(entries.get(name, ""))
        except CashFlowError as error:
            problems.update(error.problems)
    kind = _one_line(entries.get("transaction_type", ""))
    if kind not in TYPE_LABELS:
        problems["transaction_type"] = BAD_TYPE
    cleaned["transaction_type"] = kind
    category = _one_line(entries.get("category", ""))
    wanted = KIND_OF.get(kind)
    if kind in TYPE_LABELS:
        state = category_states(connection).get(category)
        if wanted is None and category:
            problems["category"] = NO_CATEGORY_FOR_TYPE
        elif wanted is not None and not category:
            problems["category"] = CATEGORY_NEEDED
        elif wanted is not None and (state is None or state[0] != wanted):
            problems["category"] = BAD_CATEGORY
        elif state is not None and state[2] and category != kept_category:
            problems["category"] = CATEGORY_ARCHIVED
    cleaned["category"] = category
    for name, longest in (("description", LONGEST_DESCRIPTION), ("counterparty", LONGEST_NAME)):
        cleaned[name] = _one_line(entries.get(name, ""))
        if len(cleaned[name]) > longest:
            problems[name] = TEXT_TOO_LONG
    for name, options, default in (
        ("payment_method", PAYMENT_METHOD_LABELS, ""),
        ("reconciliation_status", RECONCILIATION_LABELS, UNRECONCILED),
    ):
        cleaned[name] = _one_line(entries.get(name, "")) or default
        if cleaned[name] and cleaned[name] not in options:
            problems[name] = BAD_CHOICE
    for name, table, problem in (
        ("document_id", "documents", NO_SUCH_DOCUMENT),
        ("invoice_id", "invoices", NO_SUCH_INVOICE),
    ):
        cleaned[name] = _one_line(entries.get(name, ""))
        if cleaned[name] and not _exists(connection, table, cleaned[name]):
            problems[name] = problem
    if problems:
        raise CashFlowError(problems)
    return cleaned


SELECT = """
    SELECT cash.*, documents.filename AS document_name, invoice_documents.filename AS invoice_name,
        categories.name AS category_name
    FROM cash_flow_transactions AS cash
    LEFT JOIN documents ON documents.document_id = cash.document_id AND cash.document_id != ''
    LEFT JOIN invoices ON invoices.document_id = cash.invoice_id AND cash.invoice_id != ''
    LEFT JOIN documents AS invoice_documents ON invoice_documents.document_id = invoices.document_id
    LEFT JOIN cash_flow_categories AS categories ON categories.category_id = cash.category
"""


def record(row: database.Row) -> Transaction:
    return Transaction(
        transaction_id=row["transaction_id"],
        workspace_id=row["workspace_id"],
        transaction_date=date.fromisoformat(row["transaction_date"]),
        transaction_type=row["transaction_type"],
        amount=Decimal(row["amount"]),
        currency=row["currency"],
        category=row["category"],
        description=row["description"],
        payment_method=row["payment_method"],
        counterparty=row["counterparty"],
        source=row["source"],
        document_id=row["document_id"],
        document_name=row["document_name"] or "",
        invoice_id=row["invoice_id"],
        invoice_name=row["invoice_name"] or "",
        reconciliation_status=row["reconciliation_status"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        deleted_at=row["deleted_at"],
        category_name=row["category_name"] or "",
    )


def business_workspace_id(database_path: Path = DATABASE_PATH) -> str:
    """The ID of the open business workspace. Raises CashFlowError for any other database.

    A workspace of another account, or one that does not exist, is
    refused before this (WorkspaceAccessError, document_store.py).
    """
    workspace_id = workspace_id_of(database_path)
    if not workspace_id:
        raise CashFlowError({"": NOT_BUSINESS})
    return workspace_id


def _log(connection: database.Connection, transaction_id: int, changes: list[Change]) -> None:
    connection.executemany(
        """
        INSERT INTO cash_flow_changes (transaction_id, changed_at, change, old_value, new_value, note)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (transaction_id, change.changed_at, change.change, change.old_value, change.new_value, change.note)
            for change in changes
        ],
    )


def _note(note: str) -> str:
    cleaned = _one_line(note)
    if len(cleaned) > LONGEST_NOTE:
        raise CashFlowError({"note": TEXT_TOO_LONG})
    return cleaned


def _summary(values: dict[str, str]) -> str:
    """One line of the history that says what was entered."""
    return f"{values['transaction_date']} {values['transaction_type']} {values['amount']} {values['currency']}"


def add_transaction(
    entries: dict[str, object],
    note: str = "",
    database_path: Path = DATABASE_PATH,
    *,
    source: str = MANUAL,
    kept_category: str = "",
) -> Transaction:
    """Save a transaction a person entered and return it.

    entries holds the values by field name (FIELDS). Raises CashFlowError,
    and saves nothing, if any of them is not well-formed, or if the open
    workspace is not a business workspace. source says where the entry
    comes from; kept_category is a category that may be archived, for a
    planned entry that had it before.
    """
    workspace_id = business_workspace_id(database_path)
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        transaction_id = insert_transaction(connection, workspace_id, entries, note, source, kept_category)
    saved = get_transaction(transaction_id, database_path)
    assert saved is not None
    return saved


def insert_transaction(
    connection: database.Connection,
    workspace_id: str,
    entries: dict[str, object],
    note: str = "",
    source: str = MANUAL,
    kept_category: str = "",
) -> int:
    """Check and write a transaction with its first line of history, in a database transaction of the caller.

    For a caller that writes more in the same database transaction, so
    that either everything is saved or nothing. Raises CashFlowError.
    """
    if source not in SOURCE_LABELS:
        raise ValueError(f"A transaction has no source {source}.")
    now = _now()
    values = cleaned_entries(entries, connection, kept_category)
    cleaned_note = _note(note)
    cursor = connection.execute(
        f"""
        INSERT INTO cash_flow_transactions (
            workspace_id, {", ".join(FIELDS)}, source, created_at, updated_at
        ) VALUES (?, {", ".join("?" for _ in FIELDS)}, ?, ?, ?)
        """,
        (workspace_id, *(values[name] for name in FIELDS), source, now, now),
    )
    transaction_id = cursor.lastrowid
    assert transaction_id is not None
    _log(connection, transaction_id, [Change(now, CREATED, "", _summary(values), cleaned_note)])
    return transaction_id


def settled_by(connection: database.Connection, transaction_id: int) -> Decimal:
    """How much of a transaction pays invoices, by the payments that are not reversed (invoice_payments.py)."""
    rows = connection.execute(
        """
        SELECT settlements.amount FROM invoice_settlements AS settlements
        JOIN invoices ON invoices.document_id = settlements.invoice_id
        WHERE settlements.transaction_id = ? AND settlements.reversed_at IS NULL
        """,
        (transaction_id,),
    ).fetchall()
    return sum((Decimal(row[0]) for row in rows), Decimal(0))


def get_transaction(transaction_id: int, database_path: Path = DATABASE_PATH) -> Transaction | None:
    """A transaction of the open workspace, deleted or not; None if it has none with this ID."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(f"{SELECT} WHERE cash.transaction_id = ?", (transaction_id,)).fetchone()
    return record(row) if row else None


def _existing(transaction_id: int, database_path: Path) -> Transaction:
    business_workspace_id(database_path)
    found = get_transaction(transaction_id, database_path)
    if found is None:
        raise CashFlowError({"": NOT_SAVED})
    return found


def update_transaction(
    transaction_id: int,
    entries: dict[str, object],
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> list[str]:
    """Save what a person changed; return the names of the fields that changed.

    entries holds only the fields to change. The transaction as it would
    be afterwards is checked as a whole, so a new type with a category of
    the old one is refused. Raises CashFlowError and saves nothing if it
    is not well-formed, is deleted, or is not in this workspace.
    """
    before = _existing(transaction_id, database_path)
    if before.deleted:
        raise CashFlowError({"": IS_DELETED})
    unknown = [name for name in entries if name not in FIELDS]
    if unknown:
        raise ValueError(f"A transaction has no field {unknown[0]}.")
    merged: dict[str, object] = {name: before.stored(name) for name in FIELDS} | dict(entries)
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        values = cleaned_entries(merged, connection, before.category)
        changed = [name for name in FIELDS if values[name] != before.stored(name)]
        if not changed:
            return []
        # What pays an invoice keeps its type and currency, and pays at least what it pays.
        settled = settled_by(connection, transaction_id)
        if settled and ({"transaction_type", "currency"} & set(changed) or Decimal(values["amount"]) < settled):
            raise CashFlowError({"": PAYS_INVOICE})
        cleaned_note = _note(note)
        assignments = ", ".join(f"{name} = ?" for name in changed)
        connection.execute(
            f"UPDATE cash_flow_transactions SET {assignments}, updated_at = ? WHERE transaction_id = ?",
            (*(values[name] for name in changed), now, transaction_id),
        )
        _log(
            connection,
            transaction_id,
            [Change(now, name, before.stored(name), values[name], cleaned_note) for name in changed],
        )
    return changed


def _set_deleted(transaction_id: int, deleted: bool, note: str, database_path: Path) -> None:
    before = _existing(transaction_id, database_path)
    if before.deleted == deleted:
        raise CashFlowError({"": IS_DELETED if deleted else NOT_DELETED})
    now = _now()
    with closing(_connect(database_path)) as connection, connection:
        if deleted and settled_by(connection, transaction_id):
            raise CashFlowError({"": PAYS_INVOICE})
        connection.execute(
            "UPDATE cash_flow_transactions SET deleted_at = ?, updated_at = ? WHERE transaction_id = ?",
            (now if deleted else None, now, transaction_id),
        )
        _log(connection, transaction_id, [Change(now, DELETED if deleted else RESTORED, "", "", _note(note))])


def delete_transaction(transaction_id: int, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Take a transaction out of every list and sum. Its row and its history stay, and it can be restored."""
    _set_deleted(transaction_id, True, note, database_path)


def restore_transaction(transaction_id: int, note: str = "", database_path: Path = DATABASE_PATH) -> None:
    """Make a deleted transaction count again."""
    _set_deleted(transaction_id, False, note, database_path)


def transaction_history(transaction_id: int, database_path: Path = DATABASE_PATH) -> list[Change]:
    """Everything that was done with a transaction, the latest first."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT changed_at, change, old_value, new_value, note FROM cash_flow_changes
            WHERE transaction_id = ? ORDER BY change_id DESC
            """,
            (transaction_id,),
        ).fetchall()
    return [Change(row[0], row[1], row[2], row[3], row[4]) for row in rows]


def _balance(row: tuple) -> OpeningBalance:
    return OpeningBalance(row[0], row[1], date.fromisoformat(row[2]), Decimal(row[3]), row[4], row[5])


def opening_balance_history(database_path: Path = DATABASE_PATH) -> list[OpeningBalance]:
    """Every opening balance that was saved, the latest first; the first one is the one that counts."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT version, saved_at, balance_date, amount, currency, note
            FROM cash_flow_opening_balances ORDER BY version DESC
            """
        ).fetchall()
    return [_balance(row) for row in rows]


def opening_balance(database_path: Path = DATABASE_PATH) -> OpeningBalance | None:
    """The opening balance that counts; None while none was set."""
    return next(iter(opening_balance_history(database_path)), None)


def set_opening_balance(
    balance_date: object,
    amount: object,
    currency: object = DEFAULT_CURRENCY,
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> OpeningBalance:
    """Save what the business had at the start of a day. The balances before stay as the history.

    The amount may be 0 or below 0. Raises CashFlowError for an entry
    that is not well-formed, and saves nothing then.
    """
    business_workspace_id(database_path)
    problems: dict[str, str] = {}
    day = ""
    try:
        day = clean_date(balance_date)
    except CashFlowError:
        problems["balance_date"] = BAD_DATE
    value: Decimal | None = None
    if isinstance(amount, Decimal):
        value = amount if amount.is_finite() and amount == amount.quantize(CENT) else None
    elif not isinstance(amount, bool | float):
        value = parse_amount(str(amount))
    if value is None:
        problems["amount"] = BAD_OPENING_AMOUNT
    elif abs(value) > LARGEST_AMOUNT:
        problems["amount"] = AMOUNT_TOO_LARGE
    code = ""
    try:
        code = clean_currency(currency)
    except CashFlowError as error:
        problems.update(error.problems)
    if problems:
        raise CashFlowError(problems)
    assert value is not None
    cleaned_note = _note(note)
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO cash_flow_opening_balances (saved_at, balance_date, amount, currency, note)
            VALUES (?, ?, ?, ?, ?)
            """,
            (_now(), day, str(value.quantize(CENT)), code, cleaned_note),
        )
    saved = opening_balance(database_path)
    assert saved is not None
    return saved
