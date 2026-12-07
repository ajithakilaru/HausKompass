"""The opening balance of the cash flow: what the business had at the start of a day.

Transactions from that day on are added to it (cash_flow_queries.balance_on);
earlier ones are taken to be in it already. It is kept for all accounts
together, or for the bank account or the cash box alone (cash_flow.ACCOUNT_LABELS).
Each time it is set, a new version is saved, and the versions before stay
as its history.
"""

from contextlib import closing
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

from document_assistant.cash_flow import (
    ACCOUNT_LABELS,
    AMOUNT_TOO_LARGE,
    BAD_CHOICE,
    BAD_DATE,
    BAD_OPENING_AMOUNT,
    CENT,
    DEFAULT_CURRENCY,
    LARGEST_AMOUNT,
    CashFlowError,
    _note,
    _now,
    business_workspace_id,
    clean_currency,
    clean_date,
    parse_amount,
)
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database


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
    # The account it is the balance of; empty for all accounts together.
    account: str = ""


def _balance(row: tuple) -> OpeningBalance:
    return OpeningBalance(row[0], row[1], date.fromisoformat(row[2]), Decimal(row[3]), row[4], row[5], row[6])


def opening_balance_history(database_path: Path = DATABASE_PATH) -> list[OpeningBalance]:
    """Every opening balance that was saved, the latest first; the first one is the one that counts."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT version, saved_at, balance_date, amount, currency, note, account
            FROM cash_flow_opening_balances ORDER BY version DESC
            """
        ).fetchall()
    return [_balance(row) for row in rows]


def opening_balance(database_path: Path = DATABASE_PATH, account: str = "") -> OpeningBalance | None:
    """The opening balance that counts, of all accounts together or of one; None while none was set."""
    return next((found for found in opening_balance_history(database_path) if found.account == account), None)


def set_opening_balance(
    balance_date: object,
    amount: object,
    currency: object = DEFAULT_CURRENCY,
    note: str = "",
    database_path: Path = DATABASE_PATH,
    account: str = "",
) -> OpeningBalance:
    """Save what the business had at the start of a day. The balances before stay as the history.

    account is BANK_ACCOUNT or CASH_BOX for the balance of one account, or
    empty for all accounts together.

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
    if account and account not in ACCOUNT_LABELS:
        problems["account"] = BAD_CHOICE
    if problems:
        raise CashFlowError(problems)
    assert value is not None
    cleaned_note = _note(note)
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO cash_flow_opening_balances (saved_at, balance_date, amount, currency, note, account)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (_now(), day, str(value.quantize(CENT)), code, cleaned_note, account),
        )
    saved = opening_balance(database_path, account)
    assert saved is not None
    return saved
