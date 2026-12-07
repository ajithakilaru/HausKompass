"""Read the cash flow of a business workspace: filter, sort, page, and add up.

Everything is counted and added up in code with decimal numbers from the
transactions of the open workspace (cash_flow.py). Nothing here asks the
AI model anything, and nothing here writes.

How the types count, in every sum of this file:

- Operating income and operating expense make the operating result.
- Owner contributions, private withdrawals, loan receipts, and loan
  repayments change the balance and are listed apart. They are not
  income and not expenses.
- Internal transfers between accounts of the same business are counted
  as transfers only: they change neither the result nor the balance.

Amounts in different currencies are never added to each other.
"""

from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from document_assistant.cash_flow import (
    ACCOUNT_LABELS,
    DEPOSIT_REFUND,
    INTERNAL_TRANSFER,
    LOAN_RECEIPT,
    LOAN_REPAYMENT,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    OWNER_CONTRIBUTION,
    PRIVATE_WITHDRAWAL,
    SECURITY_DEPOSIT,
    SELECT,
    SIGNS,
    Transaction,
    record,
)
from document_assistant.cash_flow_opening import OpeningBalance, opening_balance
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database

DEFAULT_PAGE_SIZE = 25
LARGEST_PAGE_SIZE = 200

# What a list can be sorted by. In English; translated where they are shown.
SORT_LABELS = {
    "transaction_date": "Date",
    "amount": "Amount",
    "transaction_type": "Type",
    "category": "Category",
    "counterparty": "Counterparty",
    "created_at": "Entered",
}
DEFAULT_SORT = "transaction_date"


@dataclass(frozen=True)
class Filter:
    """Which transactions are wanted; a part that is left out narrows nothing."""

    date_from: date | None = None
    date_to: date | None = None
    types: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    payment_methods: tuple[str, ...] = ()
    reconciliation_status: str = ""
    currency: str = ""
    amount_from: Decimal | None = None
    amount_to: Decimal | None = None
    # Found in the description or the counterparty, whatever the case.
    text: str = ""
    document_id: str = ""
    invoice_id: str = ""
    # Deleted transactions are left out unless asked for.
    include_deleted: bool = False
    only_deleted: bool = False


@dataclass(frozen=True)
class Page:
    items: tuple[Transaction, ...]
    # How many transactions fit the filter, on all pages.
    total: int
    # The page that is shown, from 1; a page past the last one is the last one.
    page: int
    page_size: int

    @property
    def pages(self) -> int:
        return max(1, -(-self.total // self.page_size))


def _where(wanted: Filter) -> tuple[str, list[str]]:
    clauses: list[str] = []
    values: list[str] = []

    def among(column: str, options: Sequence[str]) -> None:
        if options:
            clauses.append(f"cash.{column} IN ({', '.join('?' for _ in options)})")
            values.extend(options)

    if wanted.only_deleted:
        clauses.append("cash.deleted_at IS NOT NULL")
    elif not wanted.include_deleted:
        clauses.append("cash.deleted_at IS NULL")
    if wanted.date_from:
        clauses.append("cash.transaction_date >= ?")
        values.append(wanted.date_from.isoformat())
    if wanted.date_to:
        clauses.append("cash.transaction_date <= ?")
        values.append(wanted.date_to.isoformat())
    among("transaction_type", wanted.types)
    among("category", wanted.categories)
    among("payment_method", wanted.payment_methods)
    for column, value in (
        ("reconciliation_status", wanted.reconciliation_status),
        ("currency", wanted.currency.upper()),
        ("document_id", wanted.document_id),
        ("invoice_id", wanted.invoice_id),
    ):
        if value:
            clauses.append(f"cash.{column} = ?")
            values.append(value)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), values


def find_transactions(wanted: Filter | None = None, database_path: Path = DATABASE_PATH) -> list[Transaction]:
    """Every transaction of the open workspace that fits the filter, the latest day first.

    Amounts are compared as decimal numbers and the text is looked for
    here, not in the database, so both are exact for every entry.
    """
    wanted = wanted or Filter()
    initialize_database(database_path)
    where, values = _where(wanted)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"{SELECT}{where} ORDER BY cash.transaction_date DESC, cash.transaction_id DESC", values
        ).fetchall()
    found = [record(row) for row in rows]
    text = wanted.text.strip().casefold()
    return [
        transaction
        for transaction in found
        if (wanted.amount_from is None or transaction.amount >= wanted.amount_from)
        and (wanted.amount_to is None or transaction.amount <= wanted.amount_to)
        and (not text or text in f"{transaction.description}\n{transaction.counterparty}".casefold())
    ]


def sort_transactions(
    transactions: Sequence[Transaction], sort_by: str = DEFAULT_SORT, descending: bool = True
) -> list[Transaction]:
    """The transactions in order; equal ones stay in the order they were entered, the latest first."""
    if sort_by not in SORT_LABELS:
        raise ValueError(f"Transactions cannot be sorted by {sort_by}.")

    def key(transaction: Transaction) -> object:
        value = getattr(transaction, sort_by)
        return value.casefold() if isinstance(value, str) else value

    # Sorting is stable: the second sort keeps the order of the first among equal ones.
    by_entry = sorted(transactions, key=lambda transaction: transaction.transaction_id, reverse=True)
    return sorted(by_entry, key=key, reverse=descending)  # type: ignore[arg-type]


def list_transactions(
    wanted: Filter | None = None,
    sort_by: str = DEFAULT_SORT,
    descending: bool = True,
    page: int = 1,
    page_size: int = DEFAULT_PAGE_SIZE,
    database_path: Path = DATABASE_PATH,
) -> Page:
    """One page of the transactions that fit the filter, in the order asked for."""
    if not isinstance(page_size, int) or not 1 <= page_size <= LARGEST_PAGE_SIZE:
        raise ValueError(f"A page holds 1 to {LARGEST_PAGE_SIZE} transactions.")
    found = sort_transactions(find_transactions(wanted, database_path), sort_by, descending)
    shown = Page((), len(found), 1, page_size)
    number = min(max(int(page), 1), shown.pages)
    start = (number - 1) * page_size
    return Page(tuple(found[start : start + page_size]), len(found), number, page_size)


@dataclass(frozen=True)
class Totals:
    """The sums of one currency."""

    currency: str
    operating_income: Decimal = Decimal(0)
    operating_expense: Decimal = Decimal(0)
    owner_contributions: Decimal = Decimal(0)
    private_withdrawals: Decimal = Decimal(0)
    loan_receipts: Decimal = Decimal(0)
    loan_repayments: Decimal = Decimal(0)
    # Moved between the business's own accounts: in no other sum.
    internal_transfers: Decimal = Decimal(0)
    # Deposits paid and returned (a Mietkaution): the balance changes, the operating result does not.
    deposits_paid: Decimal = Decimal(0)
    deposits_returned: Decimal = Decimal(0)
    count: int = 0
    by_category: dict[str, Decimal] = field(default_factory=dict)

    @property
    def operating_result(self) -> Decimal:
        """What the business earned less what it spent. No contribution, withdrawal, loan, deposit, or transfer."""
        return self.operating_income - self.operating_expense

    @property
    def net_change(self) -> Decimal:
        """What the transactions did to the balance; transfers do nothing to it."""
        return (
            self.operating_result
            + self.owner_contributions
            - self.private_withdrawals
            + self.loan_receipts
            - self.loan_repayments
            - self.deposits_paid
            + self.deposits_returned
        )


_SUM_OF = {
    OPERATING_INCOME: "operating_income",
    OPERATING_EXPENSE: "operating_expense",
    OWNER_CONTRIBUTION: "owner_contributions",
    PRIVATE_WITHDRAWAL: "private_withdrawals",
    LOAN_RECEIPT: "loan_receipts",
    LOAN_REPAYMENT: "loan_repayments",
    INTERNAL_TRANSFER: "internal_transfers",
    SECURITY_DEPOSIT: "deposits_paid",
    DEPOSIT_REFUND: "deposits_returned",
}


def totals(transactions: Sequence[Transaction]) -> dict[str, Totals]:
    """The sums of the transactions by currency. Deleted transactions are left out."""
    sums: dict[str, dict[str, Decimal]] = {}
    counts: dict[str, int] = {}
    categories: dict[str, dict[str, Decimal]] = {}
    for transaction in transactions:
        if transaction.deleted:
            continue
        name = _SUM_OF[transaction.transaction_type]
        of_currency = sums.setdefault(transaction.currency, {})
        of_currency[name] = of_currency.get(name, Decimal(0)) + transaction.amount
        counts[transaction.currency] = counts.get(transaction.currency, 0) + 1
        if transaction.category:
            by_category = categories.setdefault(transaction.currency, {})
            by_category[transaction.category] = by_category.get(transaction.category, Decimal(0)) + transaction.amount
    return {
        currency: Totals(currency, count=counts[currency], by_category=categories.get(currency, {}), **found)
        for currency, found in sorted(sums.items())
    }


@dataclass(frozen=True)
class Balance:
    """The opening balance with the transactions since, in its currency."""

    opening: OpeningBalance
    # The last day that is counted.
    on: date
    net_change: Decimal
    # Transactions of this currency before the day of the opening balance: already in it, so not added.
    before_opening: int

    @property
    def amount(self) -> Decimal:
        return self.opening.amount + self.net_change


def balance_on(on: date, database_path: Path = DATABASE_PATH, account: str = "") -> Balance | None:
    """What the business has at the end of a day; None while no opening balance was set.

    Counted are the transactions in the currency of the opening balance
    from its day up to the day asked for. Of all accounts together, an
    internal transfer adds nothing: the money stays in the business. Of
    one account (BANK_ACCOUNT, CASH_BOX), only its transactions count, and
    a transfer adds or takes away by its direction (Transaction.signed_in).
    """
    opening = opening_balance(database_path, account)
    if opening is None:
        return None
    found = find_transactions(Filter(date_to=on, currency=opening.currency), database_path)
    if account:
        found = [transaction for transaction in found if transaction.account_of == account]
    counted = [transaction for transaction in found if transaction.transaction_date >= opening.balance_date]
    change = sum(
        (
            transaction.signed_in(account) if account else transaction.amount * SIGNS[transaction.transaction_type]
            for transaction in counted
        ),
        Decimal(0),
    )
    return Balance(opening, on, change, len(found) - len(counted))


def account_balances(on: date, database_path: Path = DATABASE_PATH) -> dict[str, Balance]:
    """The balance of each account that has an opening balance of its own, by account."""
    found = {account: balance_on(on, database_path, account) for account in ACCOUNT_LABELS}
    return {account: balance for account, balance in found.items() if balance is not None}


def transfers_without_direction(transactions: Sequence[Transaction]) -> int:
    """How many internal transfers do not say whether they went into their account or out of it."""
    return sum(
        1
        for transaction in transactions
        if transaction.transaction_type == INTERNAL_TRANSFER and not transaction.transfer_direction
    )
