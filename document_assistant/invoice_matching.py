"""Which saved transactions of the cash flow may pay which open invoices: suggestions a person confirms.

Bookings that come in by import (a bank export, a bank statement, or a
cash report) are saved as transactions without a link to the invoices
they pay. This module finds the likely links, in code and without a
model, so the person can confirm them on the Invoices page; nothing is
linked by itself (invoice_payments.record_payment does that, once
confirmed).

A transaction may pay an invoice when it goes the right way (money out
for a payable, in for a receivable), is in the currency of the invoice,
still has an amount that pays no invoice, and it does not pay this
invoice already; and either

- its text or counterparty names the number or the payment reference of
  the invoice (NAMED), or it was entered for this invoice; or
- it names neither, but its counterparty is the party of the invoice and
  its amount is exactly what is open, not before the invoice date, and
  no other transaction or invoice fits the same way (SAME_PARTY).

What a match pays is what is open on the invoice or what is left of the
transaction, whichever is less: a part payment pays a part. Each
transaction and each invoice is used up once, the named matches first.
"""

import re
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

from document_assistant.cash_flow import Transaction, settled_by
from document_assistant.cash_flow_queries import Filter, find_transactions
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database
from document_assistant.invoice_payments import MATCH_DAYS, PAYMENT, TYPE_OF_ROLE, list_settlements
from document_assistant.invoices import Invoice

NAMED = "named"
SAME_PARTY = "same_party"
# In English; translated where they are shown.
REASON_LABELS = {
    NAMED: "The booking names the invoice number.",
    SAME_PARTY: "Same customer or supplier, and exactly the open amount.",
}
# A number shorter than this, or without a digit, is too common to tell an invoice.
SHORTEST_NUMBER = 4
_TOKEN = re.compile(r"[0-9A-Za-z](?:[0-9A-Za-z./\-_]*[0-9A-Za-z])?")
# Words of a company's legal form, left out when two names are compared.
_LEGAL_FORMS = {"gmbh", "ag", "kg", "ug", "ohg", "gbr", "eg", "ev", "e.v.", "e.k.", "co", "mbh", "haftungsbeschränkt"}


@dataclass(frozen=True)
class OpenInvoice:
    """An invoice or credit note with what is still open on it, and its other party."""

    invoice: Invoice
    open: Decimal
    party: str


@dataclass(frozen=True)
class PaymentMatch:
    invoice: Invoice
    transaction: Transaction
    # What the transaction would pay of the invoice.
    amount: Decimal
    # NAMED or SAME_PARTY.
    reason: str

    @property
    def key(self) -> str:
        return f"{self.transaction.transaction_id}:{self.invoice.document_id}"


def _code(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", text.upper())


def _codes(text: str) -> set[str]:
    """Every word of a text that could be a number, without its separators: "RE NF-2026-10482" has NF202610482."""
    return {_code(token) for token in _TOKEN.findall(text)}


def _numbers(invoice: Invoice) -> set[str]:
    found = {_code(invoice.value(name)) for name in ("number", "payment_reference")}
    return {code for code in found if len(code) >= SHORTEST_NUMBER and any(char.isdigit() for char in code)}


def _name(text: str) -> str:
    words = re.sub(r"[^\w.&]+", " ", text.casefold()).split()
    return " ".join(word for word in words if word not in _LEGAL_FORMS)


def _same_party(party: str, transaction: Transaction) -> bool:
    wanted = _name(party)
    if len(wanted) < SHORTEST_NUMBER:
        return False
    other = _name(transaction.counterparty)
    return bool(other) and (wanted == other or wanted in other or (len(other) >= SHORTEST_NUMBER and other in wanted))


def _not_before(invoice: Invoice, transaction: Transaction) -> bool:
    """The transaction is not from before the invoice was written (a few days allowed for its date)."""
    written = invoice.day("invoice_date")
    return written is None or transaction.transaction_date >= written - timedelta(days=MATCH_DAYS)


def _fits(item: OpenInvoice, transaction: Transaction) -> bool:
    """The transaction goes the way of the invoice, in its currency."""
    role = item.invoice.role
    return (
        role in TYPE_OF_ROLE
        and transaction.transaction_type == TYPE_OF_ROLE[role]
        and transaction.currency == item.invoice.currency
        and not transaction.deleted
    )


def payment_matches(
    open_invoices: Sequence[OpenInvoice],
    transactions: Sequence[Transaction],
    left: Mapping[int, Decimal],
    linked: set[tuple[int, str]] | frozenset[tuple[int, str]] = frozenset(),
) -> list[PaymentMatch]:
    """The transactions that may pay the open invoices (see the module's description), the earliest first.

    left is what of each transaction pays no invoice yet, by its ID;
    linked holds the (transaction ID, invoice ID) pairs already paid.
    """
    still_open = {item.invoice.document_id: item.open for item in open_invoices if item.open > 0}
    still_left = {
        transaction.transaction_id: left.get(transaction.transaction_id, transaction.amount)
        for transaction in transactions
    }
    candidates = [item for item in open_invoices if item.invoice.document_id in still_open]
    ordered = sorted(transactions, key=lambda transaction: (transaction.transaction_date, transaction.transaction_id))
    found: list[PaymentMatch] = []

    def take(item: OpenInvoice, transaction: Transaction, reason: str) -> None:
        invoice_id, transaction_id = item.invoice.document_id, transaction.transaction_id
        amount = min(still_open[invoice_id], still_left[transaction_id])
        if amount <= 0:
            return
        found.append(PaymentMatch(item.invoice, transaction, amount, reason))
        still_open[invoice_id] -= amount
        still_left[transaction_id] -= amount

    for transaction in ordered:
        codes = _codes(f"{transaction.description} {transaction.counterparty}")
        for item in candidates:
            named = transaction.invoice_id == item.invoice.document_id or bool(_numbers(item.invoice) & codes)
            if (
                named
                and _fits(item, transaction)
                and (transaction.transaction_id, item.invoice.document_id) not in linked
            ):
                take(item, transaction, NAMED)
    # By party and amount: only where one transaction and one invoice fit each other and nothing else.
    pairs = [
        (item, transaction)
        for item in candidates
        for transaction in ordered
        if still_open[item.invoice.document_id] > 0
        and still_left[transaction.transaction_id] == still_open[item.invoice.document_id]
        and _fits(item, transaction)
        and (transaction.transaction_id, item.invoice.document_id) not in linked
        and _same_party(item.party, transaction)
        and _not_before(item.invoice, transaction)
    ]
    for item, transaction in pairs:
        if (
            sum(1 for other, _ in pairs if other.invoice.document_id == item.invoice.document_id) == 1
            and sum(1 for _, other in pairs if other.transaction_id == transaction.transaction_id) == 1
        ):
            take(item, transaction, SAME_PARTY)
    return sorted(found, key=lambda match: (match.transaction.transaction_date, match.transaction.transaction_id))


def find_payment_matches(
    open_invoices: Sequence[OpenInvoice], database_path: Path = DATABASE_PATH
) -> list[PaymentMatch]:
    """payment_matches for the saved transactions of the open workspace."""
    if not any(item.open > 0 for item in open_invoices):
        return []
    initialize_database(database_path)
    transactions = find_transactions(Filter(types=tuple(TYPE_OF_ROLE.values())), database_path)
    with closing(_connect(database_path)) as connection:
        left = {
            transaction.transaction_id: transaction.amount - settled_by(connection, transaction.transaction_id)
            for transaction in transactions
        }
    linked = {
        (settlement.transaction_id, settlement.invoice_id)
        for settlement in list_settlements(include_reversed=False, database_path=database_path)
        if settlement.kind == PAYMENT and settlement.transaction_id is not None
    }
    return payment_matches(open_invoices, transactions, left, linked)
