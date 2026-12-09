"""Payments of invoices: the link between the Invoices page and the cash flow.

An invoice of the inbox (invoices.py) is a payable when the business owes
it and a receivable when it is owed: an incoming invoice is a payable, an
outgoing one a receivable, and a credit note the other way round. Reading
an invoice changes nothing in the cash flow. The rules kept here, in the
one place that writes payments:

- Nothing is paid by itself. A payment is saved only when a person
  confirms the amount and the day; then it is linked to a transaction of
  the cash flow. That transaction is either one the person entered before
  (matched) or one entered here for the payment. It counts once in the
  cash flow, whatever number of invoices it pays.
- Before a new transaction is entered, the transactions already entered
  that may be this payment are looked for. If there is one, a new
  transaction is entered only when the person says so (create_new).
- A payment can be a part of the invoice. One transaction can pay several
  invoices, when the person splits it (record_split_payment). A payment
  is never more than what is open on the invoice, nor more than what is
  left of the transaction.
- One transaction pays one invoice once; the database refuses a second
  link while the first is not reversed.
- A credit note can be set off against an invoice of the same direction:
  that settles a part of both, and no money moves. Money that comes back
  for a credit note is a payment of the credit note, as any other.
- The payment status of an invoice follows its payments: partially paid
  while a part is open, paid when nothing is. Every payment, setting
  off, and reversal is a line of the invoice's history and of the
  transaction's history.
- Reversing a payment keeps its row. The transaction entered for it is
  deleted (soft, it can be seen and restored in the cash flow); a
  transaction the person had entered before stays and is only no longer
  linked.

Amounts are decimal numbers with two places, never floats. Everything is
in the database of the open business workspace, so nothing here reaches
another workspace or another account.
"""

from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from document_assistant import database
from document_assistant.business_documents import OUTGOING
from document_assistant.cash_flow import (
    BAD_DATE,
    DELETED,
    INVOICE_PAYMENT,
    IS_DELETED,
    LINKED,
    NO_SUCH_INVOICE,
    NOT_SAVED,
    OPERATING_EXPENSE,
    OPERATING_INCOME,
    SELECT,
    TEXT_TOO_LONG,
    UNLINKED,
    CashFlowError,
    Change,
    Transaction,
    business_workspace_id,
    clean_amount,
    clean_date,
    get_transaction,
    insert_transaction,
    record,
    settled_by,
)
from document_assistant.cash_flow import _log as log_transaction
from document_assistant.document_store import DATABASE_PATH, _connect, initialize_database, write_transaction
from document_assistant.invoices import (
    CREDIT_NOTE,
    INVOICE,
    NEEDS_CONFIRMATION,
    NO_STATUS_FOR_REMINDER,
    OPEN,
    PAID,
    PAID_AMOUNT,
    PARTLY_PAID,
    PAYABLE,
    PAYMENT_STATUS,
    RECEIVABLE,
    REMINDER,
    Invoice,
    get_invoice,
)

CENT = Decimal("0.01")
PAYMENT = "payment"
CREDIT = "credit"
# A transaction this many days before or after the payment day may be the payment.
MATCH_DAYS = 7

# What a payment of an invoice is in the cash flow.
TYPE_OF_ROLE = {PAYABLE: OPERATING_EXPENSE, RECEIVABLE: OPERATING_INCOME}


def default_category(invoice: Invoice) -> str:
    """The category a transaction entered for a payment gets, unless the person chooses another."""
    if invoice.role == RECEIVABLE:
        # Money that comes back for a supplier's credit note is not revenue from a service.
        return "other_income" if invoice.kind == CREDIT_NOTE else "services"
    return "other_expense"


# What the history of an invoice calls a line about a payment. In English; translated where it is shown.
SETTLED = "settled"
SET_OFF = "set_off"
REVERSED = "reversed"
SETTLEMENT_LABELS = {SETTLED: "Payment recorded", SET_OFF: "Credit note set off", REVERSED: "Payment reversed"}

# What can be wrong. In English; translated where it is shown.
NO_DIRECTION = "First set whether this invoice came in or went out."
NO_TOTAL = "This invoice has no total. Correct its values first."
MORE_THAN_OPEN = "The amount is more than what is still open on this invoice."
NOTHING_OPEN = "Nothing is open on this invoice."
WRONG_WAY = "This transaction goes the other way: it does not fit this invoice."
OTHER_CURRENCY = "This transaction is in another currency than the invoice."
NOT_ENOUGH_LEFT = "Not enough of this transaction is left: it already pays other invoices."
ALREADY_LINKED = "This transaction is already linked to this invoice."
MATCH_FIRST = "A transaction that may be this payment is already entered. Link it, or enter a new one on purpose."
SAME_PAYMENT = "The same payment of this invoice is already recorded."
MIXED_INVOICES = "Only invoices of the same kind of payment and currency can share one transaction."
TWICE_IN_SPLIT = "An invoice is named twice in this payment."
NO_PARTS = "Name at least one invoice and amount."
NOT_A_CREDIT_NOTE = "Choose a credit note to set off."
NOT_AN_INVOICE = "A credit note is set off against an invoice."
OTHER_DIRECTION = "The credit note and the invoice must both be incoming or both be outgoing."
CREDIT_EXCEEDS = "The amount is more than what is still open on the credit note."
ALREADY_SET_OFF = "This credit note is already set off against this invoice."
NO_SUCH_SETTLEMENT = "This payment is no longer saved."
ALREADY_REVERSED = "This payment is already reversed."
REASON_NEEDED = "Say why the payment is reversed."
PAYMENT_PROBLEMS = (
    NO_DIRECTION,
    NO_TOTAL,
    MORE_THAN_OPEN,
    NOTHING_OPEN,
    WRONG_WAY,
    OTHER_CURRENCY,
    NOT_ENOUGH_LEFT,
    ALREADY_LINKED,
    MATCH_FIRST,
    SAME_PAYMENT,
    MIXED_INVOICES,
    TWICE_IN_SPLIT,
    NO_PARTS,
    NOT_A_CREDIT_NOTE,
    NOT_AN_INVOICE,
    OTHER_DIRECTION,
    CREDIT_EXCEEDS,
    ALREADY_SET_OFF,
    NO_SUCH_SETTLEMENT,
    ALREADY_REVERSED,
    REASON_NEEDED,
)


@dataclass(frozen=True)
class Settlement:
    settlement_id: int
    # The invoice or credit note that is settled.
    invoice_id: str
    # PAYMENT (money moved: transaction_id) or CREDIT (a credit note set off: credit_note_id).
    kind: str
    transaction_id: int | None
    credit_note_id: str
    amount: Decimal
    currency: str
    settled_on: date
    # Whether the transaction was entered for this payment, not before it.
    created_transaction: bool
    note: str
    created_at: str
    reversed_at: str | None = None
    reversal_note: str = ""

    @property
    def reversed(self) -> bool:
        return self.reversed_at is not None


@dataclass(frozen=True)
class Balance:
    """What an invoice or a credit note is to be paid, what was paid, and what is open; all positive."""

    invoice_id: str
    role: str
    currency: str
    # None while the invoice has no total.
    total: Decimal | None
    # Money that moved for it; and credit notes set off against it, or for a credit note,
    # the invoices it was set off against.
    paid: Decimal
    credited: Decimal

    @property
    def settled(self) -> Decimal:
        return self.paid + self.credited

    @property
    def outstanding(self) -> Decimal | None:
        return None if self.total is None else self.total - self.settled


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _settlement(row: database.Row) -> Settlement:
    return Settlement(
        settlement_id=row["settlement_id"],
        invoice_id=row["invoice_id"],
        kind=row["kind"],
        transaction_id=row["transaction_id"],
        credit_note_id=row["credit_note_id"],
        amount=Decimal(row["amount"]),
        currency=row["currency"],
        settled_on=date.fromisoformat(row["settled_on"]),
        created_transaction=bool(row["created_transaction"]),
        note=row["note"],
        created_at=row["created_at"],
        reversed_at=row["reversed_at"],
        reversal_note=row["reversal_note"],
    )


def list_settlements(
    invoice_id: str = "",
    transaction_id: int | None = None,
    include_reversed: bool = True,
    database_path: Path = DATABASE_PATH,
) -> list[Settlement]:
    """The payments and settings off of an invoice, also as the credit note, or of a transaction; latest first."""
    initialize_database(database_path)
    clauses: list[str] = []
    values: list[object] = []
    if invoice_id:
        clauses.append("(invoice_id = ? OR credit_note_id = ?)")
        values += [invoice_id, invoice_id]
    if transaction_id is not None:
        clauses.append("transaction_id = ?")
        values.append(transaction_id)
    if not include_reversed:
        clauses.append("reversed_at IS NULL")
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"SELECT * FROM invoice_settlements{where} ORDER BY settlement_id DESC", values
        ).fetchall()
    return [_settlement(row) for row in rows]


def _sums(connection: database.Connection, invoice_id: str) -> tuple[Decimal, Decimal]:
    """(paid, credited) of an invoice or credit note, by what is not reversed."""
    paid = credited = Decimal(0)
    for kind, amount, own in connection.execute(
        """
        SELECT kind, amount, invoice_id = ? FROM invoice_settlements
        WHERE reversed_at IS NULL AND (invoice_id = ? OR credit_note_id = ?)
        """,
        (invoice_id, invoice_id, invoice_id),
    ):
        if kind == PAYMENT and own:
            paid += Decimal(amount)
        elif kind == CREDIT:
            credited += Decimal(amount)
    return paid, credited


def _total(invoice: Invoice) -> Decimal | None:
    total = invoice.total
    return None if total is None else abs(total).quantize(CENT)


def balance_of(invoice: Invoice, database_path: Path = DATABASE_PATH) -> Balance:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        paid, credited = _sums(connection, invoice.document_id)
    return Balance(invoice.document_id, invoice.role, invoice.currency, _total(invoice), paid, credited)


def balances(invoices: Sequence[Invoice], database_path: Path = DATABASE_PATH) -> dict[str, Balance]:
    """The balance of every invoice and credit note given, by document ID."""
    initialize_database(database_path)
    found: dict[str, Balance] = {}
    with closing(_connect(database_path)) as connection:
        for invoice in invoices:
            if invoice.kind != REMINDER:
                paid, credited = _sums(connection, invoice.document_id)
                found[invoice.document_id] = Balance(
                    invoice.document_id, invoice.role, invoice.currency, _total(invoice), paid, credited
                )
    return found


def _payable(invoice: Invoice | None) -> Invoice:
    """An invoice or credit note that can be paid. Raises CashFlowError otherwise."""
    if invoice is None:
        raise CashFlowError({"invoice_id": NO_SUCH_INVOICE})
    if invoice.kind == REMINDER:
        raise CashFlowError({"invoice_id": NO_STATUS_FOR_REMINDER})
    if not invoice.role:
        raise CashFlowError({"invoice_id": NO_DIRECTION})
    if _total(invoice) is None:
        raise CashFlowError({"invoice_id": NO_TOTAL})
    return invoice


def _clean_note(note: str) -> str:
    cleaned = " ".join(str(note).split())
    if len(cleaned) > 200:
        raise CashFlowError({"note": TEXT_TOO_LONG})
    return cleaned


def _day(entry: object) -> str:
    try:
        return clean_date(entry)
    except CashFlowError:
        raise CashFlowError({"paid_on": BAD_DATE}) from None


def _refresh(connection: database.Connection, invoice: Invoice, now: str, note: str) -> None:
    """Set the payment status of an invoice to what its payments say, and note the change in its history."""
    total = _total(invoice)
    assert total is not None
    paid, credited = _sums(connection, invoice.document_id)
    settled = paid + credited
    status, part = invoice.payment_status, invoice.paid_amount
    if settled >= total:
        status, part = PAID, ""
    elif settled > 0:
        status, part = PARTLY_PAID, str(settled)
    elif status in (PAID, PARTLY_PAID):
        # Every payment was reversed: the invoice is owed again.
        status, part = OPEN, ""
    changes = [
        (name, old, new)
        for name, old, new in (
            (PAYMENT_STATUS, invoice.payment_status, status),
            (PAID_AMOUNT, invoice.paid_amount, part),
        )
        if old != new
    ]
    if not changes:
        return
    connection.execute(
        "UPDATE invoices SET payment_status = ?, paid_amount = ?, updated_at = ? WHERE document_id = ?",
        (status, part, now, invoice.document_id),
    )
    connection.executemany(
        """
        INSERT INTO invoice_changes (document_id, changed_at, field, old_value, new_value, note)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [(invoice.document_id, now, name, old, new, note) for name, old, new in changes],
    )


def _log_invoice(connection: database.Connection, invoice_id: str, now: str, what: str, text: str, note: str) -> None:
    connection.execute(
        """
        INSERT INTO invoice_changes (document_id, changed_at, field, old_value, new_value, note)
        VALUES (?, ?, ?, '', ?, ?)
        """,
        (invoice_id, now, what, text, note),
    )


def matching_transactions(
    invoice: Invoice, amount: object, paid_on: object, database_path: Path = DATABASE_PATH
) -> list[Transaction]:
    """Transactions already entered that may be this payment, the closest day first.

    One fits when it goes the right way, is in the currency of the
    invoice, is not deleted, and has enough left that pays no invoice yet;
    and it either names this invoice or has the same amount within
    MATCH_DAYS days of the payment.
    """
    invoice = _payable(invoice)
    wanted = Decimal(clean_amount(amount))
    day = date.fromisoformat(_day(paid_on))
    found = []
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"{SELECT} WHERE cash.deleted_at IS NULL AND cash.transaction_type = ? AND cash.currency = ?",
            (TYPE_OF_ROLE[invoice.role], invoice.currency),
        ).fetchall()
        for transaction in (record(row) for row in rows):
            left = transaction.amount - settled_by(connection, transaction.transaction_id)
            close = abs((transaction.transaction_date - day).days) <= MATCH_DAYS
            if left >= wanted and (
                transaction.invoice_id == invoice.document_id or (transaction.amount == wanted and close)
            ):
                found.append(transaction)
    return sorted(
        found, key=lambda transaction: (abs((transaction.transaction_date - day).days), -transaction.transaction_id)
    )


def linkable_transactions(invoice: Invoice, amount: object, database_path: Path = DATABASE_PATH) -> list[Transaction]:
    """Every transaction that could pay this amount of the invoice: right way, currency, and enough left; latest first.

    Wider than matching_transactions: for a payment that is one part of a
    larger transaction, which the person links on purpose.
    """
    invoice = _payable(invoice)
    wanted = Decimal(clean_amount(amount))
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            f"""{SELECT} WHERE cash.deleted_at IS NULL AND cash.transaction_type = ? AND cash.currency = ?
            ORDER BY cash.transaction_date DESC, cash.transaction_id DESC""",
            (TYPE_OF_ROLE[invoice.role], invoice.currency),
        ).fetchall()
        found = [record(row) for row in rows]
        return [
            transaction
            for transaction in found
            if transaction.amount - settled_by(connection, transaction.transaction_id) >= wanted
        ]


def record_payment(
    invoice_id: str,
    amount: object,
    paid_on: object,
    confirmed_by_user: bool = False,
    *,
    transaction_id: int | None = None,
    create_new: bool = False,
    category: str = "",
    payment_method: str = "",
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> Settlement:
    """Save a payment of an invoice or credit note that a person confirmed, and return it.

    With transaction_id, the payment is that transaction, already entered;
    without, a transaction is entered for it, unless one that may be the
    payment is found (matching_transactions) and create_new is not set.
    Raises CashFlowError, and saves nothing, if anything does not fit.
    """
    [saved] = record_split_payment(
        [(invoice_id, amount)],
        paid_on,
        confirmed_by_user,
        transaction_id=transaction_id,
        create_new=create_new,
        category=category,
        payment_method=payment_method,
        note=note,
        database_path=database_path,
    )
    return saved


def record_split_payment(
    parts: Sequence[tuple[str, object]],
    paid_on: object,
    confirmed_by_user: bool = False,
    *,
    transaction_id: int | None = None,
    create_new: bool = False,
    category: str = "",
    payment_method: str = "",
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> list[Settlement]:
    """Save one payment that pays several invoices: parts are (invoice ID, amount).

    All invoices must be paid the same way (all payables or all
    receivables) in one currency. A new transaction is for the sum of the
    parts; an existing one must have that much left. Either every part is
    saved or none.
    """
    workspace_id = business_workspace_id(database_path)
    if not confirmed_by_user:
        raise CashFlowError({"": NEEDS_CONFIRMATION})
    note = _clean_note(note)
    if not parts:
        raise CashFlowError({"": NO_PARTS})
    names = [invoice_id for invoice_id, _ in parts]
    if len(set(names)) != len(names):
        raise CashFlowError({"": TWICE_IN_SPLIT})
    invoices = [_payable(get_invoice(invoice_id, database_path)) for invoice_id in names]
    amounts = [Decimal(clean_amount(amount)) for _, amount in parts]
    day = _day(paid_on)
    kinds = {(invoice.role, invoice.currency) for invoice in invoices}
    if len(kinds) != 1:
        raise CashFlowError({"": MIXED_INVOICES})
    [(role, currency)] = kinds
    kind = TYPE_OF_ROLE[role]
    whole = sum(amounts, Decimal(0))
    existing = None
    if transaction_id is not None:
        existing = get_transaction(transaction_id, database_path)
        if existing is None:
            raise CashFlowError({"transaction_id": NOT_SAVED})
        if existing.deleted:
            raise CashFlowError({"transaction_id": IS_DELETED})
        if existing.transaction_type != kind:
            raise CashFlowError({"transaction_id": WRONG_WAY})
        if existing.currency != currency:
            raise CashFlowError({"transaction_id": OTHER_CURRENCY})
    elif not create_new and len(invoices) == 1 and matching_transactions(invoices[0], whole, day, database_path):
        raise CashFlowError({"": MATCH_FIRST})
    now = _now()
    first = invoices[0]
    saved_ids: list[int] = []
    # What is still open is read under the write lock: a payment saved meanwhile
    # in another tab counts, so an invoice is never paid twice or beyond its total.
    with write_transaction(database_path) as connection:
        for invoice, amount in zip(invoices, amounts, strict=True):
            total = _total(invoice)
            assert total is not None
            paid, credited = _sums(connection, invoice.document_id)
            if paid + credited >= total:
                raise CashFlowError({"amount": NOTHING_OPEN})
            if amount > total - paid - credited:
                raise CashFlowError({"amount": MORE_THAN_OPEN})
            if (
                existing is None
                and connection.execute(
                    """
                SELECT 1 FROM invoice_settlements WHERE invoice_id = ? AND kind = ? AND reversed_at IS NULL
                AND amount = ? AND settled_on = ?
                """,
                    (invoice.document_id, PAYMENT, str(amount), day),
                ).fetchone()
            ):
                raise CashFlowError({"": SAME_PAYMENT})
        if existing is not None:
            if whole > existing.amount - settled_by(connection, existing.transaction_id):
                raise CashFlowError({"amount": NOT_ENOUGH_LEFT})
            paying = existing.transaction_id
        else:
            # The other party: the supplier of what came in, the customer of what went out.
            counterparty = first.value("customer") if first.direction == OUTGOING else first.value("supplier")
            paying = insert_transaction(
                connection,
                workspace_id,
                {
                    "transaction_date": day,
                    "transaction_type": kind,
                    "amount": whole,
                    "currency": currency,
                    "category": category or default_category(first),
                    "description": ", ".join(invoice.value("number") or invoice.filename for invoice in invoices)[:200],
                    "payment_method": payment_method,
                    "counterparty": counterparty[:120],
                    "invoice_id": first.document_id,
                },
                note,
                INVOICE_PAYMENT,
            )
        for invoice, amount in zip(invoices, amounts, strict=True):
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO invoice_settlements (
                        invoice_id, kind, transaction_id, amount, currency, settled_on, created_transaction,
                        note, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        invoice.document_id,
                        PAYMENT,
                        paying,
                        str(amount),
                        currency,
                        day,
                        int(existing is None),
                        note,
                        now,
                    ),
                )
            except database.Error as error:
                if "UNIQUE" in str(error).upper():
                    raise CashFlowError({"transaction_id": ALREADY_LINKED}) from None
                raise
            assert cursor.lastrowid is not None
            saved_ids.append(cursor.lastrowid)
            text = f"{amount} {currency} {day} #{paying}"
            _log_invoice(connection, invoice.document_id, now, SETTLED, text, note)
            log_transaction(connection, paying, [Change(now, LINKED, "", f"{invoice.document_id} {amount}", note)])
            _refresh(connection, invoice, now, note)
    return [found for found in list_settlements(database_path=database_path) if found.settlement_id in saved_ids][::-1]


def set_off_credit_note(
    credit_note_id: str,
    invoice_id: str,
    amount: object,
    confirmed_by_user: bool = False,
    note: str = "",
    database_path: Path = DATABASE_PATH,
) -> Settlement:
    """Set a credit note off against an invoice of the same direction. No money moves: the cash flow stays."""
    business_workspace_id(database_path)
    if not confirmed_by_user:
        raise CashFlowError({"": NEEDS_CONFIRMATION})
    note = _clean_note(note)
    credit_note = _payable(get_invoice(credit_note_id, database_path))
    invoice = _payable(get_invoice(invoice_id, database_path))
    if credit_note.kind != CREDIT_NOTE:
        raise CashFlowError({"credit_note_id": NOT_A_CREDIT_NOTE})
    if invoice.kind != INVOICE:
        raise CashFlowError({"invoice_id": NOT_AN_INVOICE})
    if credit_note.direction != invoice.direction:
        raise CashFlowError({"invoice_id": OTHER_DIRECTION})
    if credit_note.currency != invoice.currency:
        raise CashFlowError({"invoice_id": OTHER_CURRENCY})
    value = Decimal(clean_amount(amount))
    now = _now()
    with write_transaction(database_path) as connection:
        for document, problem in ((invoice, MORE_THAN_OPEN), (credit_note, CREDIT_EXCEEDS)):
            total = _total(document)
            assert total is not None
            if value > total - sum(_sums(connection, document.document_id), Decimal(0)):
                raise CashFlowError({"amount": problem})
        try:
            cursor = connection.execute(
                """
                INSERT INTO invoice_settlements (
                    invoice_id, kind, credit_note_id, amount, currency, settled_on, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    invoice.document_id,
                    CREDIT,
                    credit_note.document_id,
                    str(value),
                    invoice.currency,
                    now[:10],
                    note,
                    now,
                ),
            )
        except database.Error as error:
            if "UNIQUE" in str(error).upper():
                raise CashFlowError({"": ALREADY_SET_OFF}) from None
            raise
        for document, other in ((invoice, credit_note), (credit_note, invoice)):
            _log_invoice(
                connection, document.document_id, now, SET_OFF, f"{value} {invoice.currency} {other.document_id}", note
            )
            _refresh(connection, document, now, note)
        settlement_id = cursor.lastrowid
    return next(
        found for found in list_settlements(database_path=database_path) if found.settlement_id == settlement_id
    )


def reverse_settlement(settlement_id: int, note: str, database_path: Path = DATABASE_PATH) -> Settlement:
    """Undo a payment or a setting off that was a mistake. Its row stays, with the reason.

    A transaction that was entered for the payment, and pays nothing else
    any more, is deleted from the cash flow (and can be restored there); a
    transaction the person had entered before stays. The status of the
    invoice, and of the credit note, follows.
    """
    business_workspace_id(database_path)
    reason = _clean_note(note)
    if not reason:
        raise CashFlowError({"note": REASON_NEEDED})
    found = next(
        (item for item in list_settlements(database_path=database_path) if item.settlement_id == settlement_id), None
    )
    if found is None:
        raise CashFlowError({"": NO_SUCH_SETTLEMENT})
    if found.reversed:
        raise CashFlowError({"": ALREADY_REVERSED})
    touched = [get_invoice(found.invoice_id, database_path)]
    if found.credit_note_id:
        touched.append(get_invoice(found.credit_note_id, database_path))
    now = _now()
    with write_transaction(database_path) as connection:
        # Reversed only once, also when two tabs reverse it at the same time.
        if not connection.execute(
            "UPDATE invoice_settlements SET reversed_at = ?, reversal_note = ? "
            "WHERE settlement_id = ? AND reversed_at IS NULL",
            (now, reason, settlement_id),
        ).rowcount:
            raise CashFlowError({"": ALREADY_REVERSED})
        text = f"{found.amount} {found.currency} {found.settled_on.isoformat()}"
        for invoice in touched:
            if invoice is None:
                continue
            _log_invoice(connection, invoice.document_id, now, REVERSED, text, reason)
            if invoice.role and _total(invoice) is not None:
                _refresh(connection, invoice, now, reason)
        paying = found.transaction_id
        if paying is not None:
            log_transaction(
                connection, paying, [Change(now, UNLINKED, f"{found.invoice_id} {found.amount}", "", reason)]
            )
            left = settled_by(connection, paying)
            deleted = connection.execute(
                "SELECT deleted_at FROM cash_flow_transactions WHERE transaction_id = ?", (paying,)
            ).fetchone()
            if found.created_transaction and not left and deleted is not None and deleted[0] is None:
                connection.execute(
                    "UPDATE cash_flow_transactions SET deleted_at = ?, updated_at = ? WHERE transaction_id = ?",
                    (now, now, paying),
                )
                log_transaction(connection, paying, [Change(now, DELETED, "", "", reason)])
    return next(item for item in list_settlements(database_path=database_path) if item.settlement_id == settlement_id)
