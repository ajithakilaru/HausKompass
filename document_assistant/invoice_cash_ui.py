"""Cash in and out on the Invoices page: what every invoice still brings in or costs, with done or not done.

Every invoice counts as not settled until it is marked done, whatever
payment status was read or left unset: an invoice without a recorded
payment is open by its whole amount. Money owed to the business (the
receivables: invoices it wrote, and credit notes it received) is cash
that comes in; money the business owes (the payables) is cash that goes
out. The amounts are added up exactly in code, by currency.

Ticking "Done" is the person's confirmation that the rest was paid on
that day: it is recorded as a payment of what is open (invoice_payments),
which enters it in the cash flow once. Unticking reverses the payments
of the invoice, with the reason that it was marked not done. An invoice
whose direction is not known is in neither side until a person sets it.
Transactions already in the cash flow, such as imported bank bookings,
that name an invoice or fit it by party and amount are offered as its
payments (invoice_matching); the person ticks which to record, and each
is linked to the transaction it is, not entered a second time.

Files that look like the same invoice (invoice_checks.possible_duplicates),
such as a PDF and its XRechnung, are counted once: the one added first,
as on the dashboard and for the assistant. Nothing here asks the AI model
anything.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_classifier import is_own
from document_assistant.business_documents import DIRECTION_LABELS, INCOMING, OUTGOING, UNKNOWN_DIRECTION
from document_assistant.business_profile import BusinessProfile
from document_assistant.cash_flow import CashFlowError
from document_assistant.document_store import DATABASE_PATH
from document_assistant.i18n import t
from document_assistant.invoice_checks import possible_duplicates
from document_assistant.invoice_detail_ui import invoice_title
from document_assistant.invoice_matching import (
    REASON_LABELS,
    OpenInvoice,
    PaymentMatch,
    find_payment_matches,
)
from document_assistant.invoice_payments import (
    CENT,
    NO_DIRECTION,
    NO_TOTAL,
    PAYMENT,
    Balance,
    balances,
    list_settlements,
    record_payment,
    reverse_settlement,
)
from document_assistant.invoices import (
    DIRECTION,
    OPEN,
    PAID,
    PARTLY_PAID,
    PAYABLE,
    RECEIVABLE,
    REMINDER,
    STATUS_LABELS,
    Invoice,
    InvoiceError,
    correct_invoice,
    list_invoices,
    money,
    set_payment_status,
)

NOTICES_KEY = "invoice_cash_notices"
# Bumped after every change, so the tables start from what is saved.
VERSION_KEY = "invoice_cash_version"
# What the history of an invoice says about a tick; translated when it is saved.
DONE_NOTE = "Marked done in the cash table of the Invoices page."
NOT_DONE_NOTE = "Marked not done in the cash table of the Invoices page."
DIRECTION_NOTE = "Direction set in the cash table of the Invoices page."
MATCH_NOTE = "Found in the cash flow and confirmed on the Invoices page."
MATCHES_KEY = "invoice_cash_matches"


@dataclass(frozen=True)
class CashRow:
    """One invoice or credit note in the cash table, and what of it is still open."""

    invoice: Invoice
    balance: Balance | None = None

    @property
    def total(self) -> Decimal | None:
        if self.balance is not None:
            return self.balance.total
        total = self.invoice.total
        return None if total is None else abs(total).quantize(CENT)

    @property
    def recorded(self) -> Decimal:
        """What recorded payments and credit notes settle."""
        return self.balance.settled if self.balance is not None else Decimal(0)

    @property
    def settled(self) -> Decimal:
        """What is settled: by recorded payments, or else by the status a person set by hand."""
        total = self.total
        if self.recorded or total is None:
            return self.recorded
        if self.invoice.payment_status == PAID:
            return total
        if self.invoice.payment_status == PARTLY_PAID:
            try:
                return min(Decimal(self.invoice.paid_amount).quantize(CENT), total)
            except InvalidOperation:
                return Decimal(0)
        return Decimal(0)

    @property
    def open(self) -> Decimal | None:
        """What is still to be paid; None while the invoice has no total."""
        total = self.total
        return None if total is None else max(total - self.settled, Decimal(0))

    @property
    def done(self) -> bool:
        return self.open == 0

    @property
    def party(self) -> str:
        """The other party: the customer of what went out, the supplier of what came in."""
        if self.invoice.direction == OUTGOING:
            return self.invoice.value("customer")
        if self.invoice.direction == INCOMING:
            return self.invoice.value("supplier")
        return " → ".join(name for name in (self.invoice.value("supplier"), self.invoice.value("customer")) if name)


def later_copies(invoices: Sequence[Invoice]) -> dict[str, Invoice]:
    """The document ID of every later file of a possible duplicate, with the file added first, which is counted."""
    return {copy.document_id: group[0] for group in possible_duplicates(invoices) for copy in group[1:]}


def cash_rows(invoices: Sequence[Invoice], found: dict[str, Balance] | None = None) -> dict[str, list[CashRow]]:
    """The invoices by side: RECEIVABLE (cash in), PAYABLE (cash out), and "" (direction not known).

    Reminders are not in it: they ask for an invoice that is listed already.
    Neither are later files of a possible duplicate (later_copies): each
    invoice is counted once. Each side is in the order of the due dates,
    those without one last.
    """
    found = found or {}
    copies = later_copies(invoices)
    sides: dict[str, list[CashRow]] = {RECEIVABLE: [], PAYABLE: [], "": []}
    for invoice in invoices:
        if invoice.kind != REMINDER and invoice.document_id not in copies:
            sides[invoice.role].append(CashRow(invoice, found.get(invoice.document_id)))
    for rows in sides.values():
        rows.sort(key=lambda row: (row.invoice.day("due_date") or date.max, invoice_title(row.invoice)))
    return sides


def amounts_text(amounts: dict[str, Decimal]) -> str:
    """Totals by currency as one text; amounts in different currencies are not added."""
    return " + ".join(money(amount, currency) for currency, amount in sorted(amounts.items())) or money(Decimal(0))


def open_totals(rows: Sequence[CashRow]) -> dict[str, Decimal]:
    """What is open of the rows, by currency."""
    found: dict[str, Decimal] = {}
    for row in rows:
        if row.open:
            found[row.invoice.currency] = found.get(row.invoice.currency, Decimal(0)) + row.open
    return found


def difference(coming_in: dict[str, Decimal], going_out: dict[str, Decimal]) -> dict[str, Decimal]:
    """Cash in less cash out, by currency."""
    return {
        currency: coming_in.get(currency, Decimal(0)) - going_out.get(currency, Decimal(0))
        for currency in sorted({*coming_in, *going_out})
    }


def suggested_direction(invoice: Invoice, profile: BusinessProfile | None) -> str:
    """INCOMING or OUTGOING when the business of the profile is the customer or the supplier; else ""."""
    if invoice.direction != UNKNOWN_DIRECTION or profile is None:
        return ""
    supplier, customer = is_own(invoice.value("supplier"), profile), is_own(invoice.value("customer"), profile)
    if supplier == customer:
        return ""
    return OUTGOING if supplier else INCOMING


def open_invoices(invoices: Sequence[Invoice], found: dict[str, Balance] | None = None) -> list[OpenInvoice]:
    """The invoices of the cash table with something open, each with its open amount and its other party."""
    sides = cash_rows(invoices, found)
    return [
        OpenInvoice(row.invoice, row.open, row.party)
        for row in [*sides[RECEIVABLE], *sides[PAYABLE]]
        if row.open is not None and row.open > 0
    ]


def payment_suggestions(
    invoices: Sequence[Invoice] | None = None, database_path: Path = DATABASE_PATH
) -> list[PaymentMatch]:
    """The saved transactions that may pay the open invoices of the workspace (invoice_matching)."""
    invoices = list_invoices(database_path) if invoices is None else invoices
    return find_payment_matches(open_invoices(invoices, balances(invoices, database_path)), database_path)


def record_matches(
    matches: Sequence[PaymentMatch], note: str = MATCH_NOTE, database_path: Path = DATABASE_PATH
) -> list[tuple[PaymentMatch, str]]:
    """Record the matches a person confirmed, each as a payment by its transaction; the problem of each that failed."""
    failed = []
    for match in matches:
        try:
            record_payment(
                match.invoice.document_id,
                str(match.amount),
                match.transaction.transaction_date,
                True,
                transaction_id=match.transaction.transaction_id,
                note=note,
                database_path=database_path,
            )
        except (CashFlowError, database.Error) as error:
            if isinstance(error, database.Error):
                log_error("record a payment found in the cash flow", error)
            failed.append((match, _problem_text(error)))
    return failed


def mark_done(row: CashRow, paid_on: date, note: str = DONE_NOTE, database_path: Path = DATABASE_PATH) -> None:
    """Record, as the person confirmed with the tick, that what is open was paid on paid_on.

    A status set by hand to partially paid, without recorded payments, is
    set to paid: what was paid before was never entered in the cash flow,
    so only the status changes. Raises CashFlowError or InvoiceError.
    """
    invoice = row.invoice
    if not invoice.role:
        raise CashFlowError({"invoice_id": NO_DIRECTION})
    if row.open is None:
        raise CashFlowError({"invoice_id": NO_TOTAL})
    if row.done:
        return
    if not row.recorded and invoice.payment_status == PARTLY_PAID:
        set_payment_status(invoice.document_id, PAID, True, note=note, database_path=database_path)
        return
    record_payment(
        invoice.document_id,
        str(row.open),
        paid_on,
        True,
        # The tick is the decision to enter the payment, also when a transaction may already be it.
        create_new=True,
        note=note,
        database_path=database_path,
    )


def mark_not_done(row: CashRow, note: str = NOT_DONE_NOTE, database_path: Path = DATABASE_PATH) -> None:
    """Reverse the payments of the invoice, with the note as their reason; open it again if none were recorded.

    Credit notes set off against it stay: no money moved for them.
    """
    invoice = row.invoice
    payments = [
        found
        for found in list_settlements(invoice.document_id, include_reversed=False, database_path=database_path)
        if found.kind == PAYMENT and found.invoice_id == invoice.document_id
    ]
    for found in payments:
        reverse_settlement(found.settlement_id, note, database_path)
    if not payments and not row.recorded and invoice.payment_status in (PAID, PARTLY_PAID):
        set_payment_status(invoice.document_id, OPEN, note=note, database_path=database_path)


def set_direction(
    invoice: Invoice, direction: str, note: str = DIRECTION_NOTE, database_path: Path = DATABASE_PATH
) -> None:
    correct_invoice(invoice.document_id, {DIRECTION: direction}, note, database_path)


def _problem_text(error: Exception) -> str:
    if isinstance(error, CashFlowError | InvoiceError):
        return " ".join(t(problem) for problem in error.problems.values())
    return t("Could not read your data: {error}", error=error)


def _apply(key: str, rows: list[CashRow], today: date) -> None:
    """Save what was changed in a table: ticks of "Done", and directions."""
    edited = st.session_state.get(key, {}).get("edited_rows", {})
    labels = {t(label): direction for direction, label in DIRECTION_LABELS.items()}
    notices: list[tuple[str, str]] = []
    for index, changes in edited.items():
        row = rows[int(index)]
        name = invoice_title(row.invoice)
        try:
            if "direction" in changes:
                direction = labels.get(str(changes["direction"]), UNKNOWN_DIRECTION)
                set_direction(row.invoice, direction, t(DIRECTION_NOTE))
                notices.append(("success", t("{invoice}: direction saved.", invoice=name)))
            elif "done" in changes and bool(changes["done"]) != row.done:
                if changes["done"]:
                    mark_done(row, today, t(DONE_NOTE))
                    notices.append(("success", t("{invoice}: marked done.", invoice=name)))
                else:
                    mark_not_done(row, t(NOT_DONE_NOTE))
                    notices.append(("success", t("{invoice}: marked not done.", invoice=name)))
        except (CashFlowError, InvoiceError, database.Error) as error:
            if isinstance(error, database.Error):
                log_error("mark invoice in cash table", error)
            notices.append(("error", f"{name}: {_problem_text(error)}"))
    st.session_state[NOTICES_KEY] = notices
    st.session_state[VERSION_KEY] = st.session_state.get(VERSION_KEY, 0) + 1


def _use_suggestions(suggestions: list[tuple[Invoice, str]]) -> None:
    notices: list[tuple[str, str]] = []
    for invoice, direction in suggestions:
        try:
            set_direction(invoice, direction, t(DIRECTION_NOTE))
        except (InvoiceError, database.Error) as error:
            notices.append(("error", f"{invoice_title(invoice)}: {_problem_text(error)}"))
    if not notices:
        notices.append(("success", t("{count} direction(s) saved.", count=len(suggestions))))
    st.session_state[NOTICES_KEY] = notices
    st.session_state[VERSION_KEY] = st.session_state.get(VERSION_KEY, 0) + 1


def _record_ticked(key: str, matches: list[PaymentMatch]) -> None:
    edited = st.session_state.get(key, {}).get("edited_rows", {})
    unticked = {int(index) for index, changes in edited.items() if changes.get("use") is False}
    chosen = [match for index, match in enumerate(matches) if index not in unticked]
    failed = record_matches(chosen, t(MATCH_NOTE))
    notices = [("error", f"{invoice_title(match.invoice)}: {problem}") for match, problem in failed]
    if len(chosen) > len(failed):
        notices.insert(0, ("success", t("{count} payment(s) recorded.", count=len(chosen) - len(failed))))
    st.session_state[NOTICES_KEY] = notices
    st.session_state[VERSION_KEY] = st.session_state.get(VERSION_KEY, 0) + 1


def _render_matches(matches: list[PaymentMatch]) -> None:
    """The transactions that may pay open invoices, to be ticked and recorded."""
    if not matches:
        return
    st.markdown(f"**{t('Payments found in the cash flow')}** · {len(matches)}")
    st.caption(
        t(
            "These transactions of the cash flow, such as imported bank bookings, may pay open invoices. "
            "Untick any that is not the payment, then record the rest: each is linked to its transaction, "
            "dated as it was paid, and counted once."
        )
    )
    key = f"{MATCHES_KEY}_{st.session_state.get(VERSION_KEY, 0)}"
    st.data_editor(
        [
            {
                "use": True,
                "invoice": invoice_title(match.invoice),
                "paid_on": match.transaction.transaction_date,
                "amount": money(match.amount, match.invoice.currency),
                "booking": " · ".join(
                    part for part in (match.transaction.counterparty, match.transaction.description) if part
                ),
                "why": t(REASON_LABELS[match.reason]),
            }
            for match in matches
        ],
        key=key,
        hide_index=True,
        column_config={
            "use": st.column_config.CheckboxColumn(t("Record")),
            "invoice": st.column_config.TextColumn(t("Invoice")),
            "paid_on": st.column_config.DateColumn(t("Paid on"), format="DD.MM.YYYY"),
            "amount": st.column_config.TextColumn(t("Amount")),
            "booking": st.column_config.TextColumn(t("Transaction")),
            "why": st.column_config.TextColumn(t("Why")),
        },
        disabled=["invoice", "paid_on", "amount", "booking", "why"],
    )
    st.button(
        t("Record the ticked payments"),
        key="invoice_cash_record_matches",
        on_click=_record_ticked,
        args=(key, matches),
        type="primary",
        icon=":material/link:",
    )


def _amount(amount: Decimal | None, currency: str) -> str:
    return money(amount, currency) if amount is not None else "—"


def _record(row: CashRow, with_direction: bool) -> dict[str, object]:
    invoice = row.invoice
    record: dict[str, object] = {}
    if with_direction:
        record["direction"] = t(DIRECTION_LABELS[invoice.direction])
    else:
        record["done"] = row.done
    record.update(
        {
            "invoice": invoice_title(invoice),
            "party": row.party,
            "due": invoice.day("due_date"),
            "total": _amount(row.total, invoice.currency),
            "settled": _amount(row.settled, invoice.currency) if row.total is not None else "—",
            "open": _amount(row.open, invoice.currency),
            "status": t(STATUS_LABELS[invoice.payment_status]),
            "file": invoice.filename,
        }
    )
    return record


def _render_table(name: str, rows: list[CashRow], today: date, with_direction: bool = False) -> None:
    key = f"invoice_cash_{name}_{st.session_state.get(VERSION_KEY, 0)}"
    columns = {
        "done": st.column_config.CheckboxColumn(t("Done"), help=t("Tick when the rest of it was paid today.")),
        "direction": st.column_config.SelectboxColumn(
            t("Direction"),
            options=[t(label) for label in DIRECTION_LABELS.values()],
            required=True,
            help=t("Whether the invoice came in or went out."),
        ),
        "invoice": st.column_config.TextColumn(t("Invoice")),
        "party": st.column_config.TextColumn(t("Customer or supplier")),
        "due": st.column_config.DateColumn(t("Due date"), format="DD.MM.YYYY"),
        "total": st.column_config.TextColumn(t("Amount")),
        "settled": st.column_config.TextColumn(t("Settled")),
        "open": st.column_config.TextColumn(t("Still open")),
        "status": st.column_config.TextColumn(t("Payment status")),
        "file": st.column_config.TextColumn(t("File")),
    }
    editable = "direction" if with_direction else "done"
    st.data_editor(
        [_record(row, with_direction) for row in rows],
        key=key,
        hide_index=True,
        column_config=columns,
        disabled=[column for column in columns if column != editable],
        on_change=_apply,
        args=(key, rows, today),
    )


def _render_side(name: str, title: str, rows: list[CashRow], empty: str, today: date) -> None:
    st.markdown(f"**{title}** · " + t("open {amount}", amount=_open_text(rows)))
    if rows:
        _render_table(name, rows, today)
    else:
        st.caption(empty)


def _open_text(rows: Sequence[CashRow]) -> str:
    return amounts_text(open_totals(rows))


def render_cash_table(invoices: list[Invoice], profile: BusinessProfile | None, today: date) -> None:
    """The section "Cash in and out": the open amounts and a table per side, each invoice done or not done."""
    st.subheader(t("Cash in and out"), anchor=False)
    st.caption(
        t(
            "Every invoice counts as not settled until it is marked done, whatever status it has: "
            "its open amount is what is not paid yet. Tick Done when an invoice was paid; that "
            "records the payment of what is open, dated today, in the cash flow. Untick it to "
            "reverse that payment."
        )
    )
    for kind, message in st.session_state.pop(NOTICES_KEY, []):
        (st.success if kind == "success" else st.error)(message)
    found = balances(invoices)
    sides = cash_rows(invoices, found)
    coming_in, going_out = open_totals(sides[RECEIVABLE]), open_totals(sides[PAYABLE])
    first, second, third = st.columns(3)
    first.metric(t("Cash to come in"), amounts_text(coming_in))
    second.metric(t("Cash to go out"), amounts_text(going_out))
    third.metric(
        t("Difference"),
        amounts_text(difference(coming_in, going_out)),
        help=t("Cash to come in less cash to go out; amounts in different currencies are not added."),
    )
    for copy_id, original in later_copies(invoices).items():
        copy = next(invoice for invoice in invoices if invoice.document_id == copy_id)
        st.caption(
            t(
                "{copy} is left out: it looks like a copy of {original}, which is counted. "
                "Delete the copy in the inbox if it is one.",
                copy=copy.filename,
                original=original.filename,
            )
        )
    _render_matches(find_payment_matches(open_invoices(invoices, found)))
    _render_side(
        "in",
        t("Incoming cash: owed to the business"),
        sides[RECEIVABLE],
        t("No invoice owes the business money."),
        today,
    )
    _render_side(
        "out",
        t("Outgoing cash: owed by the business"),
        sides[PAYABLE],
        t("The business owes no invoice."),
        today,
    )
    undirected = sides[""]
    if not undirected:
        return
    st.markdown(
        f"**{t('Direction not known')}** · "
        + t("{count} invoice(s), {amount}", count=len(undirected), amount=_open_text(undirected))
    )
    st.caption(
        t(
            "These invoices are in neither side, because it is not known whether they came in "
            "or went out. Choose the direction in the table to add them."
        )
    )
    suggestions = [
        (row.invoice, direction) for row in undirected if (direction := suggested_direction(row.invoice, profile))
    ]
    if suggestions:
        st.button(
            t("Use the directions found in the business profile ({count})", count=len(suggestions)),
            key="invoice_cash_suggestions",
            on_click=_use_suggestions,
            args=(suggestions,),
            icon=":material/swap_horiz:",
            help=t("Outgoing when the business of the profile is the supplier, incoming when it is the customer."),
        )
    _render_table("unknown", undirected, today, with_direction=True)
