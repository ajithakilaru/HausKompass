"""The payments of one invoice on its page: what is open, what was paid, and recording or reversing a payment.

Nothing here pays anything by itself. A payment is saved only on a click,
with the box "I confirm …" ticked, and is then a transaction of the cash
flow: one already entered that the person chooses, or one entered for it.
Nothing here asks the AI model anything.
"""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.cash_flow import KIND_OF, PAYMENT_METHOD_LABELS, CashFlowError, Transaction
from document_assistant.cash_flow_plan_ui import category_options
from document_assistant.i18n import t
from document_assistant.invoice_payments import (
    CREDIT,
    TYPE_OF_ROLE,
    Balance,
    Settlement,
    balance_of,
    balances,
    default_category,
    linkable_transactions,
    list_settlements,
    matching_transactions,
    record_payment,
    reverse_settlement,
    set_off_credit_note,
)
from document_assistant.invoices import (
    CREDIT_NOTE,
    INVOICE,
    KIND_LABELS,
    PAYABLE,
    ROLE_LABELS,
    Invoice,
    money,
)

NOTICES_KEY = "invoice_notices"
NEW = 0
PROBLEM_LABELS = {
    "amount": "Amount",
    "paid_on": "Payment date",
    "transaction_id": "Transaction",
    "invoice_id": "Invoice",
    "credit_note_id": "Credit note",
    "note": "Note (optional)",
    "category": "Category",
    "payment_method": "Payment method",
}


def _notices(error: Exception) -> list[tuple[str, str]]:
    if not isinstance(error, CashFlowError):
        return [("error", str(error))]
    return [
        ("error", f"{t(PROBLEM_LABELS[name])}: {t(problem)}" if name in PROBLEM_LABELS else t(problem))
        for name, problem in error.problems.items()
    ]


def _done(message: str) -> None:
    st.session_state[NOTICES_KEY] = [("success", message)]


def _failed(action: str, error: Exception) -> None:
    if isinstance(error, database.Error):
        log_error(action, error)
    st.session_state[NOTICES_KEY] = _notices(error)


def _save_payment(invoice_id: str) -> None:
    state = st.session_state
    link = state.get(f"pay_link_{invoice_id}", NEW)
    try:
        record_payment(
            invoice_id,
            state.get(f"pay_amount_{invoice_id}", ""),
            state.get(f"pay_date_{invoice_id}"),
            bool(state.get(f"pay_confirm_{invoice_id}")),
            transaction_id=None if link == NEW else int(link),
            # Choosing "Enter a new transaction" while others fit is the person's decision.
            create_new=link == NEW,
            category=state.get(f"pay_category_{invoice_id}", ""),
            payment_method=state.get(f"pay_method_{invoice_id}", ""),
            note=state.get(f"pay_note_{invoice_id}", ""),
        )
    except (CashFlowError, database.Error) as error:
        _failed("record payment", error)
        return
    _done(t("The payment was recorded and is in the cash flow once."))
    for name in ("confirm", "amount", "note", "link"):
        state.pop(f"pay_{name}_{invoice_id}", None)


def _set_off(invoice: Invoice) -> None:
    state = st.session_state
    identifier = invoice.document_id
    other = state.get(f"credit_with_{identifier}", "")
    credit_note, target = (identifier, other) if invoice.kind == CREDIT_NOTE else (other, identifier)
    try:
        set_off_credit_note(
            credit_note,
            target,
            state.get(f"credit_amount_{identifier}", ""),
            bool(state.get(f"credit_confirm_{identifier}")),
            state.get(f"credit_note_{identifier}", ""),
        )
    except (CashFlowError, database.Error) as error:
        _failed("set off credit note", error)
        return
    _done(t("The credit note was set off. No money moved, so the cash flow is unchanged."))
    for name in ("confirm", "amount", "note"):
        state.pop(f"credit_{name}_{identifier}", None)


def _reverse(settlement_id: int) -> None:
    try:
        reverse_settlement(settlement_id, st.session_state.get(f"pay_reason_{settlement_id}", ""))
    except (CashFlowError, database.Error) as error:
        _failed("reverse payment", error)
        return
    _done(t("The payment was reversed. The invoice is open again by this amount."))


def _plain(amount: object) -> str:
    return money(amount).removesuffix(" EUR")  # type: ignore[arg-type]


def _transaction_name(transaction: Transaction) -> str:
    parts = [
        f"{transaction.transaction_date:%d.%m.%Y}",
        money(transaction.amount, transaction.currency),
        transaction.counterparty,
        transaction.description,
    ]
    return " · ".join(part for part in parts if part)


def _render_balance(invoice: Invoice, balance: Balance) -> None:
    first, second, third = st.columns(3)
    first.metric(t("Total"), money(balance.total, invoice.currency))
    # Money the business owes is paid by it; money owed to it is received.
    second.metric(
        t("Paid") if balance.role == PAYABLE else t("Received"),
        money(balance.paid, invoice.currency),
        help=t("Credit notes set off: {amount}", amount=money(balance.credited, invoice.currency))
        if balance.credited
        else None,
    )
    third.metric(t("Outstanding"), money(balance.outstanding, invoice.currency))


def _render_settlement(found: Settlement, invoice: Invoice) -> None:
    with st.container(border=True):
        text, action = st.columns([4, 2], vertical_alignment="center")
        if found.kind == CREDIT:
            what = t("Credit note set off")
        elif found.created_transaction:
            what = t("Paid; the transaction was entered for this payment")
        else:
            what = t("Paid with a transaction you entered before")
        parts = [f"**{found.settled_on:%d.%m.%Y}**", f"**{money(found.amount, found.currency)}**", what]
        if found.note:
            parts.append(found.note)
        if found.reversed:
            parts.append(":red[" + t("Reversed: {reason}", reason=found.reversal_note) + "]")
        text.markdown(" · ".join(parts))
        if found.reversed:
            return
        with action:
            st.text_input(t("Why reverse it?"), key=f"pay_reason_{found.settlement_id}", max_chars=200)
            st.button(
                t("Reverse payment"),
                key=f"pay_reverse_{found.settlement_id}",
                on_click=_reverse,
                args=(found.settlement_id,),
                icon=":material/undo:",
            )


def _render_record(invoice: Invoice, balance: Balance, today: date) -> None:
    identifier = invoice.document_id
    title = t("Record a refund") if invoice.kind == CREDIT_NOTE else t("Record a payment")
    with st.expander(title, icon=":material/payments:"):
        first, second = st.columns(2)
        amount = first.text_input(
            t("Amount"),
            value=_plain(balance.outstanding),
            key=f"pay_amount_{identifier}",
            help=t("A part is fine; the rest stays open."),
        )
        day = second.date_input(t("Payment date"), value=today, format="DD.MM.YYYY", key=f"pay_date_{identifier}")
        try:
            matches = matching_transactions(invoice, amount, day)
            others = linkable_transactions(invoice, amount)
        except CashFlowError:
            matches, others = [], []
        options = {NEW: t("Enter a new transaction for this payment")}
        for transaction in matches:
            options[transaction.transaction_id] = t("May be this payment: {name}", name=_transaction_name(transaction))
        for transaction in others:
            options.setdefault(transaction.transaction_id, _transaction_name(transaction))
        st.selectbox(
            t("Transaction in the cash flow"),
            list(options),
            # A transaction that may be this payment is chosen first, so it is not entered twice.
            index=1 if matches else 0,
            format_func=lambda value: options[value],
            key=f"pay_link_{identifier}",
        )
        if matches:
            st.caption(
                t("A transaction you entered may already be this payment. Link it instead of entering it twice.")
            )
        if st.session_state.get(f"pay_link_{identifier}", NEW) == NEW:
            first, second = st.columns(2)
            kind = KIND_OF[TYPE_OF_ROLE[invoice.role]]
            choices = category_options(kind)
            with first:
                st.selectbox(
                    t("Category"),
                    list(choices),
                    index=list(choices).index(default_category(invoice)) if default_category(invoice) in choices else 0,
                    format_func=lambda value: choices[value],
                    key=f"pay_category_{identifier}",
                )
            methods = ["", *PAYMENT_METHOD_LABELS]
            second.selectbox(
                t("Payment method"),
                methods,
                format_func=lambda value: t(PAYMENT_METHOD_LABELS[value]) if value else t("Not stated"),
                key=f"pay_method_{identifier}",
            )
        st.text_input(t("Note (optional)"), key=f"pay_note_{identifier}", max_chars=200)
        st.checkbox(t("I confirm that this was paid as I state here."), key=f"pay_confirm_{identifier}")
        st.button(
            t("Record payment"),
            key=f"pay_save_{identifier}",
            on_click=_save_payment,
            args=(identifier,),
            type="primary",
            icon=":material/check:",
        )


def _render_set_off(invoice: Invoice, invoices: list[Invoice], balance: Balance) -> None:
    identifier = invoice.document_id
    wanted = INVOICE if invoice.kind == CREDIT_NOTE else CREDIT_NOTE
    others = [
        other
        for other in invoices
        if other.kind == wanted and other.direction == invoice.direction and other.currency == invoice.currency
    ]
    open_ones = {
        other.document_id: found
        for other in others
        if (found := balances([other]).get(other.document_id)) and found.outstanding and found.outstanding > 0
    }
    if not open_ones:
        return
    names = {
        other.document_id: f"{t(KIND_LABELS[other.kind])} {other.value('number') or other.filename} · "
        + t("open {amount}", amount=money(open_ones[other.document_id].outstanding, other.currency))
        for other in others
        if other.document_id in open_ones
    }
    with st.expander(t("Set off a credit note"), icon=":material/compare_arrows:"):
        st.caption(t("A credit note set off against an invoice settles part of both. No money moves."))
        first, second = st.columns(2)
        first.selectbox(
            t("Invoice") if invoice.kind == CREDIT_NOTE else t("Credit note"),
            list(names),
            format_func=lambda value: names[value],
            key=f"credit_with_{identifier}",
        )
        chosen = st.session_state.get(f"credit_with_{identifier}") or next(iter(names))
        largest = min(open_ones[chosen].outstanding or 0, balance.outstanding or 0)
        second.text_input(t("Amount"), value=_plain(largest), key=f"credit_amount_{identifier}")
        st.text_input(t("Note (optional)"), key=f"credit_note_{identifier}", max_chars=200)
        st.checkbox(t("I confirm that this credit note is to be set off."), key=f"credit_confirm_{identifier}")
        st.button(
            t("Set off"),
            key=f"credit_save_{identifier}",
            on_click=_set_off,
            args=(invoice,),
            icon=":material/compare_arrows:",
        )


def render_invoice_payments(invoice: Invoice, invoices: list[Invoice], today: date) -> bool:
    """The payments of an invoice or credit note; True if it has payments that are not reversed."""
    st.subheader(t("Payments"), anchor=False)
    if not invoice.role:
        st.caption(t("First set whether this invoice came in or went out."))
        return False
    balance = balance_of(invoice)
    if balance.total is None:
        st.caption(t("This invoice has no total. Correct its values first."))
        return False
    st.markdown(
        t(ROLE_LABELS[invoice.role])
        + " · "
        + (t("money the business owes") if invoice.role == PAYABLE else t("money owed to the business"))
    )
    _render_balance(invoice, balance)
    st.caption(
        t(
            "Reading an invoice changes nothing in the cash flow. Only a payment you confirm here "
            "is entered there, once, on the day you state."
        )
    )
    settlements = list_settlements(invoice.document_id)
    for found in settlements:
        _render_settlement(found, invoice)
    if balance.outstanding and balance.outstanding > 0:
        _render_record(invoice, balance, today)
        _render_set_off(invoice, invoices, balance)
    return any(not found.reversed for found in settlements)
