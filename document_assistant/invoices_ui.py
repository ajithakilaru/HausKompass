"""The Invoices page of a business workspace: what is open, what is due, and every invoice.

The figures are counted and added up in code from the invoices in the
workspace's own database (invoice_checks.py); nothing here asks the AI
model anything. An invoice whose payment status nobody has set is shown
as "not known", never as open or paid; only the section "Cash in and
out" (invoice_cash_ui.py) counts every invoice as not settled until it is
marked done.
"""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.business_documents import DIRECTION_LABELS, INCOMING, OUTGOING, UNKNOWN_DIRECTION
from document_assistant.business_profile import BusinessProfile, load_profile
from document_assistant.calendar_ui import when_due
from document_assistant.document_store import open_workspace_id
from document_assistant.i18n import t
from document_assistant.invoice_cash_ui import amounts_text, render_cash_table
from document_assistant.invoice_checks import (
    field_findings,
    possible_duplicates,
    totals,
    upcoming_due,
)
from document_assistant.invoice_detail_ui import SELECTED_KEY, invoice_title, render_invoice_detail
from document_assistant.invoice_payments import Balance, balances
from document_assistant.invoice_reading import (
    directions_from_file_names,
    records_out_of_invoices,
    reread_incomplete_invoices,
    sync_invoices,
)
from document_assistant.invoices import (
    KIND_LABELS,
    REMINDER,
    ROLE_LABELS,
    STATUS_LABELS,
    Invoice,
    list_invoices,
    money,
)

ALL = "all"
# The due dates listed above the invoices.
MOST_DUE = 8


def _open(document_id: str) -> None:
    st.session_state[SELECTED_KEY] = document_id


def _open_button(invoice: Invoice, place: str) -> None:
    st.button(
        t("Open"),
        key=f"invoice_open_{place}_{invoice.document_id}",
        on_click=_open,
        args=(invoice.document_id,),
        icon=":material/receipt_long:",
    )


def _parties(invoice: Invoice) -> str:
    return " → ".join(name for name in (invoice.value("supplier"), invoice.value("customer")) if name)


def render_invoice_summary(invoices: list[Invoice]) -> None:
    """Counts and open amounts of incoming and outgoing invoices."""
    incoming, outgoing = totals(invoices, INCOMING), totals(invoices, OUTGOING)
    counted = t("Invoices you marked open, partially paid, or disputed; credit notes count against them.")
    first, second, third, fourth = st.columns(4)
    first.metric(t("Incoming invoices"), incoming.count)
    second.metric(t("Open, to pay"), amounts_text(incoming.open), help=counted)
    third.metric(t("Outgoing invoices"), outgoing.count)
    fourth.metric(t("Open, to receive"), amounts_text(outgoing.open), help=counted)
    if incoming.unknown_count or outgoing.unknown_count:
        st.caption(
            t(
                "{count} invoice(s) have no payment status yet and are not "
                "counted as open: incoming {incoming}, outgoing {outgoing}. "
                "Open an invoice to set its status.",
                count=incoming.unknown_count + outgoing.unknown_count,
                incoming=amounts_text(incoming.unknown),
                outgoing=amounts_text(outgoing.unknown),
            )
        )
    undirected = [
        invoice for invoice in invoices if invoice.direction == UNKNOWN_DIRECTION and invoice.kind != REMINDER
    ]
    if undirected:
        st.caption(
            t(
                "{count} invoice(s) have no known direction and are in neither total.",
                count=len(undirected),
            )
        )


def _render_due(invoices: list[Invoice], today: date) -> None:
    st.subheader(t("Upcoming due dates"), anchor=False)
    due = upcoming_due(invoices, today)
    if not due:
        st.caption(t("No invoice with a due date is waiting for payment."))
        return
    for invoice, days in due[:MOST_DUE]:
        text, button = st.columns([5, 1], vertical_alignment="center")
        day = invoice.day("due_date")
        assert day is not None
        text.markdown(
            f"**{day:%d.%m.%Y}** ({when_due(days)}) · {invoice_title(invoice)} · "
            f"{t(DIRECTION_LABELS[invoice.direction])} · {money(invoice.total, invoice.currency)} · "
            f"{t(STATUS_LABELS[invoice.payment_status])}"
        )
        with button:
            _open_button(invoice, "due")


def _render_duplicates(invoices: list[Invoice]) -> None:
    st.subheader(t("Possible duplicates"), anchor=False)
    groups = possible_duplicates(invoices)
    if not groups:
        st.caption(t("No possible duplicates found."))
        return
    for group in groups:
        st.warning(
            t(
                "These files look like the same document ({number}): {files}. "
                "As long as all of them are kept, their amounts are counted more than once.",
                number=group[0].value("number") or group[0].value("invoice_date"),
                files=", ".join(invoice.filename for invoice in group),
            ),
            icon=":material/content_copy:",
        )


def _filtered(invoices: list[Invoice]) -> list[Invoice]:
    first, second, third = st.columns(3)
    direction = first.selectbox(
        t("Direction"),
        [ALL, *DIRECTION_LABELS],
        format_func=lambda value: t("All directions") if value == ALL else t(DIRECTION_LABELS[value]),
        key="invoice_direction",
    )
    kind = second.selectbox(
        t("Kind of document"),
        [ALL, *KIND_LABELS],
        format_func=lambda value: t("All kinds") if value == ALL else t(KIND_LABELS[value]),
        key="invoice_kind",
    )
    status = third.selectbox(
        t("Payment status"),
        [ALL, *STATUS_LABELS],
        format_func=lambda value: t("Every status") if value == ALL else t(STATUS_LABELS[value]),
        key="invoice_status",
    )
    return [
        invoice
        for invoice in invoices
        if direction in (ALL, invoice.direction)
        and kind in (ALL, invoice.kind)
        and status in (ALL, invoice.payment_status)
    ]


def _render_row(
    invoice: Invoice,
    invoices: list[Invoice],
    profile: BusinessProfile | None,
    today: date,
    balance: Balance | None = None,
) -> None:
    findings = field_findings(invoice, invoices, profile, today)
    with st.container(border=True):
        text, button = st.columns([5, 1], vertical_alignment="center")
        parts = [f"**{invoice_title(invoice)}**", t(DIRECTION_LABELS[invoice.direction])]
        if invoice.role:
            parts.append(t(ROLE_LABELS[invoice.role]))
        if invoice.kind != REMINDER:
            parts.append(t(STATUS_LABELS[invoice.payment_status]))
        if balance is not None and balance.settled and balance.outstanding is not None:
            parts.append(
                t(
                    "settled {settled}, outstanding {outstanding}",
                    settled=money(balance.settled, invoice.currency),
                    outstanding=money(balance.outstanding, invoice.currency),
                )
            )
        if findings:
            parts.append(":material/flag: " + t("{count} finding(s)", count=len(findings)))
        text.markdown(" · ".join(parts))
        details = [_parties(invoice), money(invoice.total, invoice.currency), invoice.filename]
        if day := invoice.day("due_date"):
            details.insert(2, t("due {date}", date=f"{day:%d.%m.%Y}"))
        text.caption(" · ".join(detail for detail in details if detail))
        with button:
            _open_button(invoice, "list")


def _reread_once() -> None:
    """Read the invoices without a total again, once a session for each workspace."""
    key = f"invoices_read_again_{open_workspace_id()}"
    if not st.session_state.get(key):
        records_out_of_invoices()
        reread_incomplete_invoices()
        st.session_state[key] = True


def render_invoices_page(today: date | None = None) -> None:
    today = today or date.today()
    st.title(t("Invoices"))
    try:
        sync_invoices()
        directions_from_file_names()
        _reread_once()
        invoices = list_invoices()
        profile = load_profile()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    selected = st.session_state.get(SELECTED_KEY)
    opened = next((invoice for invoice in invoices if invoice.document_id == selected), None)
    if opened is not None:
        render_invoice_detail(opened, invoices, profile, today)
        return
    st.caption(
        t(
            "The invoices, credit notes, and payment reminders of your inbox. "
            "Their values are read by rules in code, not by AI, and amounts "
            "are added up exactly. An invoice counts as paid only when you say so."
        )
    )
    if not invoices:
        st.info(t("No invoices yet. Add them on the Inbox page."), icon=":material/inbox:")
        return
    render_invoice_summary(invoices)
    render_cash_table(invoices, profile, today)
    _render_due(invoices, today)
    _render_duplicates(invoices)
    st.subheader(t("All invoices"), anchor=False)
    shown = _filtered(invoices)
    st.caption(t("{shown} of {total} document(s)", shown=len(shown), total=len(invoices)))
    settled = balances(shown)
    for invoice in shown:
        _render_row(invoice, invoices, profile, today, settled.get(invoice.document_id))
