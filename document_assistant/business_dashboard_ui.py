"""The first page of a business workspace: its documents, invoices, deadlines, and costs at a glance.

A workspace without a business profile is asked for it here first. Every
figure is computed in code from the workspace's own database
(business_insights.py); nothing here calls a model. The page says what
its figures are: sums of uploaded invoices and what the person marked as
paid. It is not bookkeeping and not a cash-flow statement, and it does
not call itself one.

The layout is the app's own: Streamlit columns, which stand side by side
on a wide screen and stack on a narrow one.
"""

from collections.abc import Callable
from datetime import date
from decimal import Decimal
from functools import partial

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.business_actions_ui import (
    completed_text,
    done_button,
    event_title,
    load_events,
    render_action_summary,
    show_notice,
)
from document_assistant.business_documents import CATEGORY_LABELS, REVIEW_LABELS, BusinessDocument
from document_assistant.business_events import COMPLETED, SNOOZED, TO_DO, BusinessEvent, EventChange, completions
from document_assistant.business_export_ui import render_export
from document_assistant.business_insights import (
    ALL_TIME,
    CUSTOM,
    RANGE_LABELS,
    Comparison,
    Dashboard,
    DirectionFigures,
    build_dashboard,
    range_of,
)
from document_assistant.business_profile import (
    ANSWER_LABELS,
    FIELD_BY_NAME,
    TYPE_LABELS,
    load_profile,
)
from document_assistant.business_profile_ui import render_profile_form
from document_assistant.calendar_store import (
    CalendarEvent,
    list_calendar_events,
    set_calendar_event_done,
    set_repetition_done,
)
from document_assistant.calendar_ui import done_text, when_due
from document_assistant.contracts import COST_LABELS, PERIOD_LABELS
from document_assistant.contracts_ui import contract_title, load_contracts, render_contract_summary
from document_assistant.conversation_store import list_conversations
from document_assistant.document_store import list_documents
from document_assistant.i18n import t
from document_assistant.invoices import KIND_LABELS, STATUS_LABELS, TREATMENT_LABELS, Invoice, money
from document_assistant.invoices_ui import render_invoice_summary
from document_assistant.source_preview import render_document_preview, source_link
from document_assistant.workspaces import Workspace

# The deadlines listed; the calendar page shows all of them.
NEXT_DEADLINES = 5
# The latest things done that the dashboard lists; the Action center and the calendar have all.
MOST_COMPLETED = 20
NOT_ACCOUNTING = (
    "An overview of the documents you uploaded and of what you marked as paid. "
    "It is not bookkeeping, not a tax return, and not a cash-flow statement: "
    "it knows no payment you did not confirm and no invoice you did not upload."
)
# Where the library chat takes a question that was asked somewhere else (chat_ui.py).
QUESTION_KEY = "library_conversation_id_asked"


def _show_document(document_id: str, key: str) -> None:
    render_document_preview(document_id, 1, "", key=key)


def _document_link(document_id: str, key: str) -> None:
    source_link(t("Open the document"), key, partial(_show_document, document_id, f"{key}_view"))


def _render_question(ask: Callable[[str], None] | None) -> None:
    with st.form("dashboard_question", border=False):
        text, button = st.columns([5, 1], vertical_alignment="bottom")
        question = text.text_input(
            t("Ask about your business documents"),
            placeholder=t("Which supplier invoices are due this month?"),
            max_chars=500,
            key="dashboard_question_text",
        )
        sent = button.form_submit_button(t("Ask"), width="stretch")
    if sent and question.strip():
        # The chat on the Documents page asks it like a typed question, in this workspace.
        st.session_state[QUESTION_KEY] = question.strip()
        if ask is not None:
            ask(question.strip())
        else:
            st.info(t("Open the Documents page: the assistant answers your question there."))


def _render_filters(today: date) -> tuple[date | None, date | None, list[str]]:
    period, first, last, categories = st.columns([2, 2, 2, 4])
    preset = period.selectbox(
        t("Period"), list(RANGE_LABELS), format_func=lambda key: t(RANGE_LABELS[key]), key="dashboard_period"
    )
    start, end = range_of(preset, today)
    if preset == CUSTOM:
        start = first.date_input(t("From"), value=date(today.year, 1, 1), format="DD.MM.YYYY", key="dashboard_from")
        end = last.date_input(t("To"), value=today, format="DD.MM.YYYY", key="dashboard_to")
    elif preset != ALL_TIME and start and end:
        first.caption(f"{start:%d.%m.%Y} – {end:%d.%m.%Y}")
    chosen = categories.multiselect(
        t("Categories"),
        list(CATEGORY_LABELS),
        format_func=lambda key: t(CATEGORY_LABELS[key]),
        placeholder=t("All categories"),
        key="dashboard_categories",
    )
    return start, end, chosen


def _render_invoiced_and_paid(incoming: DirectionFigures, outgoing: DirectionFigures) -> None:
    st.subheader(t("Invoiced, and what you marked as paid"), anchor=False)
    rows = (
        (t("Customer invoices (revenue invoiced)"), outgoing, t("Marked as received by you")),
        (t("Supplier invoices (costs invoiced)"), incoming, t("Marked as paid by you")),
    )
    for title, figures, paid_label in rows:
        first, second, third, fourth = st.columns(4)
        first.metric(title, money(figures.gross), help=t("Gross, by invoice date; credit notes are subtracted."))
        second.metric(paid_label, money(figures.marked_paid))
        third.metric(t("Marked as open by you"), money(figures.confirmed_open))
        fourth.metric(
            t("No status yet (estimate)"),
            money(figures.without_status),
            help=t("Invoices you have not given a payment status. Whether they are paid is not known."),
        )
    st.caption(
        t(
            "Confirmed values are your own entries on the Invoices page, not payments seen at a bank. "
            "An invoiced amount is not a received payment."
        )
    )


def _render_vat(dashboard: Dashboard) -> None:
    st.subheader(t("Costs by VAT treatment"), anchor=False)
    if not dashboard.vat_rows:
        st.caption(t("No supplier invoices in this period."))
        return
    st.dataframe(
        pd.DataFrame(
            {
                t("VAT treatment"): [t(TREATMENT_LABELS[row.treatment]) for row in dashboard.vat_rows],
                t("Invoices"): [row.count for row in dashboard.vat_rows],
                t("Net amount"): [money(row.net) for row in dashboard.vat_rows],
                t("Tax amount"): [money(row.vat) for row in dashboard.vat_rows],
                t("Total amount"): [money(row.gross) for row in dashboard.vat_rows],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        t(
            "Net, VAT, and gross as the supplier invoices state them, by the VAT treatment each one states. "
            "Whether VAT can be deducted is not decided here."
        )
    )


def _delta(comparison: Comparison) -> str | None:
    return money(comparison.change) if comparison.change else None


def _render_comparisons(dashboard: Dashboard) -> None:
    st.subheader(t("Compared with before"), anchor=False)
    first, second, third, fourth = st.columns(4)
    previous = t("Change from the period before; by invoice date, gross.")
    first.metric(
        t("Costs invoiced this month"),
        money(dashboard.month_incoming.current),
        _delta(dashboard.month_incoming),
        delta_color="inverse",
        help=previous,
    )
    second.metric(
        t("Revenue invoiced this month"),
        money(dashboard.month_outgoing.current),
        _delta(dashboard.month_outgoing),
        help=previous,
    )
    third.metric(
        t("Costs invoiced this year"),
        money(dashboard.year_incoming.current),
        _delta(dashboard.year_incoming),
        delta_color="inverse",
        help=previous,
    )
    fourth.metric(
        t("Revenue invoiced this year"),
        money(dashboard.year_outgoing.current),
        _delta(dashboard.year_outgoing),
        help=previous,
    )
    st.caption(t("This month against last month; this year up to today against the same days of last year."))
    if any(incoming or outgoing for _, incoming, outgoing in dashboard.months):
        chart = pd.DataFrame(
            {
                t("Costs invoiced"): [float(incoming) for _, incoming, _ in dashboard.months],
                t("Revenue invoiced"): [float(outgoing) for _, _, outgoing in dashboard.months],
            },
            index=[month for month, _, _ in dashboard.months],
        )
        st.bar_chart(chart, stack=False, height=260)


def _party(invoice: Invoice) -> str:
    return invoice.value("customer" if invoice.direction == "outgoing" else "supplier")


def _render_invoice_table(invoices: list[Invoice]) -> None:
    st.subheader(t("Invoice status"), anchor=False)
    if not invoices:
        st.caption(t("No invoices in this period."))
        return
    ordered = sorted(invoices, key=lambda invoice: (invoice.value("invoice_date"), invoice.filename), reverse=True)

    def day(invoice: Invoice, name: str) -> str:
        found = invoice.day(name)
        return f"{found:%d.%m.%Y}" if found else ""

    def amount(invoice: Invoice, name: str) -> str:
        return money(invoice.amount(name), invoice.currency)

    st.dataframe(
        pd.DataFrame(
            {
                t("Document"): [invoice.filename for invoice in ordered],
                t("Kind of document"): [t(KIND_LABELS[invoice.kind]) for invoice in ordered],
                t("Invoice number"): [invoice.value("number") for invoice in ordered],
                t("Supplier or customer"): [_party(invoice) for invoice in ordered],
                t("Invoice date"): [day(invoice, "invoice_date") for invoice in ordered],
                t("Due date"): [day(invoice, "due_date") for invoice in ordered],
                t("Net amount"): [amount(invoice, "net") for invoice in ordered],
                t("Tax amount"): [amount(invoice, "vat_amount") for invoice in ordered],
                t("Total amount"): [amount(invoice, "gross") for invoice in ordered],
                t("VAT treatment"): [t(TREATMENT_LABELS[invoice.vat_treatment]) for invoice in ordered],
                t("Payment status"): [t(STATUS_LABELS[invoice.payment_status]) for invoice in ordered],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    names = {invoice.document_id: invoice.filename for invoice in ordered}
    choice, link = st.columns([4, 2], vertical_alignment="bottom")
    chosen = choice.selectbox(
        t("Original document"), [*names], format_func=lambda key: names[key], key="dashboard_invoice"
    )
    if chosen:
        with link:
            _document_link(chosen, f"dashboard_invoice_{chosen[:12]}")


def _event_line(event: BusinessEvent, today: date) -> str:
    left = event.days_until(today)
    when = f"**{event.due_date:%d.%m.%Y}** ({when_due(left)})" if event.due_date and left is not None else ""
    return " · ".join(part for part in (when, event_title(event), f"📄 {event.filename}") if part)


def _render_events(title: str, events: list[BusinessEvent], today: date, empty: str, key: str) -> None:
    st.subheader(title, anchor=False)
    if not events:
        st.caption(empty)
    for number, event in enumerate(events[:NEXT_DEADLINES]):
        text, done, link = st.columns([5, 1, 1], vertical_alignment="center")
        text.markdown(_event_line(event, today))
        if event.status_on(today) == TO_DO:
            with done:
                done_button(event, today, f"{key}_done_{event.event_id}")
        with link:
            _document_link(event.document_id, f"{key}_{number}")
    if len(events) > NEXT_DEADLINES:
        st.caption(t("{count} more on the Action center page.", count=len(events) - NEXT_DEADLINES))


def _calendar_done(event: CalendarEvent) -> None:
    # A repeating deadline is done for its date shown; its next date stays open.
    if event.repeats:
        set_repetition_done(event.event_id, event.due_date)
    else:
        set_calendar_event_done(event.event_id, True)


def _render_next_deadlines(deadlines: list[CalendarEvent], today: date) -> None:
    """The deadlines added to the calendar from a letter, each with Done."""
    st.subheader(t("Next deadlines"), anchor=False)
    for event in sorted(deadlines, key=lambda event: event.due_date)[:NEXT_DEADLINES]:
        text, done = st.columns([6, 1], vertical_alignment="center")
        text.markdown(
            f"**{event.due_date:%d.%m.%Y}** ({when_due(event.days_until(today))}) · {event.title} · 📄 {event.filename}"
        )
        done.button(
            t("Done"),
            key=f"dashboard_deadline_done_{event.event_id}",
            on_click=_calendar_done,
            args=(event,),
            help=t("You have dealt with it. It moves to Completed, with the date and time."),
        )


def _render_completed(
    events: list[BusinessEvent], done: dict[int, EventChange], deadlines: list[CalendarEvent], today: date
) -> None:
    """What was done, the latest first, with the date and time it was done."""
    lines = [
        (done[event.event_id].changed_at, f"{completed_text(done[event.event_id])} · {_event_line(event, today)}")
        for event in events
        if event.status_on(today) == COMPLETED and event.event_id in done
    ] + [
        (deadline.done_at or "", f"✅ {done_text(deadline)} · {deadline.title} · 📄 {deadline.filename}")
        for deadline in deadlines
        if deadline.done or deadline.done_at
    ]
    if not lines:
        return
    with st.expander(t("Completed ({count})").format(count=len(lines))):
        for _, line in sorted(lines, key=lambda found: found[0], reverse=True)[:MOST_COMPLETED]:
            st.markdown(line)


def _render_recurring(dashboard: Dashboard) -> None:
    st.subheader(t("Recurring business expenses"), anchor=False)
    expenses = [cost for cost in dashboard.recurring if not cost.income]
    if not expenses:
        st.caption(t("No contract here states a recurring cost."))
        return
    for number, cost in enumerate(expenses):
        fact = cost.held.fact
        stated = f"{money(Decimal(fact.value))} ({t(PERIOD_LABELS[fact.period])})"
        text, link = st.columns([5, 1])
        text.markdown(f"**{t(COST_LABELS[fact.name])}**: {stated} · {contract_title(cost.contract)}")
        text.caption(f"📄 {cost.held.source.filename}: “{fact.quote}”")
        with link:
            _document_link(cost.held.source.document_id, f"dashboard_cost_{number}")
    projected = sum((cost.per_year for cost in expenses if cost.per_year is not None), Decimal(0))
    unknown = sum(1 for cost in expenses if cost.per_year is None)
    first, second = st.columns(2)
    first.metric(
        t("Per year (estimate)"),
        money(projected),
        help=t("Projected from the amounts and periods the contracts state. Not what was paid."),
    )
    if unknown:
        second.caption(t("{count} cost(s) state no period and are not in the estimate.", count=unknown))
    st.caption(t("As the contracts state them; whether an amount includes VAT is on the document."))


def _render_documents(title: str, documents: list[BusinessDocument], empty: str, key: str) -> None:
    st.subheader(title, anchor=False)
    if not documents:
        st.caption(empty)
    for number, document in enumerate(documents):
        text, link = st.columns([5, 1])
        added = date.fromisoformat(document.added_at[:10])
        text.markdown(
            f"**{added:%d.%m.%Y}** · 📄 {document.filename} · {t(CATEGORY_LABELS[document.category])} · "
            f"{t(REVIEW_LABELS[document.review_status])}"
        )
        with link:
            _document_link(document.document_id, f"{key}_{number}")


def render_business_dashboard(
    workspace: Workspace,
    user_id: str,
    today: date | None = None,
    ask: Callable[[str], None] | None = None,
) -> None:
    """The dashboard. ask opens the chat with a question typed here; without it, the page says where to go."""
    today = today or date.today()
    # Wide, so the tables and the figures side by side fit without being cut off.
    st.set_page_config(layout="wide")
    st.title(workspace.name)
    try:
        profile = load_profile()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if profile is None:
        st.subheader(t("Set up your business profile"), anchor=False)
        render_profile_form(user_id)
        return
    st.caption(
        t("Business workspace. Its documents, deadlines, and conversations are kept apart from your personal ones.")
    )
    # As entered by the user; the three are separate entries.
    st.markdown(
        f"{t(TYPE_LABELS[profile.business_type])} · "
        f"{t(FIELD_BY_NAME['small_business'].label)}: {t(ANSWER_LABELS[profile.small_business])}"
    )
    try:
        documents = list_documents()
        deadlines = list_calendar_events()
        open_deadlines = [event for event in deadlines if not event.done]
        # Brought up to date with the documents first, so the count is right on the first visit too.
        events = load_events(today)
        done = completions()
        conversations = list_conversations()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    first, second, third = st.columns(3)
    first.metric(t("Saved documents"), len(documents))
    # The calendar's own deadlines and the Action center's that are not done or dismissed.
    open_actions = [event for event in events if event.status_on(today) in (TO_DO, SNOOZED)]
    second.metric(t("Open deadlines"), len(open_deadlines) + len(open_actions))
    third.metric(t("Conversations"), len(conversations))
    if not documents:
        st.info(
            t("Nothing is saved in this workspace yet. Upload a letter on the Documents page."),
            icon=":material/upload_file:",
        )
        return

    _render_question(ask)
    start, end, categories = _render_filters(today)
    try:
        dashboard = build_dashboard(today, start, end, categories)
        contracts, findings = load_contracts()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    st.caption(t(NOT_ACCOUNTING))
    st.caption(
        t(
            "{shown} of {total} business document(s) match the period and the categories. "
            "Invoices are counted by their invoice date, other documents by the day they were added.",
            shown=len(dashboard.documents),
            total=dashboard.all_documents,
        )
    )

    # One tab for each kind of figure, so the page is not one long column; what is due comes first.
    due, invoice_tab, contract_tab, document_tab = st.tabs(
        [t("What is due"), t("Invoices"), t("Contracts & costs"), t("Documents")]
    )
    with due:
        show_notice()
        to_do = [event for event in events if event.status_on(today) == TO_DO]
        if to_do:
            st.subheader(t("Action center"), anchor=False)
            render_action_summary(events, today)
        _render_events(
            t("Upcoming deadlines"),
            dashboard.upcoming,
            today,
            t("Nothing is due in the next 30 days."),
            "dashboard_due",
        )
        # Deadlines added to the calendar from a letter; those of the Action center are listed above.
        if open_deadlines:
            _render_next_deadlines(open_deadlines, today)
        _render_completed(events, done, deadlines, today)
    with invoice_tab:
        _render_invoices(dashboard)
    with contract_tab:
        _render_events(
            t("Contract renewals"),
            dashboard.renewals,
            today,
            t("No contract here states an end, a renewal, or a last day to cancel."),
            "dashboard_renewal",
        )
        _render_recurring(dashboard)
        if contracts:
            st.subheader(t("Contracts & insurance"), anchor=False)
            render_contract_summary(contracts, findings)
    with document_tab:
        _render_documents(
            t("Documents requiring review"),
            dashboard.needs_review,
            t("No document is waiting for your review."),
            "dashboard_review",
        )
        _render_documents(t("Recent document activity"), dashboard.recent, "", "dashboard_recent")
    render_export(start, end, categories)


def _render_invoices(dashboard: Dashboard) -> None:
    if not dashboard.has_invoices:
        st.caption(t("No invoice is saved in this workspace yet."))
        return
    st.subheader(t("Invoices"), anchor=False)
    render_invoice_summary(dashboard.invoices)
    if dashboard.undated:
        st.caption(
            t(
                "{count} invoice(s) state no invoice date and are in no dated figure: {names}",
                count=len(dashboard.undated),
                names=", ".join(invoice.filename for invoice in dashboard.undated),
            )
        )
    _render_invoiced_and_paid(dashboard.incoming, dashboard.outgoing)
    _render_vat(dashboard)
    _render_comparisons(dashboard)
    _render_invoice_table(dashboard.invoices)
