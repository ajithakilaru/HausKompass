"""The "Overview" tab of the Cash flow page: the dashboard of a period, with charts and a drill-down.

Every figure comes from cash_flow_dashboard.py, counted in code with decimal
numbers; nothing here asks the AI model anything or adds anything up.
Planned entries are shown apart, below, and are in no figure of the period.
"""

from datetime import date
from decimal import Decimal

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.business_insights import CUSTOM
from document_assistant.cash_flow import (
    CATEGORY_LABELS,
    PAYMENT_METHOD_LABELS,
    SIGNS,
    TYPE_LABELS,
    CashFlowError,
    Transaction,
)
from document_assistant.cash_flow_categories import KIND_LABELS, list_categories
from document_assistant.cash_flow_charts import (
    OTHER,
    PICK,
    category_bars,
    category_donut,
    category_frame,
    cumulative_area,
    monthly_bars,
    monthly_frame,
    net_frame,
    net_line,
)
from document_assistant.cash_flow_dashboard import (
    LAST_3_MONTHS,
    MONTH_STATUS_LABELS,
    PERIOD_LABELS,
    CashFlowDashboard,
    DashboardFilter,
    build_cash_flow_dashboard,
    category_transactions,
    dashboard_currencies,
    period_range,
    upcoming_planned,
)
from document_assistant.cash_flow_plan_ui import category_label
from document_assistant.i18n import t
from document_assistant.invoices import money

KEY = "cashdash"
NONE = "__none__"
SHOWN_PLANNED = 8


def _key(name: str) -> str:
    return f"{KEY}_{name}"


def _amount(value: Decimal | None, currency: str) -> str:
    """An amount, or a dash where there is no figure: no figure is not 0."""
    return "–" if value is None else money(value, currency)


def _signed(transaction: Transaction) -> str:
    mark = {1: "+", -1: "−", 0: "↔"}[SIGNS[transaction.transaction_type]]
    return f"{mark} {money(transaction.amount, transaction.currency)}"


def _filters(today: date) -> DashboardFilter | None:
    first, second, third, fourth = st.columns(4)
    preset = first.selectbox(
        t("Period"),
        list(PERIOD_LABELS),
        index=list(PERIOD_LABELS).index(LAST_3_MONTHS),
        format_func=lambda value: t(PERIOD_LABELS[value]),
        key=_key("period"),
    )
    start = end = None
    if preset == CUSTOM:
        start = second.date_input(t("From"), value=None, format="DD.MM.YYYY", key=_key("from"))
        end = third.date_input(t("To"), value=None, format="DD.MM.YYYY", key=_key("to"))
    # Every filter is drawn before the range is checked, so an unfinished range keeps the other choices.
    range_column, currency_column = second, fourth
    first, second = st.columns(2)
    names = {
        category.category_id: f"{category_label(category.name)} ({t(KIND_LABELS[category.kind])})"
        for category in list_categories(include_archived=True)
    }
    categories = first.multiselect(
        t("Categories"),
        list(names),
        format_func=lambda value: names[value],
        key=_key("categories"),
        placeholder=t("All categories"),
    )
    methods = ["", *PAYMENT_METHOD_LABELS]
    chosen = second.multiselect(
        t("Payment methods"),
        methods,
        format_func=lambda value: t(PAYMENT_METHOD_LABELS[value]) if value else t("Not stated"),
        key=_key("methods"),
        placeholder=t("All payment methods"),
    )
    try:
        date_from, date_to = period_range(preset, today, start, end)
    except CashFlowError as error:
        for problem in error.problems.values():
            st.caption(t(problem))
        return None
    if preset != CUSTOM:
        range_column.caption(f"{date_from:%d.%m.%Y} – {date_to:%d.%m.%Y}")
    currencies = dashboard_currencies(date_from, date_to)
    currency = (
        currency_column.selectbox(t("Currency"), currencies, key=_key("currency"))
        if len(currencies) > 1
        else currencies[0]
    )
    return DashboardFilter(date_from, date_to, currency, tuple(categories), tuple(chosen))


def _render_gaps(dashboard: CashFlowDashboard) -> None:
    for gap in dashboard.gaps:
        st.caption(":material/info: " + t(gap.message, **dict(gap.values)))


def _render_metrics(dashboard: CashFlowDashboard) -> None:
    currency = dashboard.wanted.currency
    first, second, third, fourth = st.columns(4)
    first.metric(
        t("Cash received"),
        money(dashboard.received, currency),
        help=t("Operating income, owner contributions, and loan receipts. Internal transfers are not in it."),
    )
    second.metric(
        t("Cash paid"),
        money(dashboard.paid, currency),
        help=t("Operating expenses, private withdrawals, and loan repayments. Internal transfers are not in it."),
    )
    third.metric(t("Net cash flow"), money(dashboard.net, currency))
    balance = dashboard.closing_balance
    fourth.metric(
        t("Closing balance"),
        _amount(balance.amount if balance else None, currency),
        help=t("The balance at the end of {date}.", date=f"{balance.on:%d.%m.%Y}") if balance else None,
    )
    months = len(dashboard.complete_months)
    first, second, third = st.columns([1, 1, 2])
    help_text = (
        t("Over {count} whole month(s) that have ended.", count=months)
        if months
        else t("No whole month of this period has ended yet.")
    )
    first.metric(t("Average received per month"), _amount(dashboard.average_received, currency), help=help_text)
    second.metric(t("Average paid per month"), _amount(dashboard.average_paid, currency), help=help_text)
    third.caption(
        t(
            "Of it: operating income {income} and operating expenses {expenses}, the operating result "
            "{result}. Internal transfers of {transfers} are in no figure.",
            income=money(dashboard.operating_income, currency),
            expenses=money(dashboard.operating_expense, currency),
            result=money(dashboard.operating_income - dashboard.operating_expense, currency),
            transfers=money(dashboard.transfers, currency),
        )
    )


def _picked(event: object) -> str:
    """The category clicked in a chart, or ""."""
    selection = getattr(event, "selection", None) or (event.get("selection") if isinstance(event, dict) else None)
    picked = (selection or {}).get(PICK) or []
    return str(picked[0].get("Id", "")) if picked and isinstance(picked[0], dict) else ""


def _render_charts(dashboard: CashFlowDashboard) -> list[str]:
    """The charts; return the category clicked in one, if any."""
    currency = dashboard.wanted.currency
    months, nets = monthly_frame(dashboard), net_frame(dashboard)
    first, second = st.columns(2)
    with first:
        st.markdown(f"**{t('Income and expenses by month')}**")
        st.altair_chart(monthly_bars(months))
    with second:
        st.markdown(f"**{t('Net cash flow by month')}**")
        st.altair_chart(net_line(nets))
    st.markdown(f"**{t('Cumulative net cash movement')}**")
    st.caption(t("Net cash flow added up month by month from the start of the period."))
    st.altair_chart(cumulative_area(nets))
    if any(not flow.has_figures for flow in dashboard.months):
        st.caption(t("Months without figures (before your first entry, or ahead) are left out, not drawn as 0."))
    picked = []
    first, second = st.columns(2)
    for column, title, rows, chart, key in (
        (first, t("Expenses by category"), dashboard.expense_categories, category_donut, "expense_chart"),
        (second, t("Income by category"), dashboard.income_categories, category_bars, "income_chart"),
    ):
        with column:
            st.markdown(f"**{title}**")
            if not rows:
                st.caption(t("None in this period."))
                continue
            event = st.altair_chart(chart(category_frame(rows, currency)), on_select="rerun", key=_key(key))
            picked.append(_picked(event))
    return [found for found in picked if found and found != OTHER]


def _render_table(dashboard: CashFlowDashboard) -> None:
    currency = dashboard.wanted.currency
    with st.expander(t("The figures as a table")):
        rows = [
            {
                t("Month"): f"{flow.month:%m.%Y}",
                t("Status"): t(MONTH_STATUS_LABELS[flow.status]),
                t("Cash received"): money(flow.received, currency) if flow.has_figures else "–",
                t("Cash paid"): money(flow.paid, currency) if flow.has_figures else "–",
                t("Net cash flow"): money(flow.net, currency) if flow.has_figures else "–",
                t("Cumulative net cash movement"): _amount(flow.cumulative, currency),
            }
            for flow in dashboard.months
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        for kind, found in ((t("Income"), dashboard.income_categories), (t("Expense"), dashboard.expense_categories)):
            for row in found:
                st.caption(
                    f"{kind} · {category_label(row.name)} · {money(row.total, currency)} · "
                    + f"{row.share} %".replace(".", ",")
                    + " · "
                    + t("{count} transaction(s)", count=row.count)
                )


def _render_drill_down(dashboard: CashFlowDashboard, picked: list[str]) -> None:
    st.subheader(t("Transactions of a category"), anchor=False)
    rows = [*dashboard.income_categories, *dashboard.expense_categories]
    if not rows:
        st.caption(t("No income or expenses in this period."))
        return
    options = {NONE: t("Choose a category"), **{row.category_id: category_label(row.name) for row in rows}}
    state = st.session_state
    # A click in a chart picks the category; only a new click changes the choice.
    if picked and picked[-1] in options and picked[-1] != state.get(_key("last_pick")):
        state[_key("drill")] = picked[-1]
        state[_key("last_pick")] = picked[-1]
    if state.get(_key("drill")) not in options:
        state[_key("drill")] = NONE
    chosen = st.selectbox(
        t("Category"),
        list(options),
        format_func=lambda value: options[value],
        key=_key("drill"),
        help=t("Or click a category in a chart."),
    )
    if chosen == NONE:
        return
    found = category_transactions(dashboard, chosen)
    row = next(row for row in rows if row.category_id == chosen)
    st.caption(t("{count} transaction(s)", count=row.count) + " · " + money(row.total, dashboard.wanted.currency))
    for transaction in found:
        parts = [
            f"**{transaction.transaction_date:%d.%m.%Y}**",
            t(TYPE_LABELS[transaction.transaction_type]),
            f"**{_signed(transaction)}**",
            transaction.counterparty,
            transaction.description,
            t(PAYMENT_METHOD_LABELS[transaction.payment_method]) if transaction.payment_method else "",
        ]
        st.markdown(" · ".join(part for part in parts if part))


def _render_upcoming(today: date, currency: str) -> None:
    st.subheader(t("Upcoming planned entries"), anchor=False)
    st.caption(
        t(
            "What you expect, from your recurring entries: not what happened. These are in no figure above "
            "and nothing is booked by itself."
        )
    )
    try:
        upcoming = upcoming_planned(today, currency)
    except CashFlowError as error:
        st.caption(t(str(error)))
        return
    if not upcoming.entries:
        st.caption(t("Nothing planned up to {date}.", date=f"{upcoming.until:%d.%m.%Y}"))
        return
    totals = upcoming.totals
    if totals is not None:
        st.caption(
            t(
                "Up to {date}: {count} planned, expected in {incoming}, expected out {outgoing}.",
                date=f"{upcoming.until:%d.%m.%Y}",
                count=totals.count,
                incoming=money(totals.operating_income + totals.other_incoming, currency),
                outgoing=money(totals.operating_expense + totals.other_outgoing, currency),
            )
        )
    for entry in upcoming.entries[:SHOWN_PLANNED]:
        rule = entry.recurrence
        parts = [
            f"**{entry.planned_date:%d.%m.%Y}**",
            t(TYPE_LABELS[rule.transaction_type]),
            money(rule.amount, rule.currency),
            category_label(rule.category_name or CATEGORY_LABELS.get(rule.category, "")),
            rule.counterparty,
            ":orange[" + t("Overdue, not booked") + "]" if entry.overdue(today) else "",
        ]
        st.markdown(" · ".join(part for part in parts if part))
    if len(upcoming.entries) > SHOWN_PLANNED:
        st.caption(t("More on the tab “Planned and recurring”."))


def render_cash_flow_dashboard(today: date) -> None:
    st.caption(t("Every figure is counted in code from the transactions you entered. No AI calculates anything here."))
    try:
        wanted = _filters(today)
        if wanted is None:
            return
        dashboard = build_cash_flow_dashboard(wanted, today)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if not dashboard.has_data:
        st.info(
            t(
                "No transactions in this period. That is no data, not 0: nothing was entered for {start} – {end}.",
                start=f"{wanted.date_from:%d.%m.%Y}",
                end=f"{wanted.date_to:%d.%m.%Y}",
            ),
            icon=":material/query_stats:",
        )
        _render_gaps(dashboard)
    else:
        st.caption(
            t(
                "Figures for {start} – {end}, the period chosen above.",
                start=f"{wanted.date_from:%d.%m.%Y}",
                end=f"{wanted.date_to:%d.%m.%Y}",
            )
        )
        _render_metrics(dashboard)
        _render_gaps(dashboard)
        picked = _render_charts(dashboard)
        _render_table(dashboard)
        _render_drill_down(dashboard, picked)
    _render_upcoming(today, wanted.currency)
