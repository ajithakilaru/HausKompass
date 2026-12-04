"""The "Year over year" tab of the Cash flow page: two years compared, with charts and reports to download.

Every figure comes from cash_flow_comparison.py, counted in code with
decimal numbers; nothing here asks the AI model anything or adds anything
up. The same period of both years and the complete years are shown
separately, and a comparison of periods that are not equally whole is
shown only below a warning.
"""

from datetime import date

import pandas as pd
import streamlit as st

from document_assistant import database
from document_assistant.cash_flow import EXPENSE, INCOME
from document_assistant.cash_flow_comparison import (
    FULL_YEAR,
    MEASURE_LABELS,
    MODE_LABELS,
    YEAR_TO_DATE,
    Comparison,
    available_years,
    compare_years,
)
from document_assistant.cash_flow_comparison_charts import (
    category_change_chart,
    category_change_frame,
    cumulative_chart,
    cumulative_frame,
    difference_text,
    monthly_chart,
    monthly_frame,
    percent_text,
)
from document_assistant.cash_flow_comparison_report import comparison_csv, comparison_pdf, note_text, report_name
from document_assistant.cash_flow_dashboard import MONTH_STATUS_LABELS, dashboard_currencies
from document_assistant.cash_flow_plan_ui import category_label
from document_assistant.i18n import t
from document_assistant.invoices import money

KEY = "yoy"


def _key(name: str) -> str:
    return f"{KEY}_{name}"


def _choices(today: date) -> tuple[int, int, str, str, tuple[int, int]] | None:
    years = available_years(today)
    first, second, third = st.columns(3)
    current = first.selectbox(t("Year"), years, index=0, key=_key("current"))
    others = [year for year in years if year != current]
    if not others:
        st.caption(t("Enter transactions of a second year to compare two years."))
        return None
    prior = second.selectbox(
        t("Compared with"),
        others,
        index=others.index(current - 1) if current - 1 in others else 0,
        key=_key("prior"),
    )
    mode = third.radio(
        t("Compare"),
        list(MODE_LABELS),
        format_func=lambda value: t(MODE_LABELS[value]),
        key=_key("mode"),
        horizontal=True,
    )
    first, second, _ = st.columns(3)
    cutoff = (12, 31)
    if mode == YEAR_TO_DATE:
        default = today if today.year in (prior, current) else date(today.year, 12, 31)
        chosen = first.date_input(
            t("Up to (day and month)"),
            value=default,
            format="DD.MM.YYYY",
            key=_key("cutoff"),
            help=t("Both years are counted from 01.01. up to this day and month. 29.02. is 28.02. in other years."),
        )
        day = chosen if isinstance(chosen, date) else default
        cutoff = (day.month, day.day)
    currencies = dashboard_currencies(date(min(prior, current), 1, 1), date(max(prior, current), 12, 31))
    currency = (
        second.selectbox(t("Currency"), currencies, key=_key("currency")) if len(currencies) > 1 else currencies[0]
    )
    return prior, current, mode, currency, cutoff


def _render_totals(comparison: Comparison) -> None:
    currency = comparison.currency
    columns = st.columns(3)
    for column, measure in zip(columns, MEASURE_LABELS):
        change = comparison.total(measure)
        delta = None
        if change.absolute is not None:
            delta = f"{difference_text(change, currency)} ({percent_text(change)})"
        column.metric(
            f"{t(MEASURE_LABELS[measure])} {comparison.current.year}",
            money(change.current, currency),
            delta=delta,
            # More expenses is the worse way.
            delta_color="inverse" if measure == "expense" else "normal",
            help=t("{year}: {amount}", year=comparison.prior.year, amount=money(change.prior, currency)),
        )


def _render_notes(comparison: Comparison) -> None:
    for note in comparison.warnings:
        st.warning(note_text(note), icon=":material/warning:")
    others = [note for note in comparison.notes if not note.warning]
    if others:
        with st.expander(t("Missing or incomplete periods and changes ({count})", count=len(others))):
            for note in others:
                st.caption(note_text(note))


def _render_months(comparison: Comparison, measure: str) -> None:
    title = t(MEASURE_LABELS[measure])
    frame = monthly_frame(comparison, measure)
    if frame.empty:
        st.caption(t("No month of either year has figures."))
    else:
        st.altair_chart(monthly_chart(frame, comparison, title))
    rows = []
    prior, current = comparison.prior.year, comparison.current.year
    for month in comparison.months:
        change = month.change(measure)
        rows.append(
            {
                t("Month"): f"{month.month:02d}",
                str(prior): money(change.prior, comparison.currency) if change.prior is not None else t("N/A"),
                str(current): money(change.current, comparison.currency) if change.current is not None else t("N/A"),
                t("Difference"): difference_text(change, comparison.currency),
                t("Change in %"): percent_text(change),
                t("State {year}", year=prior): t(MONTH_STATUS_LABELS[month.prior.status]) if month.prior else "–",
                t("State {year}", year=current): t(MONTH_STATUS_LABELS[month.current.status]) if month.current else "–",
            }
        )
    with st.expander(t("{measure} by month as a table", measure=title)):
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def _render_categories(comparison: Comparison) -> None:
    currency = comparison.currency
    leaders = comparison.growth_leaders()
    st.markdown(f"**{t('Highest expense growth')}**")
    if leaders:
        for row in leaders:
            st.markdown(
                f":orange[**{category_label(row.name)}**] · {difference_text(row.change, currency)} "
                f"({percent_text(row.change)}) · {money(row.change.prior, currency)} → "
                f"{money(row.change.current, currency)}"
            )
    else:
        st.caption(t("No expense category is higher than in {year}.", year=comparison.prior.year))
    frame = category_change_frame(comparison)
    if not frame.empty:
        st.markdown(f"**{t('Change of each expense category')}**")
        st.altair_chart(category_change_chart(frame, comparison))
    for kind, title in ((INCOME, t("Income by category")), (EXPENSE, t("Expenses by category"))):
        rows = comparison.of_kind(kind)
        if not rows:
            continue
        with st.expander(title):
            for row in rows:
                name = category_label(row.name)
                if row.former_names:
                    name += " · " + t("formerly {names}", names=", ".join(row.former_names))
                st.markdown(
                    f"**{name}** · {money(row.change.prior, currency)} → {money(row.change.current, currency)} · "
                    f"{difference_text(row.change, currency)} ({percent_text(row.change)})"
                )


def _render_downloads(comparison: Comparison) -> None:
    first, second, _ = st.columns([1, 1, 2])
    first.download_button(
        t("Download CSV"),
        comparison_csv(comparison).encode("utf-8"),
        file_name=report_name(comparison, "csv"),
        mime="text/csv",
        key=_key(f"csv_{comparison.mode}"),
        icon=":material/table:",
    )
    second.download_button(
        t("Download PDF"),
        comparison_pdf(comparison),
        file_name=report_name(comparison, "pdf"),
        mime="application/pdf",
        key=_key(f"pdf_{comparison.mode}"),
        icon=":material/picture_as_pdf:",
    )


def render_comparison(comparison: Comparison) -> None:
    prior, current = comparison.prior, comparison.current
    st.caption(
        t(
            "{current}: {current_from} – {current_to} · {prior}: {prior_from} – {prior_to}",
            current=current.year,
            current_from=f"{current.start:%d.%m.%Y}",
            current_to=f"{current.end:%d.%m.%Y}",
            prior=prior.year,
            prior_from=f"{prior.start:%d.%m.%Y}",
            prior_to=f"{prior.end:%d.%m.%Y}",
        )
    )
    _render_notes(comparison)
    if not prior.transactions and not current.transactions:
        st.info(
            t("Neither year has transactions in this period: there is nothing to compare."),
            icon=":material/query_stats:",
        )
        return
    _render_totals(comparison)
    measure = st.radio(
        t("Show"),
        list(MEASURE_LABELS),
        format_func=lambda value: t(MEASURE_LABELS[value]),
        key=_key(f"measure_{comparison.mode}"),
        horizontal=True,
    )
    _render_months(comparison, measure)
    st.markdown(f"**{t('Operating net cash flow added up month by month')}**")
    st.altair_chart(cumulative_chart(cumulative_frame(comparison), comparison))
    _render_categories(comparison)
    _render_downloads(comparison)


def render_year_comparison(today: date) -> None:
    st.caption(
        t(
            "Operating cash flow of two years, compared month by month and by category. Internal transfers, owner "
            "contributions, private withdrawals, and loans are not in it. Every figure is counted in code."
        )
    )
    try:
        chosen = _choices(today)
        if chosen is None:
            return
        prior, current, mode, currency, cutoff = chosen
        comparison = compare_years(prior, current, today, mode, cutoff, currency)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if mode == FULL_YEAR:
        st.subheader(t("Complete years"), anchor=False)
    else:
        st.subheader(t("Same period of both years"), anchor=False)
    render_comparison(comparison)
