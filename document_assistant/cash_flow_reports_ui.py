"""The "Reports" tab of the Cash flow page: management cash-flow reports of a period, to download.

The reports are made in cash_flow_reports.py from the same figures as the
dashboard. This module only chooses the period and offers the files. The
label on top says what the reports are and what they are not.
"""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.business_insights import CUSTOM, LAST_YEAR, THIS_YEAR
from document_assistant.cash_flow import CashFlowError
from document_assistant.cash_flow_comparison_report import REPORT_LABEL, REPORT_TITLE
from document_assistant.cash_flow_dashboard import PERIOD_LABELS, dashboard_currencies, period_range
from document_assistant.cash_flow_reports import (
    ReportPeriod,
    annual_csv,
    build_report,
    category_csv,
    file_name,
    manifest_json,
    monthly_csv,
    report_bundle,
    report_pdf,
)
from document_assistant.i18n import t

KEY = "cfr"
PRESETS = (THIS_YEAR, LAST_YEAR, CUSTOM)
# The download buttons. In English; translated where shown.
MONTHLY_LABEL = "Monthly cash flow (CSV)"
ANNUAL_LABEL = "Annual income and expenses (CSV)"
CATEGORIES_LABEL = "Expenses by category (CSV)"
MANIFEST_LABEL = "Supporting documents (JSON)"
FILE_LABELS = (MONTHLY_LABEL, ANNUAL_LABEL, CATEGORIES_LABEL, MANIFEST_LABEL)


def _key(name: str) -> str:
    return f"{KEY}_{name}"


def _period(today: date) -> ReportPeriod:
    first, second, third = st.columns(3)
    preset = first.selectbox(
        t("Period"), PRESETS, format_func=lambda value: t(PERIOD_LABELS[value]), key=_key("preset")
    )
    start = end = None
    if preset == CUSTOM:
        chosen = second.date_input(
            t("From – to"),
            value=(date(today.year, 1, 1), today),
            format="DD.MM.YYYY",
            key=_key("range"),
        )
        if isinstance(chosen, tuple) and len(chosen) == 2:
            start, end = chosen
    date_from, date_to = period_range(preset, today, start, end)
    currencies = dashboard_currencies(date_from, date_to)
    currency = (
        third.selectbox(t("Currency"), currencies, key=_key("currency")) if len(currencies) > 1 else currencies[0]
    )
    return ReportPeriod(date_from, date_to, today, currency)


def render_reports(today: date) -> None:
    st.warning(f"**{t(REPORT_TITLE)}** · {t(REPORT_LABEL)}", icon=":material/gavel:")
    try:
        period = _period(today)
        report = build_report(period)
    except CashFlowError as error:
        st.info("; ".join(t(message) for message in error.problems.values()), icon=":material/info:")
        return
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    st.caption(
        t(
            "{start} – {end} · {count} transaction(s) · amounts in {currency}",
            start=f"{period.date_from:%d.%m.%Y}",
            end=f"{period.date_to:%d.%m.%Y}",
            count=len(report.transactions),
            currency=period.currency,
        )
    )
    whole_year = period.date_from == date(period.date_from.year, 1, 1) and period.date_to == date(
        period.date_from.year, 12, 31
    )
    files = [
        (
            MONTHLY_LABEL,
            monthly_csv(report).encode("utf-8"),
            file_name(report, "monthly", "csv"),
            "text/csv",
        ),
        (
            CATEGORIES_LABEL,
            category_csv(report).encode("utf-8"),
            file_name(report, "expense-categories", "csv"),
            "text/csv",
        ),
        (
            MANIFEST_LABEL,
            manifest_json(report).encode("utf-8"),
            file_name(report, "documents-manifest", "json"),
            "application/json",
        ),
    ]
    if whole_year:
        files.insert(
            1,
            (
                ANNUAL_LABEL,
                annual_csv(report).encode("utf-8"),
                f"cash-flow-annual-{period.date_from.year}.csv",
                "text/csv",
            ),
        )
    else:
        st.caption(t("Choose a calendar year for the annual report and the year-over-year comparison."))
    columns = st.columns(2)
    for index, (label, data, name, mime) in enumerate(files):
        columns[index % 2].download_button(
            t(label), data, file_name=name, mime=mime, key=_key(f"file_{index}"), icon=":material/download:"
        )
    with_pdf = st.checkbox(t("Also make the PDF report with charts"), key=_key("pdf"))
    first, second = st.columns(2)
    if with_pdf:
        first.download_button(
            t("PDF report with charts"),
            report_pdf(report),
            file_name=file_name(report, "report", "pdf"),
            mime="application/pdf",
            key=_key("pdf_file"),
            icon=":material/picture_as_pdf:",
        )
    second.download_button(
        t("All reports (ZIP)"),
        report_bundle(period, with_pdf=with_pdf),
        file_name=file_name(report, "reports", "zip"),
        mime="application/zip",
        key=_key("zip"),
        icon=":material/folder_zip:",
    )
    st.caption(
        t(
            "The year-over-year comparison is in the tab Year over year and, for a calendar year, in the ZIP file. "
            "A month without records has empty cells, not 0."
        )
    )
