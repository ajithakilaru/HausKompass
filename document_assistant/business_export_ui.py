"""The export on the business dashboard: invoice data as CSV, documents as ZIP with a manifest.

The files are built when the person asks for them and are downloaded to
their own device. The app sends them to nobody; handing them to a tax
adviser is the person's own step, and the ZIP needs their confirmation
first, because it holds the documents themselves.
"""

from datetime import date

import streamlit as st

from document_assistant import database
from document_assistant.business_documents import CATEGORY_LABELS
from document_assistant.business_export import DEFAULT_CATEGORIES, build_export, invoices_csv, selected
from document_assistant.i18n import t


def _period_name(start: date | None, end: date | None) -> str:
    if start is None and end is None:
        return "all"
    return f"{start.isoformat() if start else 'start'}_{end.isoformat() if end else 'today'}"


def render_export(start: date | None, end: date | None, dashboard_categories: list[str]) -> None:
    st.subheader(t("Export for your tax adviser"), anchor=False)
    st.caption(
        t(
            "For the period chosen above. The export holds documents and the values the app read "
            "from them, with the page and line of each value. It is not bookkeeping and not a tax "
            "return. Nothing is sent: you download the files and pass them on yourself."
        )
    )
    categories = st.multiselect(
        t("Documents to include"),
        list(CATEGORY_LABELS),
        default=dashboard_categories or list(DEFAULT_CATEGORIES),
        format_func=lambda key: t(CATEGORY_LABELS[key]),
        key="export_categories",
    )
    try:
        documents, invoices = selected(start, end, categories)
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    st.caption(
        t(
            "{documents} document(s) and {invoices} invoice row(s) are in this selection.",
            documents=len(documents),
            invoices=len(invoices),
        )
    )
    name = f"hauskompass-business-{_period_name(start, end)}"
    confirmed = st.checkbox(
        t("I want to download these documents to pass them on outside the app."), key="export_confirmed"
    )
    table, archive = st.columns(2)
    table.download_button(
        t("Download invoice data (CSV)"),
        data=invoices_csv(invoices).encode("utf-8-sig") if invoices else b"",
        file_name=f"{name}-invoices.csv",
        mime="text/csv",
        disabled=not invoices,
        icon=":material/table_view:",
        key="export_csv",
    )
    ready = confirmed and bool(documents)
    try:
        data = build_export(start, end, categories) if ready else b""
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    archive.download_button(
        t("Download documents (ZIP with manifest)"),
        data=data,
        file_name=f"{name}.zip",
        mime="application/zip",
        disabled=not ready,
        type="primary",
        icon=":material/folder_zip:",
        key="export_zip",
    )
