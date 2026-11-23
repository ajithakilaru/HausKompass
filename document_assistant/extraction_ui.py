from datetime import date
from typing import Any

import streamlit as st

from document_assistant.document_extraction import (
    DOCUMENT_TYPES,
    PERSON_FIELDS,
    Amount,
    Balance,
    DocumentExtraction,
)
from document_assistant.i18n import t

# The fields of each document type shown as key data, after the person the
# document is about: what it is, its number, and the amounts.
KEY_FIELDS: dict[str, list[str]] = {
    "insurance": ["insurance_type", "reference_number", "premium"],
    "utility": ["service", "reference_number", "balance", "new_recurring_price"],
    "tax": ["tax_type", "tax_year", "reference_number", "balance"],
    "rental": ["reference_number", "balance", "new_advance_payment"],
    "other": ["reference_number", "amount_to_pay"],
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _display_date(iso_date: str) -> str:
    try:
        return date.fromisoformat(iso_date).strftime("%d.%m.%Y")
    except ValueError:
        return iso_date


def display_value(value: Any) -> str:
    if value is None or value == []:
        return t("Not stated")
    if isinstance(value, Amount):
        period = f" ({value.billing_period})" if value.billing_period else ""
        return f"{value.amount}{period} · " + t("page {page}", page=value.page)
    if isinstance(value, Balance):
        return f"{value.amount} {value.direction} · " + t("page {page}", page=value.page)
    if isinstance(value, list):
        return "; ".join(value)
    return str(value)


def _key_field_names(extraction: DocumentExtraction) -> list[str]:
    return [*PERSON_FIELDS, *KEY_FIELDS[extraction.document_type]]


def _field_label(extraction: DocumentExtraction, name: str) -> str:
    if name == "reference_number" and extraction.document_type == "insurance":
        return t("Insurance number")
    return t(extraction.field_title(name))


def key_data(extraction: DocumentExtraction) -> list[tuple[str, str | None]]:
    """The most important values as (label, value); None when not stated."""
    return [
        (
            _field_label(extraction, name),
            display_value(value)
            if (value := getattr(extraction, name, None))
            else None,
        )
        for name in _key_field_names(extraction)
    ]


def render_key_data(extraction: DocumentExtraction) -> None:
    """Show who the document is about, its numbers, and its amounts."""
    rows = key_data(extraction)
    stated = [(label, value) for label, value in rows if value is not None]
    with st.container(border=True):
        if not stated:
            st.caption(t("No key data was found in this document."))
        # Two values side by side; each pair is a row so the labels line up.
        for start in range(0, len(stated), 2):
            for column, (label, value) in zip(
                st.columns(2), stated[start : start + 2]
            ):
                column.caption(label)
                column.markdown(f"**{_cell(value).strip()}**")
        missing = [label for label, value in rows if value is None]
        if stated and missing:
            st.caption(
                t("Not stated in this document: {fields}", fields=", ".join(missing))
            )


def render_document_details(
    extraction: DocumentExtraction, include_key_data: bool = True
) -> None:
    """Render the extraction in the current Streamlit container.

    include_key_data is False where render_key_data() already shows the
    key data next to this table.
    """
    # The rows depend on the document type's schema.
    names = [*PERSON_FIELDS, "reference_number", *extraction.type_specific_fields]
    if not include_key_data:
        shown = set(_key_field_names(extraction))
        names = [name for name in names if name not in shown]
    rows = [
        (t("Document type"), t(DOCUMENT_TYPES[extraction.document_type].label)),
        *(
            (
                _field_label(extraction, name),
                display_value(getattr(extraction, name, None)),
            )
            for name in names
        ),
        (t("Required action"), extraction.required_action),
    ]
    st.markdown(
        f"| {t('Field')} | {t('Value')} |\n|---|---|\n"
        + "\n".join(f"| {_cell(label)} | {_cell(value)} |" for label, value in rows)
    )

    st.markdown(f"**{t('Due dates')}**")
    if extraction.due_dates:
        st.markdown(
            f"| {t('Date')} | {t('What is due')} | {t('Page')} |\n|---|---|---|\n"
            + "\n".join(
                f"| {_display_date(due.date)} | {_cell(due.description)} | {due.page} |"
                for due in sorted(extraction.due_dates, key=lambda due: due.date)
            )
        )
    else:
        st.caption(t("No due dates stated."))

    st.markdown(f"**{t('Summary')}**\n\n{extraction.summary}")

    if extraction.source_evidence:
        st.markdown(f"**{t('Source evidence')}**")
        for evidence in extraction.source_evidence:
            st.markdown(
                f"> {evidence.quote}\n\n— "
                + t(
                    "page {page}, supports *{field}*",
                    page=evidence.page,
                    field=t(extraction.field_title(evidence.supports)),
                )
            )
