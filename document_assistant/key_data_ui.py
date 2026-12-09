"""The Key data page: the key data of every saved document, by person.

The values come from the details saved with each document. They are read
from the encrypted database of the signed-in account and shown on this
device only; nothing on this page is sent to the AI model, except when a
document is read again, which sends its masked text like an upload does.
"""

import re
from dataclasses import dataclass, field

import pandas as pd
import streamlit as st
from langchain_openai import ChatOpenAI

from document_assistant import database
from document_assistant.ai_errors import READ_ERRORS
from document_assistant.app_log import log_error
from document_assistant.document_extraction import (
    DOCUMENT_TYPES,
    Amount,
    Balance,
    DocumentExtraction,
    extract_document_details,
    load_extraction,
    saved_before_key_data,
    unmask_extraction,
    verify_extraction,
)
from document_assistant.document_store import (
    StoredDocument,
    get_document,
    list_documents,
    list_saved_extractions,
    update_document_extraction,
)
from document_assistant.extraction_ui import KEY_FIELDS, display_value
from document_assistant.i18n import current_language, t
from document_assistant.observability import traced
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection
from document_assistant.usage_limit import use_ai_requests

# Forms of address and titles that do not make two names different people.
_TITLES = re.compile(
    r"\b(?:herrn?|frau|familie|hr|fr|mr|mrs|ms|dr|prof)\b\.?", re.IGNORECASE
)


def _same_value_key(text: str) -> str:
    """Spellings of one value that differ only in spacing or case."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def person_key(name: str) -> str:
    """Identify a person: 'Frau Laura Beispiel' and 'Beispiel, Laura' match."""
    words = re.findall(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", _TITLES.sub(" ", name))
    return " ".join(sorted(word.casefold() for word in words))


def _display_name(name: str) -> str:
    return re.sub(r"\s+", " ", _TITLES.sub(" ", name)).strip(" ,") or name.strip()


@dataclass
class PersonKeyData:
    """Everything the saved documents state about one person."""

    # None for documents that name nobody.
    name: str | None
    addresses: list[str] = field(default_factory=list)
    tax_ids: list[str] = field(default_factory=list)
    personal_id_numbers: list[str] = field(default_factory=list)
    # (filename, saved details) of each document about this person.
    documents: list[tuple[str, DocumentExtraction]] = field(default_factory=list)


def _add_once(values: list[str], value: str | None) -> None:
    if value and _same_value_key(value) not in map(_same_value_key, values):
        values.append(value.strip())


def group_by_person(
    documents: list[tuple[str, DocumentExtraction]],
) -> list[PersonKeyData]:
    """Group documents by the person they are about, sorted by name.

    Documents that state no name come last, in one group.
    """
    people: dict[str, PersonKeyData] = {}
    for filename, extraction in sorted(documents, key=lambda item: item[0].casefold()):
        name = getattr(extraction, "recipient_name", None)
        key = person_key(name) if name else ""
        person = people.setdefault(
            key, PersonKeyData(_display_name(name) if name and key else None)
        )
        _add_once(person.addresses, getattr(extraction, "recipient_address", None))
        _add_once(person.tax_ids, getattr(extraction, "tax_id", None))
        _add_once(
            person.personal_id_numbers, getattr(extraction, "personal_id_number", None)
        )
        person.documents.append((filename, extraction))
    return sorted(
        people.values(),
        key=lambda person: (person.name is None, (person.name or "").casefold()),
    )


def document_row(filename: str, extraction: DocumentExtraction) -> dict[str, str]:
    """One table row: what the document is, its number, and its amounts."""
    details, amounts = [], []
    for name in KEY_FIELDS[extraction.document_type]:
        value = getattr(extraction, name, None)
        if not value or name == "reference_number":
            continue
        if isinstance(value, (Amount, Balance)):
            amounts.append(
                f"{t(extraction.field_title(name))}: {display_value(value)}"
            )
        else:
            details.append(str(value))
    return {
        t("Document"): filename,
        t("Document type"): t(DOCUMENT_TYPES[extraction.document_type].label),
        t("Details"): ", ".join(details),
        t("Insurance or reference number"): extraction.reference_number or "",
        t("Amounts"): "; ".join(amounts),
    }


@traced("read-key-data", tags=["key-data"])
def read_saved_details_again(
    document: StoredDocument, model: ChatOpenAI, language: str
) -> None:
    """Extract the details of a saved document again and save them.

    As for an upload, the model receives only masked text. Raises
    PdfDocumentError, OpenAIError, ValueError, or database.Error.
    """
    pii_masker = PiiMasker()
    masked_text, _ = neutralize_injection(
        pii_masker.mask(extract_pdf_text(document.pdf_bytes))
    )
    extraction, _ = verify_extraction(
        extract_document_details(model, masked_text, language), masked_text
    )
    update_document_extraction(
        document.document_id,
        unmask_extraction(extraction, pii_masker).model_dump_json(),
    )


def _render_older_documents(
    older_document_ids: list[str], model: ChatOpenAI | None
) -> None:
    """Offer to read documents again that were saved without key data."""
    if not older_document_ids:
        return
    st.info(
        t(
            "{count} saved document(s) were saved before names, addresses, "
            "and ID numbers were read from documents.",
            count=len(older_document_ids),
        )
    )
    if model is None:
        st.caption(t("Add your OpenRouter API key to the `.env` file to start."))
        return
    if not st.button(
        t("Read these documents again"),
        key="key_data_read_again",
        icon=":material/refresh:",
        help=t(
            "Sends the masked text of each of these documents to the AI model "
            "once, as an upload does."
        ),
    ):
        return
    if not use_ai_requests("key data", len(older_document_ids)):
        return
    failures = []
    progress = st.progress(0.0)
    for number, document_id in enumerate(older_document_ids, start=1):
        try:
            if (document := get_document(document_id)) is not None:
                read_saved_details_again(document, model, current_language())
        except READ_ERRORS + (PdfDocumentError, database.Error) as error:
            log_error("saved document details", error)
            failures.append(
                t(
                    "Could not read {filename} again: {error}",
                    filename=document.filename if document else document_id,
                    error=error,
                )
            )
        progress.progress(number / len(older_document_ids))
    if failures:
        # Kept for the next run, which shows the documents that did work.
        st.session_state["key_data_failures"] = failures
    st.rerun()


def _render_person(person: PersonKeyData) -> None:
    with st.container(border=True):
        st.subheader(person.name or t("Name not stated"), anchor=False)
        personal_data = [
            (t("Address"), person.addresses),
            (t("Tax ID"), person.tax_ids),
            (t("Personal identification number"), person.personal_id_numbers),
        ]
        stated = [(label, values) for label, values in personal_data if values]
        if stated:
            for column, (label, values) in zip(st.columns(len(stated)), stated):
                column.caption(label)
                for value in values:
                    column.markdown(f"**{value}**")
        st.dataframe(
            pd.DataFrame(
                [document_row(filename, extraction) for filename, extraction in person.documents]
            ),
            hide_index=True,
            width="stretch",
        )


def render_key_data_page(model: ChatOpenAI | None) -> None:
    st.set_page_config(layout="wide")
    st.title(t("Key data"), anchor=False)
    st.caption(
        t(
            "The key data of all your saved documents, sorted by the person "
            "each document is about. These values are shown only on this "
            "device; the AI model sees them only as placeholders."
        )
    )
    try:
        saved_ids = [document.document_id for document in list_documents()]
        saved = list_saved_extractions()
    except database.Error as error:
        st.error(t("Could not load saved documents: {error}", error=error))
        return
    if not saved_ids:
        st.info(
            t(
                "No saved documents yet. Save a document on the Documents "
                "page to see its key data here."
            )
        )
        return

    for failure in st.session_state.pop("key_data_failures", []):
        st.warning(failure)
    with_details = {document_id for document_id, _, _ in saved}
    older = [
        document_id
        for document_id, _, extraction_json in saved
        if saved_before_key_data(extraction_json)
    ] + [document_id for document_id in saved_ids if document_id not in with_details]
    _render_older_documents(older, model)

    for person in group_by_person(
        [
            (filename, load_extraction(extraction_json))
            for _, filename, extraction_json in saved
        ]
    ):
        _render_person(person)
