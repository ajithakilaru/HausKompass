"""The Form assistant page: a form on the left, a chat about it on the right.

The fields of an uploaded form are listed and prefilled from the key data
of the saved documents. The AI model only reads the masked form text and
names the fields; the values are filled in on this device.
"""

import hashlib
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path

import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAIError

from document_assistant import database
from document_assistant.ai_errors import show_ai_error
from document_assistant.app_log import log_error
from document_assistant.chat_records import CurrentDocument
from document_assistant.document_chat_ui import render_form_chat
from document_assistant.document_embeddings import build_document_index
from document_assistant.document_extraction import load_extraction
from document_assistant.document_store import list_saved_extractions
from document_assistant.form_filling import (
    FormField,
    FormFields,
    KnownValue,
    PdfField,
    fill_in_sheet,
    fill_pdf_form,
    known_values,
    pdf_form_fields,
    read_form_fields,
)
from document_assistant.i18n import current_language, t
from document_assistant.image_reader import (
    IMAGE_FILE_TYPES,
    ImageDocumentError,
    prepare_document_image,
    read_image_text,
)
from document_assistant.key_data_ui import PersonKeyData, group_by_person
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pdf_unlock_ui import unlocked_pdf
from document_assistant.pii_masking import PiiMasker
from document_assistant.prompt_injection import neutralize_injection
from document_assistant.usage_limit import use_ai_requests

# Width of the form and of the chat to its right.
FORM_COLUMNS = [3, 2]


def _read_form_text(form_bytes: bytes, is_image: bool) -> str:
    if not is_image:
        return extract_pdf_text(form_bytes)
    with st.spinner(t("Reading text from the photo...")):
        text = read_image_text(prepare_document_image(form_bytes).jpeg_bytes)
    if not text:
        raise ImageDocumentError(
            t(
                "No readable text was found in this photo. Retake it with the "
                "whole page in frame, in focus, and well lit."
            )
        )
    return f"[Page 1]\n{text}"


def _masked(text: str, pii_masker: PiiMasker) -> str:
    return neutralize_injection(pii_masker.mask(text))[0]


def _people() -> list[PersonKeyData]:
    """The people named in the saved documents."""
    try:
        saved = list_saved_extractions()
    except database.Error as error:
        st.error(t("Could not load saved documents: {error}", error=error))
        return []
    return [
        person
        for person in group_by_person(
            [(filename, load_extraction(details)) for _, filename, details in saved]
        )
        if person.name
    ]


def _values_of(person: PersonKeyData | None) -> dict[str, list[KnownValue]]:
    if person is None:
        return known_values(None, [], [], [], [], date.today())
    return known_values(
        person.name,
        person.addresses,
        person.tax_ids,
        person.personal_id_numbers,
        [
            (extraction.reference_number, filename)
            for filename, extraction in person.documents
            if extraction.reference_number
        ],
        date.today(),
    )


def _field_label(label: str, translation: str) -> str:
    same = translation.strip().casefold() == label.strip().casefold()
    return label if same or not translation.strip() else f"{label} · {translation}"


def _render_field(
    field: FormField,
    label: str,
    pdf_field: PdfField | None,
    known: list[KnownValue],
    key: str,
) -> str | bool:
    """Render the input of one field and return what was entered."""
    if pdf_field is not None and pdf_field.kind == "checkbox":
        return st.checkbox(label, key=key, help=field.explanation or None)
    if len(known) > 1:
        # Several saved values fit: choose one, or type another.
        value = st.selectbox(
            label,
            [item.value for item in known],
            key=key,
            help=field.explanation or None,
            accept_new_options=True,
        )
    else:
        value = st.text_input(
            label,
            value=known[0].value if known else "",
            key=key,
            help=field.explanation or None,
        )
    value = (value or "").strip()
    source = next(
        (item.source for item in known if item.value == value and item.source),
        None,
    )
    if source:
        st.caption(t("From your saved document {filename}", filename=source))
    return value


def _render_fields(
    form: FormFields,
    values: dict[str, list[KnownValue]],
    key_prefix: str,
    pdf_fields: Sequence[PdfField] = (),
) -> list[tuple[str | None, str, str | bool]]:
    """Render one input per field; return (field_id, label, value) of each.

    The fields of a fillable PDF are shown page by page.
    """
    by_id = {pdf_field.field_id: pdf_field for pdf_field in pdf_fields}
    pages = sorted({pdf_field.page for pdf_field in pdf_fields})
    containers = {
        page: st.expander(t("Page {page}", page=page), expanded=page == pages[0])
        for page in pages
        if len(pages) > 1
    }
    seen: Counter = Counter()
    filled = []
    for number, field in enumerate(form.fields):
        pdf_field = by_id.get(field.field_id)
        label = _field_label(field.label, field.translation)
        # The rows of a table have the same labels; number them.
        row = (pdf_field.page if pdf_field else 0, label)
        seen[row] += 1
        if seen[row] > 1:
            label = f"{label} ({seen[row]})"
        container = containers.get(pdf_field.page) if pdf_field else None
        with container or st.container():
            value = _render_field(
                field,
                label,
                pdf_field,
                values.get(field.category, []),
                f"{key_prefix}_{number}",
            )
        filled.append((field.field_id, label, value))
    return filled


def _render_form(
    form: FormFields,
    form_bytes: bytes,
    filename: str,
    form_id: str,
    pdf_fields: Sequence[PdfField] = (),
) -> None:
    st.subheader(form.form_title, anchor=False)
    if not form.fields:
        st.info(t("No fields to fill in were found on this form."))
        return
    people = _people()
    person = None
    if people:
        person = st.selectbox(
            t("Fill in with the data of"),
            people,
            format_func=lambda person: person.name,
            key="form_person",
        )
    else:
        st.info(
            t(
                "No saved document names a person yet, so nothing can be "
                "prefilled. Save documents on the Documents page first."
            )
        )
    values = _values_of(person)
    # The person is part of the keys, so another person prefills afresh.
    key_prefix = f"form_{form_id[:12]}_{person.name if person else ''}"
    with st.container(border=True):
        filled = _render_fields(form, values, key_prefix, pdf_fields)
    prefilled = sum(
        1
        for field, (_, _, value) in zip(form.fields, filled)
        if isinstance(value, str)
        and value
        and value in [item.value for item in values.get(field.category, [])]
    )
    st.caption(
        t(
            "{prefilled} of {total} fields are prefilled from your saved "
            "documents. Check every value before you use the form. The AI "
            "model only named the fields; it did not see these values.",
            prefilled=prefilled,
            total=len(filled),
        )
    )
    stem = Path(filename).stem
    sheet_column, pdf_column = st.columns(2)
    sheet_column.download_button(
        t("Download the values as text"),
        data=fill_in_sheet(
            form.form_title,
            # A ticked checkbox is written as x.
            [
                (label, ("x" if value else "") if isinstance(value, bool) else value)
                for _, label, value in filled
            ],
        ),
        file_name=f"{stem}-values.txt",
        mime="text/plain",
        icon=":material/download:",
        width="stretch",
    )
    if pdf_fields:
        try:
            filled_pdf = fill_pdf_form(
                form_bytes,
                pdf_fields,
                {field_id: value for field_id, _, value in filled if field_id},
            )
        except PdfDocumentError as error:
            pdf_column.error(str(error))
        else:
            pdf_column.download_button(
                t("Download the filled-in PDF"),
                data=filled_pdf,
                file_name=f"{stem}-filled.pdf",
                mime="application/pdf",
                type="primary",
                icon=":material/picture_as_pdf:",
                width="stretch",
            )
    else:
        pdf_column.caption(
            t(
                "This form has no fillable PDF fields, so copy the values "
                "onto the form by hand."
            )
        )


def render_form_page(
    model: ChatOpenAI | None,
    embeddings: OpenAIEmbeddings | None,
    embedding_model: str,
) -> None:
    st.set_page_config(layout="wide")
    st.title(t("Form assistant"), anchor=False)
    st.caption(
        t(
            "Upload a form to see which fields it has and what each one asks "
            "for. Fields such as name, address, and tax ID are prefilled from "
            "your saved documents, and you can ask questions about the form "
            "in the chat."
        )
    )
    if model is None or embeddings is None:
        st.info(t("Add your OpenRouter API key to the `.env` file to start."))
        return
    uploaded_file = st.file_uploader(
        t("Choose a form (PDF or photo)"),
        type=["pdf", *IMAGE_FILE_TYPES],
        max_upload_size=20,
        key="form_upload",
    )
    if uploaded_file is None:
        st.info(t("Upload a form to start. It is not saved to your library."))
        return

    form_bytes = uploaded_file.getvalue()
    form_id = hashlib.sha256(form_bytes).hexdigest()
    is_image = Path(uploaded_file.name).suffix.lower().lstrip(".") in IMAGE_FILE_TYPES
    if not is_image:
        form_bytes = unlocked_pdf(form_bytes, form_id)
    language = current_language()

    if st.session_state.get("form_id") != form_id:
        if not use_ai_requests("form"):
            return
        try:
            form_text = _read_form_text(form_bytes, is_image)
        except (PdfDocumentError, ImageDocumentError) as error:
            st.error(str(error))
            return
        # The model and the embeddings receive only the masked form text.
        pii_masker = PiiMasker()
        masked_text, _ = neutralize_injection(pii_masker.mask(form_text))
        with st.spinner(t("Indexing the document for questions...")):
            try:
                form_index = build_document_index(embeddings, masked_text)
            except OpenAIError as error:
                log_error("form embeddings", error)
                show_ai_error(error)
                return
        st.session_state.form_id = form_id
        st.session_state.form_text = masked_text
        st.session_state.form_index = form_index
        st.session_state.form_masker = pii_masker
        st.session_state.form_pdf_fields = (
            [] if is_image else pdf_form_fields(form_bytes)
        )
        st.session_state.form_fields = None
        st.session_state.form_messages = []
        st.session_state.form_conversation_id = uuid.uuid4().hex

    pii_masker: PiiMasker = st.session_state.form_masker
    pdf_fields: list[PdfField] = st.session_state.form_pdf_fields
    # Labels and explanations are written in the chosen language.
    if st.session_state.get("form_fields_language") != language:
        st.session_state.form_fields = None
    if st.session_state.form_fields is None:
        with st.spinner(t("Reading the fields of the form...")):
            try:
                form = read_form_fields(
                    model,
                    st.session_state.form_text,
                    # What the PDF says about its fields is form text too:
                    # masked and cleaned before the model reads it.
                    [
                        replace(
                            pdf_field,
                            label=_masked(pdf_field.label, pii_masker),
                            parts=tuple(
                                (_masked(name, pii_masker), length)
                                for name, length in pdf_field.parts
                            ),
                        )
                        for pdf_field in pdf_fields
                    ],
                    language,
                )
            except (OpenAIError, ValueError) as error:
                log_error("form fields", error)
                st.error(t("Could not read the fields of this form: {error}", error=error))
                return
        # A partly filled form can contain placeholders; show the real text.
        st.session_state.form_fields = FormFields.model_validate_json(
            pii_masker.unmask(form.model_dump_json())
        )
        st.session_state.form_fields_language = language

    form_column, chat_column = st.columns(FORM_COLUMNS, gap="large")
    with form_column:
        _render_form(
            st.session_state.form_fields,
            form_bytes,
            uploaded_file.name,
            form_id,
            pdf_fields,
        )
    with chat_column:
        st.subheader(t("Ask about this form"), anchor=False)
        render_form_chat(
            model,
            embeddings,
            embedding_model,
            st.session_state.form_index,
            pii_masker,
            CurrentDocument(form_id, uploaded_file.name, None),
            st.session_state.form_messages,
        )
