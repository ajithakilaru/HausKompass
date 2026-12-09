"""The inbox of a business workspace: add documents, filter, search, and check them.

The documents are listed by category, under a heading
"Category: ..." each. Every document shows what it was classified as and how sure that is, the
values read from it with a link to the place in the document, and lets a
person correct category and direction. Nothing on this page asks the AI
model anything; only the search by meaning sends the (masked) question
and text to be embedded, as the library search always did.
"""

from datetime import date
from functools import partial
from pathlib import Path

import streamlit as st
from langchain_openai import OpenAIEmbeddings
from openai import APIError

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.business_documents import (
    CATEGORY_LABELS,
    DIRECTION_LABELS,
    NEEDS_REVIEW,
    OUTGOING,
    REVIEW_LABELS,
    BusinessDocument,
    SourcedValue,
    delete_business_document,
    invoice_xml,
    list_business_documents,
    original_file,
    review_business_document,
)
from document_assistant.business_intake import (
    FILE_TYPES,
    XML,
    IntakeError,
    add_to_inbox,
)
from document_assistant.business_profile import load_profile
from document_assistant.document_search import embed_saved_documents, search_saved_documents
from document_assistant.document_store import DATABASE_PATH, get_document, resolve_database_path
from document_assistant.i18n import t
from document_assistant.image_reader import ImageDocumentError
from document_assistant.pdf_reader import PdfDocumentError
from document_assistant.source_preview import render_document_preview, source_link
from document_assistant.usage_limit import use_ai_requests

ALL = "all"
NOTICES_KEY = "inbox_notices"
# Session state: counts uploads, so the upload box is empty after each one.
UPLOADS_KEY = "inbox_uploads"
SEARCH_KEY = "inbox_search"
_SEARCH_CACHE_KEY = "inbox_search_cache"


def _add(files: list, embeddings: OpenAIEmbeddings | None, embedding_model: str) -> None:
    """Take the chosen files into the inbox and say what happened to each."""
    notices: list[tuple[str, str]] = []
    try:
        profile = load_profile()
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    for file in files:
        # Embedding the text is a request to the AI service.
        index_with = embeddings if embeddings is not None and use_ai_requests("document") else None
        try:
            with st.spinner(t("Reading {document}...", document=file.name)):
                result = add_to_inbox(file.name, file.getvalue(), profile, index_with, embedding_model)
        except (IntakeError, PdfDocumentError, ImageDocumentError) as error:
            notices.append(("error", t("Could not add {document}: {error}", document=file.name, error=error)))
            continue
        except (APIError, database.Error) as error:
            log_error("business inbox", error)
            notices.append(("error", t("Could not add {document}: {error}", document=file.name, error=error)))
            continue
        if result.duplicate:
            notices.append(
                (
                    "info",
                    t(
                        "Already in the inbox, not added again: {document} (the same file as {saved}).",
                        document=file.name,
                        saved=result.document.filename,
                    ),
                )
            )
        else:
            notices.append(
                (
                    "success",
                    t(
                        "Added {document}: {category}.",
                        document=file.name,
                        category=t(CATEGORY_LABELS[result.document.category]),
                    ),
                )
            )
    st.session_state[NOTICES_KEY] = notices
    st.session_state[UPLOADS_KEY] = st.session_state.get(UPLOADS_KEY, 0) + 1
    st.session_state.pop(_SEARCH_CACHE_KEY, None)
    st.rerun()


def _render_upload(embeddings: OpenAIEmbeddings | None, embedding_model: str) -> None:
    files = st.file_uploader(
        t("Add business documents (PDF, JPG, PNG, EML, XML)"),
        type=FILE_TYPES,
        accept_multiple_files=True,
        key=f"inbox_files_{st.session_state.get(UPLOADS_KEY, 0)}",
    )
    if files and st.button(t("Add to inbox"), type="primary", icon=":material/inbox:"):
        _add(files, embeddings, embedding_model)
    for kind, text in st.session_state.pop(NOTICES_KEY, []):
        getattr(st, kind)(text)


def _texts(document: BusinessDocument) -> str:
    """Everything of a document the search box looks at, in lower case."""
    metadata = document.metadata
    values = [metadata.sender, metadata.recipient, *metadata.references, *metadata.dates, *metadata.amounts]
    parts = [document.filename, CATEGORY_LABELS[document.category], t(CATEGORY_LABELS[document.category])]
    parts += [value.value for value in values if value]
    return " ".join(parts).casefold()


def _found_by_meaning(
    query: str,
    documents: list[BusinessDocument],
    embeddings: OpenAIEmbeddings | None,
    embedding_model: str,
) -> set[str]:
    """The documents whose text is close in meaning to the query."""
    if embeddings is None:
        return set()
    key = (query, embedding_model, len(documents))
    cached = st.session_state.get(_SEARCH_CACHE_KEY)
    if cached and cached[0] == key:
        return cached[1]
    # Embedding the query is a request to the AI service: once per query.
    if not use_ai_requests("document"):
        return set()
    try:
        with st.spinner(t("Searching saved documents...")):
            embed_saved_documents(embeddings, embedding_model)
            hits = search_saved_documents(embeddings, embedding_model, query)
    except (APIError, database.Error) as error:
        st.error(t("Search failed: {error}", error=error))
        return set()
    found = {hit.document_id for hit in hits}
    st.session_state[_SEARCH_CACHE_KEY] = (key, found)
    return found


def _filtered(
    documents: list[BusinessDocument],
    embeddings: OpenAIEmbeddings | None,
    embedding_model: str,
) -> list[BusinessDocument]:
    first, second, third = st.columns(3)
    category = first.selectbox(
        t("Category"),
        [ALL, *sorted({document.category for document in documents}, key=list(CATEGORY_LABELS).index)],
        format_func=lambda value: t("All categories") if value == ALL else t(CATEGORY_LABELS[value]),
        key="inbox_category",
    )
    direction = second.selectbox(
        t("Direction"),
        [ALL, *DIRECTION_LABELS],
        format_func=lambda value: t("All directions") if value == ALL else t(DIRECTION_LABELS[value]),
        key="inbox_direction",
    )
    status = third.selectbox(
        t("Review status"),
        [ALL, *REVIEW_LABELS],
        format_func=lambda value: t("Every status") if value == ALL else t(REVIEW_LABELS[value]),
        key="inbox_status",
    )
    query = st.text_input(
        t("Search the inbox"),
        placeholder=t("A name, a number, an amount, or what the document is about"),
        key=SEARCH_KEY,
        max_chars=200,
    ).strip()
    shown = [
        document
        for document in documents
        if category in (ALL, document.category)
        and direction in (ALL, document.direction)
        and status in (ALL, document.review_status)
    ]
    if not query:
        return shown
    by_meaning = _found_by_meaning(query, documents, embeddings, embedding_model)
    if embeddings is None:
        st.caption(
            t(
                "Without the AI service the search looks at names, references, "
                "dates, and amounts only, not at the text of the documents."
            )
        )
    return [
        document
        for document in shown
        if query.casefold() in _texts(document) or document.document_id in by_meaning
    ]


def _show_source(document_id: str, value: SourcedValue, key: str) -> None:
    render_document_preview(document_id, value.page, value.quote, key=key, highlights=[value.quote])


def _render_values(document: BusinessDocument, title: str, values: list[SourcedValue | None], group: str) -> None:
    st.markdown(f"**{title}**")
    found = [value for value in values if value]
    if not found:
        st.caption(t("Not found in the document."))
        return
    for number, value in enumerate(found):
        text, source = st.columns([3, 2])
        text.markdown(f"{t(value.label)}: {value.value}")
        if value.page:
            key = f"inbox_source_{document.document_id}_{group}_{number}"
            with source:
                source_link(
                    t("Source: page {page}", page=value.page),
                    key,
                    partial(_show_source, document.document_id, value, f"{key}_preview"),
                )


def _uploaded_file(document_id: str, media_type: str, database_path: Path) -> bytes:
    """The file exactly as it was uploaded."""
    kept = original_file(document_id, database_path)
    if kept is None and media_type == XML:
        kept = invoice_xml(document_id, database_path)
    if kept is None:
        saved = get_document(document_id, database_path)
        kept = saved.pdf_bytes if saved else b""
    return kept


def _invoice_xml(document_id: str, database_path: Path) -> bytes:
    return invoice_xml(document_id, database_path) or b""


def _review(document_id: str) -> None:
    try:
        review_business_document(
            document_id,
            st.session_state[f"inbox_set_category_{document_id}"],
            st.session_state[f"inbox_set_direction_{document_id}"],
        )
    except (database.Error, ValueError) as error:
        log_error("review business document", error)
        st.session_state[NOTICES_KEY] = [("error", str(error))]


def _delete(document_id: str) -> None:
    if not st.session_state.get(f"inbox_confirm_delete_{document_id}"):
        return
    try:
        delete_business_document(document_id)
    except database.Error as error:
        log_error("delete business document", error)
        st.session_state[NOTICES_KEY] = [("error", str(error))]
    st.session_state.pop(_SEARCH_CACHE_KEY, None)


def _by_category(documents: list[BusinessDocument]) -> list[tuple[str, list[BusinessDocument]]]:
    """The documents grouped by category, in the order of the categories."""
    order = list(CATEGORY_LABELS)
    categories = sorted({document.category for document in documents}, key=order.index)
    return [
        (category, [document for document in documents if document.category == category]) for category in categories
    ]


# Long names are cut, so a title fits on one line.
MOST_PARTNER_CHARACTERS = 40


def _entry_title(document: BusinessDocument) -> str:
    """File name, direction, the business partner, and the first date the document states.

    The category is the heading of the group the document stands in. The
    partner is who sent an incoming document and who an outgoing one is for.
    """
    metadata = document.metadata
    mark = ":material/flag: " if document.review_status == NEEDS_REVIEW else ""
    partner = metadata.recipient if document.direction == OUTGOING else metadata.sender
    # The name only: an address read with it follows a comma.
    name = partner.value.split(",")[0].strip() if partner else ""
    if len(name) > MOST_PARTNER_CHARACTERS:
        name = name[: MOST_PARTNER_CHARACTERS - 1].rstrip() + "…"
    day = ""
    if metadata.dates:
        try:
            day = f"{date.fromisoformat(metadata.dates[0].value):%d.%m.%Y}"
        except ValueError:
            day = metadata.dates[0].value
    parts = (document.filename, t(DIRECTION_LABELS[document.direction]), name, day)
    return mark + " · ".join(part for part in parts if part)


def _render_document(document: BusinessDocument, database_path: Path) -> None:
    metadata = document.metadata
    with st.expander(_entry_title(document)):
        st.markdown(
            f"**{t(REVIEW_LABELS[document.review_status])}** · "
            + t("Confidence: {percent} %", percent=round(document.confidence * 100))
            + (f" · {metadata.invoice_format}" if metadata.invoice_format else "")
        )
        if metadata.reasons:
            # The reasons are the classifier's own notes and are in English.
            st.caption(" ".join(metadata.reasons))
        _render_values(document, t("Sender and recipient"), [metadata.sender, metadata.recipient], "party")
        _render_values(document, t("References"), list(metadata.references), "reference")
        _render_values(document, t("Dates"), list(metadata.dates), "date")
        _render_values(document, t("Amounts"), list(metadata.amounts), "amount")

        category, direction, confirm = st.columns([3, 2, 1], vertical_alignment="bottom")
        category.selectbox(
            t("Category"),
            list(CATEGORY_LABELS),
            index=list(CATEGORY_LABELS).index(document.category),
            format_func=lambda value: t(CATEGORY_LABELS[value]),
            key=f"inbox_set_category_{document.document_id}",
        )
        direction.selectbox(
            t("Direction"),
            list(DIRECTION_LABELS),
            index=list(DIRECTION_LABELS).index(document.direction),
            format_func=lambda value: t(DIRECTION_LABELS[value]),
            key=f"inbox_set_direction_{document.document_id}",
        )
        confirm.button(
            t("Confirm"),
            key=f"inbox_confirm_{document.document_id}",
            on_click=_review,
            args=(document.document_id,),
            help=t("Save category and direction as you set them; the document then counts as checked."),
        )

        original, structured = st.columns(2)
        # Built when clicked, outside this page's session: the workspace's
        # database is resolved now.
        original.download_button(
            t("Download the uploaded file"),
            data=partial(_uploaded_file, document.document_id, document.media_type, database_path),
            file_name=document.filename,
            mime=document.media_type,
            key=f"inbox_original_{document.document_id}",
            on_click="ignore",
            icon=":material/download:",
        )
        if document.has_invoice_xml and document.media_type != XML:
            structured.download_button(
                t("Download the invoice XML"),
                data=partial(_invoice_xml, document.document_id, database_path),
                file_name=Path(document.filename).stem + ".xml",
                mime=XML,
                key=f"inbox_xml_{document.document_id}",
                on_click="ignore",
                icon=":material/data_object:",
            )
        st.checkbox(
            t("I want to delete this saved document"),
            key=f"inbox_confirm_delete_{document.document_id}",
        )
        st.button(
            t("Delete saved document"),
            key=f"inbox_delete_{document.document_id}",
            on_click=_delete,
            args=(document.document_id,),
            disabled=not st.session_state.get(f"inbox_confirm_delete_{document.document_id}"),
            icon=":material/delete:",
        )


def render_business_inbox(embeddings: OpenAIEmbeddings | None, embedding_model: str, title: bool = True) -> None:
    """title is False where the inbox is a tab of a page with its own title (business_home_ui.py)."""
    if title:
        st.title(t("Inbox"))
    st.caption(
        t(
            "Add the documents of your business. Each is sorted into a "
            "category by rules in code, not by AI, and its sender, recipient, "
            "references, dates, and amounts are read where the document "
            "names them. Check what is marked “Needs review”; your "
            "correction always counts."
        )
    )
    _render_upload(embeddings, embedding_model)
    try:
        documents = list_business_documents()
        has_profile = load_profile() is not None
    except database.Error as error:
        st.error(t("Could not read your data: {error}", error=error))
        return
    if not has_profile:
        st.info(
            t(
                "Without a business profile the app cannot tell which party "
                "on a document is your business, so the direction stays open."
            )
        )
    if not documents:
        st.caption(t("The inbox is empty."))
        return
    shown = _filtered(documents, embeddings, embedding_model)
    st.caption(t("{shown} of {total} document(s)", shown=len(shown), total=len(documents)))
    database_path = resolve_database_path(DATABASE_PATH)
    for category, documents_of_category in _by_category(shown):
        st.subheader(t("Category: {category}", category=t(CATEGORY_LABELS[category])))
        for document in documents_of_category:
            _render_document(document, database_path)
