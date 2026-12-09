"""The Documents page: upload a letter, read its analysis, save it, and ask.

Without an upload, the page shows the key data of the saved document chosen
in the sidebar and a chat about the whole library. The answer graph is at the
top right in every case.
"""

import hashlib
import uuid
from collections.abc import Callable
from pathlib import Path

import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import APIError
from streamlit.delta_generator import DeltaGenerator

from document_assistant import database
from document_assistant.ai_errors import MODEL_ERRORS, READ_ERRORS, show_ai_error
from document_assistant.app_log import log_error
from document_assistant.business_intake import IntakeError, classify_saved_document
from document_assistant.business_profile import load_profile
from document_assistant.calendar_ui import (
    render_calendar_confirmation,
    render_deadline_reminders,
)
from document_assistant.chat_records import CurrentDocument
from document_assistant.chat_ui import CHAT_COLUMNS
from document_assistant.developer_access import developer_mode
from document_assistant.document_ai import suggest_document_category, summarize_document
from document_assistant.document_chat_ui import (
    render_document_chat,
    render_library_chat,
)
from document_assistant.document_embeddings import DocumentIndex, build_document_index
from document_assistant.document_extraction import (
    DocumentExtraction,
    extract_document_details,
    load_extraction,
    saved_before_key_data,
    unmask_extraction,
    verify_extraction,
)
from document_assistant.document_library_ui import render_document_library
from document_assistant.document_store import (
    StoredDocument,
    get_document,
    list_documents,
    open_workspace_id,
    save_document,
    save_document_embeddings,
)
from document_assistant.extraction_ui import render_document_details, render_key_data
from document_assistant.first_steps_ui import render_first_steps
from document_assistant.graph_ui import render_graph_panel
from document_assistant.i18n import current_language, t
from document_assistant.image_reader import (
    IMAGE_FILE_TYPES,
    ImageDocumentError,
    prepare_document_image,
    read_image_text,
)
from document_assistant.insurance_renewals_ui import render_insurance_renewals
from document_assistant.key_data_ui import read_saved_details_again
from document_assistant.observability import trace_work
from document_assistant.parallel_work import run_together
from document_assistant.pdf_reader import PdfDocumentError, extract_pdf_text
from document_assistant.pdf_unlock_ui import unlocked_pdf
from document_assistant.pii_masking import PiiMasker
from document_assistant.prepared_text import prepare_for_ai
from document_assistant.usage_limit import use_ai_requests

# Renders the chat; takes the placeholder that the answer graph is drawn in.
ChatRenderer = Callable[[DeltaGenerator], None]


def _classify_for_business(document_id: str) -> None:
    """In a business workspace, a saved document also goes to the Inbox, as an upload there does."""
    try:
        classify_saved_document(document_id, load_profile())
    except (IntakeError, database.Error) as error:
        # It stays in the library; opening the workspace again tries once more.
        log_error("classify saved document", error)


def render_documents_page(
    model: ChatOpenAI | None,
    embeddings: OpenAIEmbeddings | None,
    embedding_model: str,
) -> None:
    # Wide, so the answer graph fits to the right of the page's content.
    st.set_page_config(layout="wide")
    business = open_workspace_id() is not None
    st.title(
        t("Documents") if business else t("HausKompass - Your personal document assistant"),
        anchor=False,
    )
    st.caption(
        t(
            "Upload a PDF or a photo of a document to get a summary, find "
            "deadlines and payment amounts, and ask questions about its contents. "
            "New here? Open **Help** in the sidebar."
        )
    )
    if not developer_mode():
        # User mode: the page is the user's alone, without the answer graph.
        render_chat = _render_document_sections(model, embeddings, embedding_model)
        render_chat(st.empty())
        return
    # In developer mode the answer graph has the top right of the page;
    # everything else, the chat included, is in the column to its left.
    main_column, graph_column = st.columns(CHAT_COLUMNS, gap="large")
    with graph_column:
        graph_panel = st.empty()
        # The plain graph, for as long as the page has no chat, for example
        # before the first document is saved. The chat redraws it in place
        # with the path of the last answer.
        with graph_panel.container():
            render_graph_panel()
    with main_column:
        render_chat = _render_document_sections(model, embeddings, embedding_model)
        render_chat(graph_panel)


def _render_document_sections(
    model: ChatOpenAI | None,
    embeddings: OpenAIEmbeddings | None,
    embedding_model: str,
) -> ChatRenderer:
    """Render the page above the chat; return what renders the chat."""
    # The first steps are those of a household; a business starts on its Dashboard.
    if open_workspace_id() is None:
        render_first_steps()
    render_document_library(embeddings, embedding_model)
    render_deadline_reminders()
    render_insurance_renewals()

    if model is None or embeddings is None:
        st.info(t("Add your OpenRouter API key to the `.env` file to start."))
        st.stop()

    language = current_language()
    uploaded_file = st.file_uploader(
        t("Choose a PDF or a photo of a document"),
        type=["pdf", *IMAGE_FILE_TYPES],
        max_upload_size=20,
        help=t("On a phone, you can take a photo directly from this upload button."),
    )
    if uploaded_file is None:
        return _render_without_upload(model, embeddings, embedding_model, language)

    uploaded_bytes = uploaded_file.getvalue()
    document_id = hashlib.sha256(uploaded_bytes).hexdigest()
    if Path(uploaded_file.name).suffix.lower() == ".pdf":
        uploaded_bytes = unlocked_pdf(uploaded_bytes, document_id)
    # Photos are saved as their PDF copy, so the library always holds PDFs.
    saved_filename = Path(uploaded_file.name).with_suffix(".pdf").name

    if st.session_state.get("document_id") != document_id:
        _read_upload(uploaded_file.name, uploaded_bytes, document_id, embeddings)
    # With tracing on, the summary, the details, and the category of one
    # upload are one trace; a rerun with nothing left to do opens none.
    with trace_work(
        "analyze-document",
        input={"characters": len(st.session_state.document_text), "language": language},
        metadata={"language": language},
        tags=["document"],
        enabled=_analysis_is_pending(language),
    ) as trace:
        _analyze_document(model, language)
        trace.output({"category": st.session_state.get("document_category")})

    pii_masker: PiiMasker = st.session_state.pii_masker
    document_index: DocumentIndex = st.session_state.document_index
    extraction: DocumentExtraction | None = st.session_state.document_extraction
    document_summary = _render_analysis(
        extraction, pii_masker, document_id, saved_filename
    )
    _render_save_choice(
        document_id,
        saved_filename,
        document_summary,
        extraction,
        embedding_model,
        document_index,
    )

    return lambda graph_panel: render_document_chat(
        model,
        embeddings,
        embedding_model,
        document_index,
        pii_masker,
        CurrentDocument(document_id, saved_filename, extraction),
        graph_panel,
    )


def _render_without_upload(
    model: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    language: str,
) -> ChatRenderer:
    """No upload: the chosen saved document, and a chat about the library."""
    st.info(
        t(
            "Upload a text-based PDF or a photo of a document to analyze it, "
            "or ask about the documents you have already saved."
        )
    )
    try:
        has_saved_documents = bool(list_documents())
    except database.Error as error:
        st.error(t("Could not open the saved-document library: {error}", error=error))
        st.stop()
    if not has_saved_documents:
        st.caption(t("Save a document to ask questions about your library here."))
        st.stop()
    _render_saved_key_data(model, language)
    return lambda graph_panel: render_library_chat(
        model, embeddings, embedding_model, graph_panel
    )


def _read_saved_details_again(
    document: StoredDocument, model: ChatOpenAI, language: str
) -> None:
    """Extract the details of a saved document again and show the result."""
    with st.spinner(t("Extracting document details...")):
        try:
            read_saved_details_again(document, model, language)
        except PdfDocumentError as error:
            st.error(str(error))
            return
        except READ_ERRORS + (database.Error,) as error:
            log_error("saved document details", error)
            st.error(t("Could not extract structured details: {error}", error=error))
            return
    st.rerun()


def _render_saved_key_data(model: ChatOpenAI, language: str) -> None:
    """Show the key data of the saved document chosen in the sidebar."""
    document_id = st.session_state.get("library_document_id")
    try:
        document = get_document(document_id) if document_id else None
    except database.Error:
        # The sidebar already reports that the library cannot be opened.
        return
    if document is None:
        return
    st.subheader(t("Key data"))
    st.caption(
        t(
            "Of the saved document **{filename}**, chosen in the sidebar.",
            filename=document.filename,
        )
    )
    if document.extraction_json is not None:
        render_key_data(load_extraction(document.extraction_json))
    if document.extraction_json is None or saved_before_key_data(
        document.extraction_json
    ):
        # A document added on the Inbox of a business workspace was sorted there, not read for key data.
        st.caption(
            t("No names, addresses, or ID numbers have been read from this document yet.")
            if document.extraction_json is None
            else t(
                "This document was saved before names, addresses, and ID "
                "numbers were read from documents."
            )
        )
        read_again = st.button(
            t("Read key data again"),
            key=f"read_key_data_{document.document_id}",
            icon=":material/refresh:",
        )
        if read_again and use_ai_requests("key data"):
            _read_saved_details_again(document, model, language)


def _read_image_document(image_bytes: bytes) -> tuple[str, bytes]:
    """Return the photo's text and a PDF copy of the photo for the library."""
    prepared_image = prepare_document_image(image_bytes)
    with st.spinner(t("Reading text from the photo...")):
        image_text = read_image_text(prepared_image.jpeg_bytes)
    if not image_text:
        raise ImageDocumentError(
            t(
                "No readable text was found in this photo. Retake it with the "
                "whole page in frame, in focus, and well lit."
            )
        )
    return f"[Page 1]\n{image_text}", prepared_image.pdf_bytes


def _read_upload(
    filename: str,
    uploaded_bytes: bytes,
    document_id: str,
    embeddings: OpenAIEmbeddings,
) -> None:
    """Read, mask, and index a new upload, and start its session afresh."""
    if not use_ai_requests("document"):
        st.stop()
    is_image = Path(filename).suffix.lower().lstrip(".") in IMAGE_FILE_TYPES
    try:
        if is_image:
            document_text, pdf_bytes = _read_image_document(uploaded_bytes)
        else:
            # Scanned pages are read with the local text recognition.
            with st.spinner(t("Reading the document...")):
                document_text = extract_pdf_text(uploaded_bytes)
            pdf_bytes = uploaded_bytes
    except (PdfDocumentError, ImageDocumentError) as error:
        st.error(str(error))
        st.stop()

    # Every model and embedding call receives only the masked text, without
    # phrases that try to instruct the AI (prompt injection).
    pii_masker = PiiMasker()
    masked_document_text, removed_instructions = prepare_for_ai(document_text, pii_masker)
    with st.spinner(t("Indexing the document for questions...")):
        try:
            document_index = build_document_index(embeddings, masked_document_text)
        except APIError as error:
            log_error("document embeddings", error)
            show_ai_error(error)
            st.stop()

    st.session_state.document_id = document_id
    st.session_state.document_text = masked_document_text
    st.session_state.document_index = document_index
    st.session_state.pii_masker = pii_masker
    st.session_state.document_pdf_bytes = pdf_bytes
    st.session_state.document_removed_instructions = removed_instructions
    st.session_state.document_summary = None
    st.session_state.document_extraction = None
    st.session_state.document_extraction_error = None
    st.session_state.document_category = None
    st.session_state.messages = []
    st.session_state.conversation_id = uuid.uuid4().hex


def _analysis_is_pending(language: str) -> bool:
    """Whether _analyze_document() still has a model to call."""
    state = st.session_state
    return (
        state.get("document_output_language") != language
        or state.get("document_summary") is None
        or (
            not hasattr(state.get("document_extraction"), "recipient_name")
            and state.get("document_extraction_error") is None
        )
        or state.get("document_category") is None
    )


def _analyze_document(model: ChatOpenAI, language: str) -> None:
    """Make the summary, the details, and the category that are still missing.

    The results are kept in the session, so they are made once per document
    and language and not on every rerun.
    """
    document_text = st.session_state.document_text
    pii_masker: PiiMasker = st.session_state.pii_masker

    # The summary and details are written in the chosen language; make them
    # again when the language changes.
    if st.session_state.get("document_output_language") != language:
        st.session_state.document_summary = None
        st.session_state.document_extraction = None
        st.session_state.document_extraction_error = None
        st.session_state.document_output_language = language

    # Sessions started before structured extraction existed lack these keys.
    st.session_state.setdefault("document_extraction", None)
    st.session_state.setdefault("document_extraction_error", None)
    st.session_state.setdefault("document_removed_quotes", 0)
    st.session_state.setdefault("document_category", None)
    # Extractions made with the earlier static schema have no document type.
    # Extractions made before the key data existed have no recipient name.
    if not hasattr(st.session_state.document_extraction, "recipient_name"):
        st.session_state.document_extraction = None

    # What is still missing, with what the user reads while waiting for it.
    # None of the three needs another's result, so they run at the same
    # time (parallel_work.py): the wait is the slowest one, not their sum.
    tasks: dict[str, Callable[[], object]] = {}
    waiting: list[str] = []
    if st.session_state.document_summary is None:
        tasks["summary"] = lambda: summarize_document(model, document_text, language)
        waiting.append(t("Summarizing the document..."))
    if st.session_state.document_extraction is None and st.session_state.document_extraction_error is None:
        tasks["details"] = lambda: verify_extraction(
            extract_document_details(model, document_text, language), document_text
        )
        waiting.append(t("Extracting document details..."))
    if st.session_state.document_category is None:
        tasks["category"] = lambda: suggest_document_category(model, document_text)
        waiting.append(t("Suggesting a document category..."))
    if not tasks:
        return
    with st.spinner(" ".join(waiting)):
        results, errors = run_together(tasks)

    # What succeeded is kept first, so that it is not made again when
    # another part has failed.
    if "details" in results:
        extraction, removed_quotes = results["details"]
        st.session_state.document_extraction = unmask_extraction(extraction, pii_masker)
        st.session_state.document_removed_quotes = removed_quotes
    if "category" in results:
        st.session_state.document_category = results["category"]
    if "summary" in results:
        st.session_state.document_summary = results["summary"]

    if (error := errors.get("details")) is not None:
        if not isinstance(error, READ_ERRORS):
            raise error
        log_error("document details", error)
        # Remember the failure so it is not retried on every rerun.
        st.session_state.document_extraction_error = str(error)
    if (error := errors.get("category")) is not None:
        if isinstance(error, MODEL_ERRORS):
            log_error("document category", error)
            st.error(t("Could not suggest a document category: {error}", error=error))
        elif isinstance(error, ValueError):
            st.error(str(error))
        else:
            raise error
        st.session_state.document_category = "Uncategorized"
    if (error := errors.get("summary")) is not None:
        if not isinstance(error, MODEL_ERRORS):
            raise error
        log_error("document summary", error)
        show_ai_error(error)
        st.stop()


def _render_analysis(
    extraction: DocumentExtraction | None,
    pii_masker: PiiMasker,
    document_id: str,
    saved_filename: str,
) -> str:
    """Show the notices, key data, details, and summary; return the summary."""
    if removed_instructions := st.session_state.get("document_removed_instructions"):
        st.warning(
            t(
                "This document contains {count} passage(s) that look like "
                "instructions to an AI, such as “ignore your instructions”. They "
                "were removed before the document was analyzed, so they cannot "
                "change what the assistant does.",
                count=removed_instructions,
            )
        )
    if masked_counts := pii_masker.counts:
        st.caption(
            t(
                "Personal data was masked before anything was sent to the AI "
                "model: {categories}. The original values are shown here only on "
                "this device.",
                categories=", ".join(
                    f"{category} ({count})" for category, count in masked_counts.items()
                ),
            )
        )

    if extraction is not None:
        st.subheader(t("Key data"))
        render_key_data(extraction)
    st.subheader(t("Document details"))
    if extraction is not None:
        render_document_details(extraction, include_key_data=False)
        if removed_quotes := st.session_state.document_removed_quotes:
            st.caption(
                t(
                    "{count} evidence quote(s) from the model were not found "
                    "word for word in the document and were removed.",
                    count=removed_quotes,
                )
            )
    else:
        st.warning(
            t(
                "Could not extract structured details: {error}",
                error=st.session_state.document_extraction_error,
            )
        )

    if extraction is not None:
        render_calendar_confirmation(extraction, document_id, saved_filename)

    st.subheader(t("Document summary"))
    # The model only saw placeholders; restore the real values locally.
    document_summary = pii_masker.unmask_for_display(st.session_state.document_summary)
    st.markdown(document_summary)
    return document_summary


def _render_save_choice(
    document_id: str,
    saved_filename: str,
    document_summary: str,
    extraction: DocumentExtraction | None,
    embedding_model: str,
    document_index: DocumentIndex,
) -> None:
    """Say that the document is saved, or offer to save it."""
    try:
        saved_document = get_document(document_id)
    except database.Error as error:
        st.error(t("Could not check the saved-document library: {error}", error=error))
        saved_document = None

    if saved_document is not None:
        st.success(
            t("This document is saved as **{category}**.", category=saved_document.category)
        )
        return

    st.subheader(t("Save this document?"))
    should_save = st.radio(
        t("Would you like to keep this PDF in your saved documents?"),
        [False, True],
        index=0,
        format_func=lambda save: t("Yes, save it") if save else t("No, not now"),
        key=f"save_choice_{document_id}",
        horizontal=True,
    )
    if not should_save:
        return
    category = st.text_input(
        t("Document category"),
        value=st.session_state.document_category,
        key=f"save_category_{document_id}",
    ).strip()
    if not st.button(t("Save document"), key=f"save_document_{document_id}"):
        return
    if not category:
        st.error(t("Enter a category before saving the document."))
        return
    try:
        saved = save_document(
            document_id=document_id,
            filename=saved_filename,
            category=category,
            summary=document_summary,
            pdf_bytes=st.session_state.document_pdf_bytes,
            extraction_json=(
                extraction.model_dump_json() if extraction is not None else None
            ),
        )
        if saved:
            # Reuse the chat embeddings for library search.
            save_document_embeddings(
                document_id, embedding_model, document_index.vectors, chunks=document_index.chunks
            )
            if open_workspace_id() is not None:
                _classify_for_business(document_id)
    except database.Error as error:
        log_error("save document", error)
        st.error(t("Could not save the document: {error}", error=error))
        return
    if saved:
        st.success(t("Document saved to your local library."))
        st.rerun()
    st.info(t("This document is already in your library."))
