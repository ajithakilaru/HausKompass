import streamlit as st
from langchain_openai import OpenAIEmbeddings
from openai import APIError

from document_assistant import database
from document_assistant.conversation_store import local_time
from document_assistant.document_extraction import load_extraction
from document_assistant.document_search import (
    embed_saved_documents,
    search_saved_documents,
)
from document_assistant.document_store import (
    DocumentRecord,
    delete_document,
    get_document,
    list_documents,
)
from document_assistant.extraction_ui import render_document_details
from document_assistant.i18n import t

ALL_CATEGORIES = "All categories"


def _open_saved_document(document_id: str) -> None:
    st.session_state.library_category_filter = ALL_CATEGORIES
    st.session_state.library_document_id = document_id


def _render_library_search(
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    documents: list[DocumentRecord],
) -> None:
    query = st.sidebar.text_input(
        t("Search by meaning"),
        placeholder=t("e.g. car insurance renewal"),
        key="library_search_query",
        max_chars=200,
    ).strip()
    if not query:
        return

    # Embedding the query is an API call, so only search again when the
    # query or the library changes, not on every rerun.
    search_key = (query, embedding_model, len(documents))
    if st.session_state.get("library_search_key") != search_key:
        with st.sidebar, st.spinner(t("Searching saved documents...")):
            try:
                unreadable_filenames = embed_saved_documents(
                    embeddings, embedding_model
                )
                hits = search_saved_documents(embeddings, embedding_model, query)
            except (APIError, database.Error) as error:
                st.sidebar.error(t("Search failed: {error}", error=error))
                return
        st.session_state.library_search_key = search_key
        st.session_state.library_search_results = (hits, unreadable_filenames)

    hits, unreadable_filenames = st.session_state.library_search_results
    if unreadable_filenames:
        st.sidebar.warning(
            t(
                "These documents have no readable text and are not searchable: "
                "{documents}",
                documents=", ".join(unreadable_filenames),
            )
        )
    documents_by_id = {document.document_id: document for document in documents}
    for hit in hits:
        if (document := documents_by_id.get(hit.document_id)) is not None:
            st.sidebar.button(
                f"{document.filename} · {document.category}",
                key=f"search_hit_{hit.document_id}",
                help=t("Similarity: {score}", score=f"{hit.score:.2f}"),
                on_click=_open_saved_document,
                args=(hit.document_id,),
                width="stretch",
            )


def render_document_library(
    embeddings: OpenAIEmbeddings | None, embedding_model: str
) -> None:
    st.sidebar.header(t("Saved documents"))
    try:
        documents = list_documents()
    except database.Error as error:
        st.sidebar.error(t("Could not load saved documents: {error}", error=error))
        return

    if not documents:
        st.sidebar.caption(t("Documents you choose to save will appear here."))
        return

    if embeddings is not None:
        _render_library_search(embeddings, embedding_model, documents)

    categories = [ALL_CATEGORIES, *sorted({doc.category for doc in documents})]
    selected_category = st.sidebar.selectbox(
        t("Filter by category"),
        categories,
        format_func=lambda category: t(category) if category == ALL_CATEGORIES else category,
        key="library_category_filter",
    )
    visible_documents = [
        document
        for document in documents
        if selected_category == ALL_CATEGORIES
        or document.category == selected_category
    ]
    selected_document_id = st.sidebar.selectbox(
        t("Choose a saved document"),
        [document.document_id for document in visible_documents],
        format_func=lambda document_id: next(
            document.filename
            for document in visible_documents
            if document.document_id == document_id
        ),
        key="library_document_id",
    )

    try:
        document = get_document(selected_document_id)
    except database.Error as error:
        st.sidebar.error(t("Could not open the saved document: {error}", error=error))
        return

    if document is None:
        st.sidebar.warning(t("This document is no longer in the library."))
        return

    st.sidebar.caption(
        t(
            "Category: {category} · Saved: {saved_at}",
            category=document.category,
            saved_at=local_time(document.saved_at),
        )
    )
    st.sidebar.download_button(
        t("Download original PDF"),
        data=document.pdf_bytes,
        file_name=document.filename,
        mime="application/pdf",
        key=f"download_{document.document_id}",
    )
    if document.extraction_json is not None:
        with st.sidebar.expander(t("Saved details")):
            render_document_details(load_extraction(document.extraction_json))
    with st.sidebar.expander(t("Saved summary")):
        st.markdown(document.summary)

    confirm_delete = st.sidebar.checkbox(
        t("I want to delete this saved document"),
        key=f"confirm_delete_{document.document_id}",
    )
    if st.sidebar.button(
        t("Delete saved document"),
        disabled=not confirm_delete,
        key=f"delete_{document.document_id}",
    ):
        try:
            deleted = delete_document(document.document_id)
        except database.Error as error:
            st.sidebar.error(t("Could not delete the saved document: {error}", error=error))
            return
        if deleted:
            st.sidebar.success(t("Document deleted."))
            st.rerun()
        st.sidebar.warning(t("This document was already deleted."))
