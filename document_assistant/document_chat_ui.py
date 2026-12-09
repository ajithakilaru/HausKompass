"""The three chats: about an uploaded document, a form, and the saved library.

Each one says how its questions are answered; chat_ui.py shows the chat.
"""

from datetime import date

import streamlit as st
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from streamlit.delta_generator import DeltaGenerator

from document_assistant.answer_drafts import DraftCallback
from document_assistant.app_settings import load_settings, style_instructions
from document_assistant.business_events import workspace_id_of
from document_assistant.chat_graph import (
    ChatContext,
    PendingConfirmation,
    Resume,
    Retrieved,
    StepCallback,
    answer_question,
)
from document_assistant.chat_records import ChatAnswer, CurrentDocument
from document_assistant.chat_ui import (
    AnswerFunction,
    ChatSession,
    calendar_entry_saver,
    render_chat,
    render_chat_column,
)
from document_assistant.document_embeddings import (
    CHAT_CONTEXT_CHUNKS,
    DocumentIndex,
    embed_query,
)
from document_assistant.document_search import learn_saved_document_values
from document_assistant.document_store import DATABASE_PATH, list_documents, resolve_database_path
from document_assistant.due_dates import yearly_deadline_dates
from document_assistant.i18n import current_language, t
from document_assistant.library_search import library_excerpts, library_overview, search_library
from document_assistant.observability import graph_config
from document_assistant.passage_grading import build_grader
from document_assistant.pii_masking import PiiMasker
from document_assistant.rag_trace import document_trace, library_trace
from document_assistant.tool_registry import chat_toolset

# Example questions offered while a conversation is still empty.
DOCUMENT_SUGGESTIONS = (
    "What do I have to do, and by when?",
    "How much do I have to pay?",
    "Can I object to this or cancel it?",
)


FORM_SUGGESTIONS = (
    "What is this form for?",
    "Which documents do I need to fill it in?",
    "Where do I have to send it, and by when?",
)


LIBRARY_SUGGESTIONS = (
    "Which deadlines are coming up?",
    "What do I have to pay this month?",
    "What are my regular monthly costs?",
)
# In a business workspace, where the chat has the business tools.
BUSINESS_SUGGESTIONS = (
    "Which supplier invoices are due this month?",
    "Which customer invoices have no confirmed payment?",
    "Which contracts renew soon?",
)


def render_document_chat(
    model: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    document_index: DocumentIndex,
    pii_masker: PiiMasker,
    current_document: CurrentDocument,
    graph_panel: DeltaGenerator | None = None,
) -> None:
    st.subheader(t("Ask a question"))
    st.caption(
        t(
            "Ask about this document, your saved documents, upcoming deadlines, "
            "or your rights, for example “Can I cancel after this price increase?”."
        )
    )
    render_chat(
        st.session_state.messages,
        pii_masker,
        t("Ask about this document"),
        _document_answer(
            model, embeddings, embedding_model, document_index, pii_masker,
            current_document,
        ),
        ChatSession("conversation_id", "document", current_document.filename),
        current_document=current_document,
        suggestions=DOCUMENT_SUGGESTIONS,
        graph_panel=graph_panel,
    )


def render_form_chat(
    model: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    document_index: DocumentIndex,
    pii_masker: PiiMasker,
    current_document: CurrentDocument,
    messages: list[dict],
) -> None:
    """A chat about an uploaded form, in the current container.

    It has the tools of the document chat, so it can also look things up in
    the saved documents, and no answer graph next to it.
    """
    render_chat_column(
        messages,
        pii_masker,
        t("Ask about this form"),
        _document_answer(
            model, embeddings, embedding_model, document_index, pii_masker,
            current_document,
            excerpts_source="the form they uploaded and want to fill in",
        ),
        ChatSession("form_conversation_id", "document", current_document.filename),
        lambda: None,
        current_document,
        lambda *_: None,
        FORM_SUGGESTIONS,
        insurance_button=False,
    )


def _document_answer(
    model: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    document_index: DocumentIndex,
    pii_masker: PiiMasker,
    current_document: CurrentDocument,
    excerpts_source: str = "the document they uploaded",
) -> AnswerFunction:
    """What answers a question about one uploaded document."""

    def answer(
        history: list[BaseMessage],
        retrieval_query: str,
        on_step: StepCallback,
        resume: Resume | None,
        on_draft: DraftCallback,
    ) -> ChatAnswer | PendingConfirmation:
        today = date.today()
        settings = load_settings()
        # The tools and plugins that are switched on, for this question.
        toolset = chat_toolset(
            embeddings, embedding_model, pii_masker, current_document, today,
            current_language(), question=retrieval_query,
        )

        def search(query: str) -> Retrieved:
            query_vector = embed_query(embeddings, pii_masker, query)
            return Retrieved(
                document_index.relevant_chunks(query_vector, CHAT_CONTEXT_CHUNKS),
                document_trace(
                    document_index,
                    query_vector,
                    pii_masker.mask(query),
                    embedding_model,
                    CHAT_CONTEXT_CHUNKS,
                ),
            )

        result = answer_question(
            ChatContext(
                model,
                toolset.tools,
                lambda: search(retrieval_query),
                today,
                excerpts_source=excerpts_source,
                saved_documents=library_overview(pii_masker),
                language=current_language(),
                add_calendar_entry=calendar_entry_saver(pii_masker, current_document),
                memory_masker=pii_masker,
                tool_notes=toolset.notes,
                style_notes=style_instructions(settings),
                # The passage check is a developer setting.
                grader=build_grader(model) if settings.grade_passages else None,
                search_again=search if settings.grade_passages else None,
                # A paused answer waits in the account's encrypted database.
                checkpoint_database=resolve_database_path(DATABASE_PATH),
            ),
            history,
            on_step,
            resume,
            # With tracing on, the steps of the graph are recorded.
            graph_config(model),
            on_draft,
        )
        return result

    return answer


def render_library_chat(
    model: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
    embedding_model: str,
    graph_panel: DeltaGenerator | None = None,
) -> None:
    """Chat about the documents saved in the library, without an upload."""
    st.subheader(t("Ask about your saved documents"))
    st.caption(
        t(
            "Ask about any document in your library, for example “How much is "
            "my car insurance premium?” or “What do I have to pay in November?”."
        )
    )
    # One masker for the whole library chat, so placeholders in earlier
    # answers can still be restored.
    pii_masker: PiiMasker = st.session_state.setdefault(
        "library_pii_masker", PiiMasker()
    )
    learned_document_ids: set[str] = st.session_state.setdefault(
        "library_learned_document_ids", set()
    )
    messages: list[dict] = st.session_state.setdefault("library_messages", [])

    def answer(
        history: list[BaseMessage],
        retrieval_query: str,
        on_step: StepCallback,
        resume: Resume | None,
        on_draft: DraftCallback,
    ) -> ChatAnswer | PendingConfirmation:
        today = date.today()
        settings = load_settings()
        toolset = chat_toolset(
            embeddings, embedding_model, pii_masker, None, today, current_language(),
            question=retrieval_query,
        )

        def search(query: str) -> Retrieved:
            query_vector = embed_query(embeddings, pii_masker, query)
            results = search_library(
                embeddings,
                embedding_model,
                pii_masker,
                query,
                query_vector=query_vector,
                today=today,
            )
            return Retrieved(
                library_excerpts(results, pii_masker),
                library_trace(
                    results,
                    query_vector,
                    pii_masker.mask(query),
                    embedding_model,
                    len(list_documents()),
                ),
                yearly_deadlines=yearly_deadline_dates(results),
            )

        result = answer_question(
            ChatContext(
                model,
                toolset.tools,
                lambda: search(retrieval_query),
                today,
                excerpts_source="the user's saved documents",
                saved_documents=library_overview(pii_masker),
                language=current_language(),
                add_calendar_entry=calendar_entry_saver(pii_masker, None),
                memory_masker=pii_masker,
                tool_notes=toolset.notes,
                style_notes=style_instructions(settings),
                # The passage check is a developer setting.
                grader=build_grader(model) if settings.grade_passages else None,
                search_again=search if settings.grade_passages else None,
                # A paused answer waits in the account's encrypted database.
                checkpoint_database=resolve_database_path(DATABASE_PATH),
            ),
            history,
            on_step,
            resume,
            graph_config(model),
            on_draft,
        )
        return result

    render_chat(
        messages,
        pii_masker,
        t("Ask about your saved documents"),
        answer,
        ChatSession("library_conversation_id", "library", "All saved documents", restorable=True),
        # Learn the personal data of saved documents first, so names typed
        # into a question are masked before anything is sent.
        prepare_masker=lambda: learn_saved_document_values(pii_masker, learned_document_ids),
        suggestions=BUSINESS_SUGGESTIONS if workspace_id_of() else LIBRARY_SUGGESTIONS,
        graph_panel=graph_panel,
    )
