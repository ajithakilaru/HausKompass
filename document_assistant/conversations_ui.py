import streamlit as st

from document_assistant import database
from document_assistant.chat_message_ui import render_export_menu, render_message
from document_assistant.conversation_store import (
    CONVERSATION_KINDS,
    Conversation,
    delete_conversation,
    list_conversations,
    local_time,
)
from document_assistant.document_store import open_workspace_id
from document_assistant.i18n import t
from document_assistant.pii_masking import PiiMasker


def _kind_label(conversation: Conversation) -> str:
    return t(CONVERSATION_KINDS.get(conversation.kind, conversation.kind))


def _option_label(conversation: Conversation) -> str:
    return (
        f"{local_time(conversation.updated_at)} · {conversation.title} "
        f"({_kind_label(conversation)})"
    )


def render_conversations_page() -> None:
    st.title(t("Conversations"))
    st.caption(
        t(
            "Every chat is saved here after each answer, with its sources, tool "
            "calls, and how each answer was found. Conversations stay in the "
            "local database on this device."
        )
    )
    try:
        conversations = list_conversations()
    except database.Error as error:
        st.error(t("Could not load your conversations: {error}", error=error))
        return
    if not conversations:
        # A business workspace takes questions on its Dashboard too.
        st.info(
            t(
                "No conversations yet. Ask a question on the Dashboard or on the Documents page "
                "and it will appear here."
            )
            if open_workspace_id()
            else t(
                "No conversations yet. Ask a question on the Documents page and "
                "it will appear here."
            )
        )
        return

    by_id = {conversation.conversation_id: conversation for conversation in conversations}
    selected_id = st.selectbox(
        t("Conversation"),
        list(by_id),
        format_func=lambda conversation_id: _option_label(by_id[conversation_id]),
        key="history_selection",
    )
    conversation = by_id[selected_id]
    st.caption(
        f"{_kind_label(conversation)}: {conversation.context} · "
        + t(
            "started {started} · {count} question(s)",
            started=local_time(conversation.created_at),
            count=sum(message["role"] == "user" for message in conversation.messages),
        )
    )

    download_column, delete_column = st.columns(2)
    render_export_menu(conversation, "history", download_column)
    with delete_column.popover(t("Delete"), icon=":material/delete:", width="stretch"):
        st.write(t("Delete this conversation from the history?"))
        if st.button(t("Yes, delete it"), type="primary", key="history_delete"):
            try:
                delete_conversation(conversation.conversation_id)
            except database.Error as error:
                st.error(t("Could not delete the conversation: {error}", error=error))
            else:
                st.rerun()

    st.divider()
    # Stored messages already show the original values.
    display_masker = PiiMasker()
    for number, message in enumerate(conversation.messages):
        render_message(message, display_masker, key=f"history_message_{number}")
